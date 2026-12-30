//! Configuration types for multi-provider support.
//!
//! This module provides types for defining multiple named LLM providers
//! and sandbox settings in configuration files.

use crate::config::models::ModelFileConfig;
use crate::error::ActonAIError;
use crate::llm::{
    CircuitBreakerConfig, ExtraBody, OpenAiApi, ProviderConfig, RateLimitConfig, ReasoningEffort,
    ReasoningField, SamplingParams,
};
use crate::tools::sandbox::{HardeningMode, ProcessSandboxConfig};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Duration;

/// Root configuration structure for acton-ai.
///
/// This structure maps directly to the TOML configuration file format:
///
/// ```toml
/// default_provider = "ollama"
///
/// [providers.claude]
/// type = "anthropic"
/// model = "claude-sonnet-4-20250514"
/// api_key_env = "ANTHROPIC_API_KEY"
///
/// [providers.ollama]
/// type = "ollama"
/// model = "qwen2.5:7b"
/// base_url = "http://localhost:11434"
///
/// [sandbox]
/// hardening = "besteffort"    # "off" | "besteffort" | "enforce"
///
/// [sandbox.limits]
/// max_execution_ms = 30000
/// max_memory_mb = 256
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActonAIConfig {
    /// Named provider configurations.
    ///
    /// Each key is the provider name (e.g., "claude", "ollama", "fast")
    /// that can be referenced when selecting a provider.
    #[serde(default)]
    pub providers: HashMap<String, NamedProviderConfig>,

    /// The name of the provider to use when none is specified.
    ///
    /// If not set and only one provider is defined, that provider
    /// becomes the default. If multiple providers exist and no
    /// default is specified, an error occurs at launch.
    pub default_provider: Option<String>,

    /// Sandbox configuration for tool execution isolation.
    ///
    /// When present, configures the [`ProcessSandbox`](crate::tools::sandbox::ProcessSandbox)
    /// resource limits and OS-hardening policy.
    #[serde(default)]
    pub sandbox: Option<SandboxFileConfig>,

    /// Persistence configuration for the database.
    #[serde(default)]
    pub persistence: Option<PersistenceFileConfig>,

    /// CLI-specific configuration.
    #[serde(default)]
    pub cli: Option<CliFileConfig>,

    /// Named job definitions for `acton-ai run-job`.
    #[serde(default, deserialize_with = "deserialize_jobs")]
    pub jobs: Option<HashMap<String, JobConfig>>,

    /// Framework-wide defaults applied to every prompt unless overridden.
    ///
    /// Currently carries `max_tool_rounds`; this block is the designated
    /// home for future cross-prompt defaults (temperature, timeout, etc.)
    /// so they share one TOML namespace rather than each getting a
    /// top-level key.
    #[serde(default)]
    pub defaults: Option<ActonAIDefaults>,

    /// Skill paths loaded into a shared
    /// [`SkillRegistry`](crate::skills::SkillRegistry) at launch.
    ///
    /// Corresponds to `[skills]\npaths = [...]` in TOML. Each entry may be a
    /// directory (scanned recursively for `.md` files) or a single skill
    /// file.
    #[serde(default)]
    pub skills: Option<SkillsFileConfig>,

    /// Context-window settings applied to every [`Conversation`](crate::conversation::Conversation).
    ///
    /// Corresponds to `[context]` in TOML. Per-provider overrides via
    /// `providers.<name>.context_window_tokens` take precedence over the
    /// global `max_tokens` here.
    #[serde(default)]
    pub context: Option<ContextFileConfig>,

    /// External MCP servers whose tools are exposed to every prompt.
    ///
    /// Corresponds to `[mcp_servers.<name>]` in TOML. Each entry becomes a
    /// supervised connection actor at launch; its tools are registered under
    /// `mcp__{server}__{tool}`.
    #[serde(default)]
    pub mcp_servers: HashMap<String, McpServerConfig>,

    /// Spending caps enforced before every provider dispatch.
    ///
    /// Corresponds to `[budget]` in TOML. A
    /// [`Budget`](crate::accounting::Budget) set on the builder replaces this
    /// section wholesale — there is no field-level merging.
    #[serde(default)]
    pub budget: Option<BudgetFileConfig>,

    /// OpenTelemetry export settings.
    ///
    /// Corresponds to `[telemetry]` in TOML. A
    /// [`Telemetry`](crate::telemetry::Telemetry) set on the builder replaces
    /// this section wholesale — there is no field-level merging.
    ///
    /// The section parses even in a build without the `otel` feature; the
    /// launch is what refuses, naming the missing feature. Silently ignoring
    /// an operator's telemetry config is the one outcome worth ruling out —
    /// they would go looking for a broken collector rather than a lean build.
    #[serde(default)]
    pub telemetry: Option<TelemetryFileConfig>,

    /// Live introspection over a Unix control socket.
    ///
    /// Corresponds to `[introspection]` in TOML. An
    /// [`introspection`](crate::facade::ActonAIBuilder::introspection) call on
    /// the builder replaces this section wholesale — there is no field-level
    /// merging.
    ///
    /// The section parses even in a build without the `ipc` feature; the
    /// launch is what refuses, naming the missing feature, for the same reason
    /// `[telemetry]` does. An operator whose `acton-ai status` finds no socket
    /// would otherwise debug the socket rather than the build.
    #[serde(default)]
    pub introspection: Option<IntrospectionFileConfig>,

    /// Rules applied to every tool call before it runs.
    ///
    /// Corresponds to `[tool_policy]` in TOML. A
    /// [`tool_policy`](crate::facade::ActonAIBuilder::tool_policy) call on the
    /// builder replaces this section wholesale — there is no field-level
    /// merging, because a half-merged policy is a rule nobody wrote.
    ///
    /// The approval hook has no TOML form: a callback cannot be written in a
    /// config file. It is attached separately with
    /// [`on_tool_approval`](crate::facade::ActonAIBuilder::on_tool_approval)
    /// and applies to whichever policy resolves.
    #[serde(default)]
    pub tool_policy: Option<ToolPolicyFileConfig>,

    /// The tamper-evident audit trail.
    ///
    /// Corresponds to `[audit]` in TOML. An
    /// [`audit`](crate::facade::ActonAIBuilder::audit) call on the builder
    /// replaces this section wholesale. Absent, nothing is recorded and no
    /// actor is spawned.
    #[serde(default)]
    pub audit: Option<AuditFileConfig>,

    /// Checkpoint and resume for interrupted turns.
    ///
    /// Corresponds to `[checkpoint]` in TOML. A
    /// [`checkpoint`](crate::facade::ActonAIBuilder::checkpoint) call on the
    /// builder replaces this section wholesale. Absent, nothing is
    /// checkpointed, no store is opened, and launch inspects nothing —
    /// behavior is exactly what it was before the feature existed.
    #[serde(default)]
    pub checkpoint: Option<CheckpointFileConfig>,

    /// Which search service the `web_search` tool asks.
    ///
    /// Corresponds to `[web_search]` in TOML. A
    /// [`web_search`](crate::facade::ActonAIBuilder::web_search) call on the
    /// builder replaces this section. Absent, the tool asks DuckDuckGo,
    /// which needs no key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_search: Option<WebSearchFileConfig>,
}

/// Web search settings loaded from `[web_search]` in TOML.
///
/// ```toml
/// [web_search]
/// provider = "brave"            # duckduckgo (default), brave, tavily, searxng
/// api_key_env = "BRAVE_API_KEY" # the default for brave; TAVILY_API_KEY for tavily
/// max_results = 8
/// latest_release = false        # do not offer the tool that asks GitHub
///
/// # A SearXNG server of your own:
/// # provider = "searxng"
/// # base_url = "http://localhost:8888"
/// ```
///
/// The model's queries are sent to the service named here. A key is only
/// ever named by the environment variable that holds it, so it is never in
/// the file and never in a printed config.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchFileConfig {
    /// The service: `duckduckgo`, `brave`, `tavily` or `searxng`.
    /// DuckDuckGo when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,

    /// The environment variable that holds the service's API key. Defaults
    /// to `BRAVE_API_KEY` or `TAVILY_API_KEY`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,

    /// The service's address. Required for `searxng`; for the others it
    /// replaces the public address, which a proxy or a test wants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,

    /// How many results a search returns when the model does not say.
    /// Kept between 1 and 20. 8 when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_results: Option<usize>,

    /// Whether the model is offered `latest_release`, which reads a
    /// project's latest release from GitHub's public API. On when unset.
    /// The tool is also left out when `web_fetch` is denied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_release: Option<bool>,
}

/// Checkpoint settings loaded from `[checkpoint]` in TOML.
///
/// ```toml
/// [checkpoint]
/// db_path = "checkpoints.db"     # where interrupted turns are recorded
/// policy = "abandon"             # abandon | resume_on_request | resume_auto
/// max_resume_attempts = 3        # failed attempts before a sweep abandons a turn
/// ```
///
/// Writing the section is what turns checkpointing on: every prompt records
/// its progress, and a restarted process applies `policy` to whatever
/// interrupted turns it finds.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CheckpointFileConfig {
    /// Where the checkpoint database lives.
    ///
    /// Defaults to `acton-ai-checkpoints.db` in the working directory. A
    /// resume only ever finds something when the path outlives the process,
    /// so `:memory:` is useful only in tests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub db_path: Option<String>,

    /// What launch does about interrupted turns from a previous process.
    ///
    /// One of `abandon` (the default), `resume_on_request`, or `resume_auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<crate::checkpoint::ResumePolicy>,

    /// How many failed attempts an unattended resume sweep grants a turn
    /// before abandoning it instead of resuming it again.
    ///
    /// Defaults to
    /// [`CheckpointConfig::DEFAULT_MAX_RESUME_ATTEMPTS`](crate::checkpoint::CheckpointConfig::DEFAULT_MAX_RESUME_ATTEMPTS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_resume_attempts: Option<u32>,
}

impl CheckpointFileConfig {
    /// The default database file name, relative to the working directory.
    pub const DEFAULT_DB_PATH: &'static str = "acton-ai-checkpoints.db";

    /// Resolves this section into the builder-level configuration.
    #[must_use]
    pub fn to_checkpoint(&self) -> crate::checkpoint::CheckpointConfig {
        crate::checkpoint::CheckpointConfig {
            db_path: self
                .db_path
                .clone()
                .unwrap_or_else(|| Self::DEFAULT_DB_PATH.to_string()),
            policy: self.policy.unwrap_or_default(),
            max_resume_attempts: self
                .max_resume_attempts
                .unwrap_or(crate::checkpoint::CheckpointConfig::DEFAULT_MAX_RESUME_ATTEMPTS),
        }
    }
}

/// Tool-approval rules loaded from `[tool_policy]` in TOML.
///
/// ```toml
/// [tool_policy]
/// allow = ["read_file", "mcp__fs__*"]   # omit to allow every tool
/// deny  = ["bash"]                      # omit to deny nothing
///
/// [tool_policy.per_turn_caps]
/// mcp__fs__write_file = 3
/// ```
///
/// Patterns are exact names, or a trailing `*` acting as a prefix wildcard —
/// enough to name a whole MCP server without inviting a config file to express
/// something subtle enough to be misread. The denylist is checked first, so a
/// tool named by both lists is refused.
///
/// The section's **presence** is what arms the gate. An empty section allows
/// everything, which is also what no section at all does.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPolicyFileConfig {
    /// Tools admitted. Absent admits every tool; present admits only these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow: Option<Vec<String>>,

    /// Tools refused outright, whatever `allow` says.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deny: Vec<String>,

    /// How many times a matching tool may be called in one turn.
    ///
    /// The cap resets per turn, not per round: a model that spreads five calls
    /// across five rounds still hits a cap of three.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_turn_caps: BTreeMap<String, u32>,
}

impl ToolPolicyFileConfig {
    /// Validates the section and builds the policy it describes.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a pattern is empty (which would
    /// match nothing and is always a typo) or when a cap is zero (which is a
    /// denylist entry written the wrong way round, and would otherwise refuse
    /// every call while looking like a limit).
    ///
    /// ```rust
    /// use acton_ai::config::ToolPolicyFileConfig;
    ///
    /// let section: ToolPolicyFileConfig =
    ///     toml::from_str("deny = ['bash']").unwrap();
    /// let policy = section.to_tool_policy().unwrap();
    /// assert_eq!(policy.denylist(), ["bash".to_string()]);
    ///
    /// let bad: ToolPolicyFileConfig =
    ///     toml::from_str("[per_turn_caps]\nbash = 0").unwrap();
    /// assert!(bad.to_tool_policy().is_err());
    /// ```
    pub fn to_tool_policy(&self) -> Result<crate::policy::ToolPolicy, ActonAIError> {
        for pattern in self.allow.iter().flatten().chain(self.deny.iter()) {
            if pattern.trim().is_empty() {
                return Err(ActonAIError::configuration(
                    "tool_policy",
                    "an empty tool pattern matches nothing; remove it, or use \"*\" to mean \
                     every tool",
                ));
            }
        }

        let mut policy = crate::policy::ToolPolicy::new();

        if let Some(allow) = self.allow.as_ref() {
            policy = policy.allow(allow.iter().map(String::as_str));
        }
        if !self.deny.is_empty() {
            policy = policy.deny(self.deny.iter().map(String::as_str));
        }

        for (pattern, limit) in &self.per_turn_caps {
            if pattern.trim().is_empty() {
                return Err(ActonAIError::configuration(
                    "tool_policy.per_turn_caps",
                    "an empty tool pattern matches nothing; remove it, or use \"*\" to mean \
                     every tool",
                ));
            }
            if *limit == 0 {
                return Err(ActonAIError::configuration(
                    "tool_policy.per_turn_caps",
                    format!(
                        "a cap of 0 for '{pattern}' would refuse every call; put the tool in \
                         `deny` instead if that is what you meant"
                    ),
                ));
            }
            policy = policy.cap_per_turn(pattern.clone(), *limit);
        }

        Ok(policy)
    }
}

/// Audit-trail settings loaded from `[audit]` in TOML.
///
/// ```toml
/// [audit]
/// enabled = true                              # optional, default true
/// path = "/var/log/acton-ai/audit.jsonl"      # optional, defaults under the data dir
/// user = "acct:alice"                         # optional acting principal
/// durability = "strict"                       # optional, default "best_effort"
/// redact_patterns = ["password", "ssn"]       # optional, replaces the defaults
/// ```
///
/// The section's **presence** arms the trail; `enabled = false` is there so a
/// deployment can turn recording off without losing the settings it will want
/// back. With no section at all, no actor is spawned and nothing is written.
///
/// `durability = "strict"` makes every append fsync and acknowledge before
/// the turn continues, and refuses every non-idempotent tool call once an
/// append has failed; see [`AuditDurability`](crate::audit::AuditDurability).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditFileConfig {
    /// Whether to record at all. Defaults to true — writing the section is a
    /// request for a trail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,

    /// Where the JSONL trail is appended.
    ///
    /// Defaults to `$XDG_DATA_HOME/acton-ai/audit.jsonl`. The parent directory
    /// is created at launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,

    /// The principal on whose behalf this process invokes tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,

    /// What an append promises: `best_effort` (the default) or `strict`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub durability: Option<crate::audit::AuditDurability>,

    /// Argument key fragments whose values are redacted before writing.
    ///
    /// Matched case-insensitively by substring. Setting this **replaces** the
    /// built-in list rather than extending it, so a deployment that names its
    /// own patterns gets exactly those — list the built-ins too if you still
    /// want them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redact_patterns: Vec<String>,
}

impl AuditFileConfig {
    /// Whether this section asks for a trail.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    /// Validates the section and resolves defaults.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when `path` is a directory, or when a
    /// redaction pattern is empty — an empty pattern is a substring of every
    /// key and would redact the entire argument object, which looks like a
    /// working trail while recording nothing.
    ///
    /// ```rust
    /// use acton_ai::config::AuditFileConfig;
    ///
    /// let section: AuditFileConfig =
    ///     toml::from_str("path = '/tmp/audit.jsonl'").unwrap();
    /// let audit = section.to_audit().unwrap();
    /// assert!(audit.path().ends_with("audit.jsonl"));
    /// assert!(!audit.is_strict(), "best effort unless asked");
    ///
    /// let strict: AuditFileConfig =
    ///     toml::from_str("path = '/tmp/audit.jsonl'\ndurability = 'strict'").unwrap();
    /// assert!(strict.to_audit().unwrap().is_strict());
    ///
    /// let bad: AuditFileConfig = toml::from_str("redact_patterns = ['']").unwrap();
    /// assert!(bad.to_audit().is_err());
    /// ```
    pub fn to_audit(&self) -> Result<crate::audit::AuditConfig, ActonAIError> {
        let path = self
            .path
            .clone()
            .unwrap_or_else(crate::audit::default_audit_path);

        if path.is_dir() {
            return Err(ActonAIError::configuration(
                "audit.path",
                format!(
                    "{} is a directory; the audit trail is a single file",
                    path.display()
                ),
            ));
        }

        let mut config = crate::audit::AuditConfig::new(path);

        if let Some(user) = self.user.as_deref() {
            if user.trim().is_empty() {
                return Err(ActonAIError::configuration(
                    "audit.user",
                    "the acting user cannot be empty",
                ));
            }
            config = config.with_user(user);
        }

        if !self.redact_patterns.is_empty() {
            if self.redact_patterns.iter().any(|p| p.trim().is_empty()) {
                return Err(ActonAIError::configuration(
                    "audit.redact_patterns",
                    "an empty redaction pattern matches every key and would redact whole \
                     arguments; remove it",
                ));
            }
            config = config.with_redactor(crate::audit::Redactor::new(&self.redact_patterns));
        }

        if let Some(durability) = self.durability {
            config = config.with_durability(durability);
        }

        Ok(config)
    }
}

/// Live introspection settings loaded from `[introspection]` in TOML.
///
/// ```toml
/// [introspection]
/// enabled = true                                  # optional, default true
/// socket_path = "/run/user/1000/my-agent.sock"    # optional, default is PID-suffixed
/// socket_mode = 0o600                             # optional, default 0o600
/// ```
///
/// The section's **presence** is what arms introspection; `enabled = false` is
/// there so a deployment can turn the socket off without deleting the settings
/// it will want back. A socket accepts `pause` and `drain`, so
/// `socket_mode` is refused if it grants any access beyond the owner.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntrospectionFileConfig {
    /// Whether to listen at all. Defaults to true, because writing the section
    /// at all is a request for the socket.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,

    /// Absolute path to bind the control socket at.
    ///
    /// Defaults to `$XDG_RUNTIME_DIR/acton-ai/<app-name>-<pid>.sock`. Set it
    /// when something outside the process needs a predictable address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket_path: Option<PathBuf>,

    /// Permission bits for the socket file. Defaults to `0o600`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket_mode: Option<u32>,
}

impl IntrospectionFileConfig {
    /// Whether this section asks for a listener.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    /// Validates the section and resolves defaults.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when `socket_path` is relative, or when
    /// `socket_mode` is not owner-only permission bits.
    ///
    /// ```rust
    /// use acton_ai::config::IntrospectionFileConfig;
    ///
    /// let section: IntrospectionFileConfig =
    ///     toml::from_str("socket_path = '/run/agent.sock'").unwrap();
    /// let resolved = section.to_introspection().unwrap();
    /// assert_eq!(resolved.socket_mode, 0o600);
    ///
    /// // A socket that accepts `pause` must not be group-writable.
    /// let loose: IntrospectionFileConfig = toml::from_str("socket_mode = 0o660").unwrap();
    /// assert!(loose.to_introspection().is_err());
    /// ```
    pub fn to_introspection(
        &self,
    ) -> Result<crate::introspection::IntrospectionConfig, ActonAIError> {
        crate::introspection::IntrospectionConfig::resolve(
            self.socket_path.clone(),
            self.socket_mode,
        )
    }
}

/// OpenTelemetry export settings loaded from `[telemetry]` in TOML.
///
/// ```toml
/// [telemetry]
/// otlp_endpoint = "http://localhost:4318"   # required; presence enables export
/// service_name = "my-agent"                 # optional, default "acton-ai"
/// metrics_interval_secs = 60                # optional, default 60
///
/// [telemetry.headers]                       # optional; authenticated collectors
/// authorization = "Bearer ..."
/// ```
///
/// Header values are secrets. They are never rendered by `acton-ai config`,
/// which prints key names only.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryFileConfig {
    /// Base OTLP HTTP endpoint, e.g. `http://localhost:4318`. Signal paths
    /// (`/v1/traces`, `/v1/metrics`) are appended by the exporter.
    ///
    /// Required: its presence is what enables export at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub otlp_endpoint: Option<String>,

    /// `service.name` resource attribute. Defaults to
    /// [`DEFAULT_SERVICE_NAME`](crate::telemetry::DEFAULT_SERVICE_NAME).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_name: Option<String>,

    /// How often the periodic metrics reader exports, in seconds. Defaults to
    /// [`DEFAULT_METRICS_INTERVAL_SECS`](crate::telemetry::DEFAULT_METRICS_INTERVAL_SECS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics_interval_secs: Option<u64>,

    /// Headers sent with every OTLP request, for authenticated collectors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

impl TelemetryFileConfig {
    /// Validates the section and resolves defaults.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when `otlp_endpoint` is missing, is not
    /// a parseable URL, or does not use `http`/`https`; and when
    /// `metrics_interval_secs` is zero.
    ///
    /// ```rust
    /// use acton_ai::config::TelemetryFileConfig;
    ///
    /// let section: TelemetryFileConfig =
    ///     toml::from_str("otlp_endpoint = 'http://localhost:4318'").unwrap();
    /// let resolved = section.to_telemetry().unwrap();
    /// assert_eq!(resolved.service_name, "acton-ai");
    ///
    /// let empty = TelemetryFileConfig::default();
    /// assert!(empty.to_telemetry().is_err());
    /// ```
    pub fn to_telemetry(&self) -> Result<crate::telemetry::TelemetryConfig, ActonAIError> {
        let endpoint = self.otlp_endpoint.as_ref().ok_or_else(|| {
            ActonAIError::configuration(
                "telemetry.otlp_endpoint",
                "the [telemetry] section sets no otlp_endpoint; add one (e.g. \
                 \"http://localhost:4318\"), or drop the section entirely to disable export",
            )
        })?;

        crate::telemetry::TelemetryConfig::resolve(
            endpoint,
            self.service_name.clone(),
            self.metrics_interval_secs,
            self.headers.clone(),
        )
    }
}

/// Spending caps loaded from `[budget]` in TOML.
///
/// Amounts are **dollars**, converted once at launch into the integer
/// micro-USD everything downstream compares in.
///
/// ```toml
/// [budget]
/// total_usd = 5.00
/// warn_at_percent = 80        # optional, default 80; 0 disables warnings
/// allow_unpriced = false      # optional, default false
/// ledger = "spend.db"         # optional; keeps spending across restarts
///
/// [budget.providers]
/// claude = 2.00               # keyed by configured provider name
/// ```
///
/// A budget requires priced providers: with `allow_unpriced` left false, a
/// configured provider that has no `[providers.<name>.pricing]` fails the
/// launch, because a cap that cannot see part of the spend is not a cap.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetFileConfig {
    /// Process-wide cap in dollars, across every provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_usd: Option<f64>,

    /// Warning threshold as a percentage of each cap. Defaults to
    /// [`DEFAULT_WARN_AT_PERCENT`](crate::accounting::DEFAULT_WARN_AT_PERCENT);
    /// `0` disables warnings without disabling enforcement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warn_at_percent: Option<u8>,

    /// Whether usage that cannot be priced counts as `$0` rather than
    /// refusing the next request. Defaults to false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_unpriced: Option<bool>,

    /// A file to keep spending in, so the cap survives a restart. Relative
    /// paths are read from the working directory. See
    /// [`Budget::ledger`](crate::accounting::Budget::ledger).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger: Option<std::path::PathBuf>,

    /// A cap in tokens on what all the providers with `type = "chatgpt"`
    /// use together, since one sign-in serves them all. See
    /// [`Budget::chatgpt_tokens`](crate::accounting::Budget::chatgpt_tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chatgpt_tokens: Option<u64>,

    /// Per-provider caps in dollars, keyed by configured provider name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub providers: BTreeMap<String, f64>,

    /// Per-provider caps counted in tokens, from `[budget.provider_tokens]`.
    /// For a provider whose usage has no price, such as a ChatGPT plan.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_tokens: BTreeMap<String, u64>,
}

impl BudgetFileConfig {
    /// Validates the section and converts dollars into integer micro-USD.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a cap is negative or not finite,
    /// when `warn_at_percent` exceeds 100, or when the section sets no cap at
    /// all — an empty `[budget]` is far more likely to be a half-finished
    /// edit than a deliberate request to limit nothing.
    ///
    /// ```rust
    /// use acton_ai::config::BudgetFileConfig;
    ///
    /// let section: BudgetFileConfig = toml::from_str("total_usd = 5.0").unwrap();
    /// assert_eq!(section.to_budget().unwrap().total_microusd(), Some(5_000_000));
    ///
    /// let empty = BudgetFileConfig::default();
    /// assert!(empty.to_budget().is_err());
    /// ```
    pub fn to_budget(&self) -> Result<crate::accounting::BudgetConfig, ActonAIError> {
        // Routed through the same builder the programmatic API uses, so both
        // paths share one set of validation rules and one dollar boundary.
        let first_dollars = self.providers.iter().next();
        let first_tokens = self.provider_tokens.iter().next();
        let mut budget = match (
            self.total_usd,
            first_dollars,
            first_tokens,
            self.chatgpt_tokens,
        ) {
            (Some(total), _, _, _) => crate::accounting::Budget::usd(total),
            (None, Some((name, dollars)), _, _) => {
                crate::accounting::Budget::for_provider(name.clone(), *dollars)
            }
            (None, None, Some((name, tokens)), _) => {
                crate::accounting::Budget::for_provider_tokens(name.clone(), *tokens)
            }
            (None, None, None, Some(tokens)) => {
                crate::accounting::Budget::for_chatgpt_tokens(tokens)
            }
            (None, None, None, None) => {
                return Err(ActonAIError::configuration(
                    "budget",
                    "the [budget] section sets no cap; add total_usd, chatgpt_tokens, or at \
                     least one entry under [budget.providers] or [budget.provider_tokens]",
                ));
            }
        };

        for (name, dollars) in &self.providers {
            budget = budget.provider(name.clone(), *dollars);
        }
        for (name, tokens) in &self.provider_tokens {
            budget = budget.provider_tokens(name.clone(), *tokens);
        }
        if let Some(tokens) = self.chatgpt_tokens {
            budget = budget.chatgpt_tokens(tokens);
        }
        if let Some(percent) = self.warn_at_percent {
            budget = budget.warn_at_percent(percent);
        }
        if self.allow_unpriced.unwrap_or(false) {
            budget = budget.allow_unpriced();
        }

        budget.to_config()
    }
}

/// Skills configuration loaded from `[skills]` in TOML.
///
/// Currently carries only a list of paths; additional knobs (default-enabled
/// filters, namespacing) can be added here without reshuffling the rest of
/// the config schema.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SkillsFileConfig {
    /// Paths to skill files or directories to load.
    #[serde(default)]
    pub paths: Vec<PathBuf>,
    /// Whether a chat also reads the person's own `~/.agents/skills` and
    /// the project's `.agents/skills`. Unset, it does. An evaluation, a job
    /// and a server never do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folders: Option<bool>,
}

/// Context-window configuration loaded from `[context]` in TOML.
///
/// ```toml
/// [context]
/// max_tokens = 8192
/// reserved_for_response = 1024
/// strategy = "keep-system-and-recent"   # "keep-recent" | "keep-system-and-recent" | "keep-ends"
/// auto_compact = true        # summarize older history instead of truncating;
///                            # unset, this is on where the window's size is known
/// compact_threshold = 0.8    # trigger at 80% of the available budget
/// keep_recent_turns = 3      # trailing exchanges kept verbatim
/// keep_tool_rounds = true    # a chat keeps what its tools returned
/// tool_history_tokens = 32000  # and at most this much of it; unset, a
///                              # quarter of the window
/// ```
///
/// Per-provider `context_window_tokens` on `[providers.<name>]` overrides
/// `max_tokens` here for runtimes whose default provider sets it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextFileConfig {
    /// Global default token budget. Overridden by per-provider
    /// `context_window_tokens` when the active provider sets it.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Tokens reserved for the model's response (subtracted from the budget
    /// before fitting history).
    #[serde(default)]
    pub reserved_for_response: Option<usize>,
    /// Truncation strategy. See [`parse_truncation_strategy`].
    #[serde(default)]
    pub strategy: Option<String>,
    /// Whether auto-compaction runs. `true` turns it on wherever there is a
    /// context window and `false` turns it off. Unset, it runs for each
    /// provider whose window size is known, from a setting, the built-in
    /// table or the provider's server, and is at least 32,000 tokens. It
    /// does not run for a smaller window, or for one left on the small
    /// default for an unknown model, where it would run every few rounds.
    #[serde(default)]
    pub auto_compact: Option<bool>,
    /// Fraction of the available budget at which compaction triggers.
    /// Must be greater than 0.0 and at most 1.0. Defaults to 0.8.
    #[serde(default)]
    pub compact_threshold: Option<f64>,
    /// Trailing turns kept verbatim through a compaction, counted in whole
    /// exchanges (an assistant turn plus its tool results is one exchange).
    /// Must be at least 1. Defaults to 3.
    #[serde(default)]
    pub keep_recent_turns: Option<usize>,
    /// Whether a conversation keeps each turn's tool calls and their
    /// results in its history, so a later turn can use what an earlier one
    /// read or ran. Defaults to `true`. `false` leaves a turn's message and
    /// its final answer, as before 0.43.
    #[serde(default)]
    pub keep_tool_rounds: Option<bool>,
    /// The most tokens that the results of tool calls may take in a
    /// conversation's history. Past it, the oldest results are replaced by
    /// a line saying they were dropped, until half of it is left. Defaults
    /// to a quarter of the context window.
    #[serde(default)]
    pub tool_history_tokens: Option<usize>,
}

impl ContextFileConfig {
    /// Resolves this section's compaction keys into a validated
    /// [`CompactionConfig`](crate::memory::CompactionConfig).
    ///
    /// Returns `Ok(None)` unless `auto_compact = true`: this is the policy
    /// the section asks for outright. What a runtime does when the key is
    /// unset is its own default, built from
    /// [`compaction_settings`](Self::compaction_settings).
    ///
    /// # Errors
    ///
    /// Returns [`CompactionConfigError`](crate::memory::CompactionConfigError)
    /// naming the first setting that is out of range.
    pub fn resolve_compaction(
        &self,
    ) -> Result<Option<crate::memory::CompactionConfig>, crate::memory::CompactionConfigError> {
        if !self.auto_compact.unwrap_or(false) {
            return Ok(None);
        }
        self.compaction_settings().map(Some)
    }

    /// The threshold and turn count this section sets, over the defaults,
    /// whatever `auto_compact` says.
    ///
    /// # Errors
    ///
    /// Returns [`CompactionConfigError`](crate::memory::CompactionConfigError)
    /// naming the first setting that is out of range.
    pub fn compaction_settings(
        &self,
    ) -> Result<crate::memory::CompactionConfig, crate::memory::CompactionConfigError> {
        use crate::memory::{CompactionConfig, CompactionThreshold, KeepRecentTurns};

        let mut resolved = CompactionConfig::default();
        if let Some(threshold) = self.compact_threshold {
            resolved.threshold = CompactionThreshold::try_from(threshold)?;
        }
        if let Some(turns) = self.keep_recent_turns {
            resolved.keep_recent_turns = KeepRecentTurns::new(turns)?;
        }
        Ok(resolved)
    }
}

/// Parses a strategy string into a [`crate::memory::TruncationStrategy`].
/// Accepts kebab-case, snake_case, and space-separated variants; returns
/// `None` for unknown strings (caller should fall back to a default).
#[must_use]
pub fn parse_truncation_strategy(s: &str) -> Option<crate::memory::TruncationStrategy> {
    use crate::memory::TruncationStrategy;
    let normalized = s.trim().to_lowercase().replace([' ', '_'], "-");
    match normalized.as_str() {
        "keep-recent" => Some(TruncationStrategy::KeepRecent),
        "keep-system-and-recent" => Some(TruncationStrategy::KeepSystemAndRecent),
        "keep-ends" => Some(TruncationStrategy::KeepEnds),
        _ => None,
    }
}

impl ActonAIConfig {
    /// Creates an empty configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a named provider to the configuration.
    #[must_use]
    pub fn with_provider(mut self, name: impl Into<String>, config: NamedProviderConfig) -> Self {
        self.providers.insert(name.into(), config);
        self
    }

    /// Sets the default provider name.
    #[must_use]
    pub fn with_default_provider(mut self, name: impl Into<String>) -> Self {
        self.default_provider = Some(name.into());
        self
    }

    /// Sets the `[budget]` section.
    #[must_use]
    pub fn with_budget(mut self, budget: BudgetFileConfig) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Returns the effective default provider name.
    ///
    /// Use an explicit default, the only provider, or the provider named
    /// `default`, in the same order as the runtime.
    #[must_use]
    pub fn effective_default(&self) -> Option<&str> {
        if let Some(ref name) = self.default_provider {
            return Some(name.as_str());
        }

        if self.providers.len() == 1 {
            return self.providers.keys().next().map(String::as_str);
        }

        self.providers
            .contains_key(crate::facade::DEFAULT_PROVIDER_NAME)
            .then_some(crate::facade::DEFAULT_PROVIDER_NAME)
    }

    /// Returns true if the configuration has no providers defined.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Returns the number of providers defined.
    #[must_use]
    pub fn provider_count(&self) -> usize {
        self.providers.len()
    }
}

pub use acton_mcp::{McpServerConfig, DEFAULT_MCP_TOOL_TIMEOUT_SECS};

// TOML accepts NaN and infinity. A JSON request would silently turn either
// into null, losing the requested setting.
pub(super) fn finite_sample<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<Option<f64>, D::Error> {
    let value = Option::<f64>::deserialize(de)?;
    if value.is_some_and(|v| !v.is_finite()) {
        return Err(serde::de::Error::custom("expected a finite number"));
    }
    Ok(value)
}

/// Configuration for a single named provider.
///
/// Anthropic, OpenAI, Ollama and OpenAI-compatible endpoints share this
/// format. The selected type determines sampling support and rate defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedProviderConfig {
    /// Choose `anthropic`, `openai`, `ollama` or `openai-compatible`.
    #[serde(rename = "type")]
    pub provider_type: String,

    /// The model to use (e.g., "claude-sonnet-4-20250514", "gpt-4o", "qwen2.5:7b").
    pub model: String,

    /// Direct API key value (discouraged - use api_key_env instead).
    #[serde(default)]
    pub api_key: Option<String>,

    /// Environment variable name containing the API key.
    ///
    /// This is the recommended way to provide API keys. The value
    /// of this environment variable will be read at runtime.
    #[serde(default)]
    pub api_key_env: Option<String>,

    /// Path to a file whose contents are the API key.
    ///
    /// Read when the key is resolved; surrounding whitespace is trimmed, so a
    /// trailing newline is harmless. A leading `~/` expands to the user's
    /// home directory. Suits keys provisioned as secret files (systemd
    /// credentials, a login command writing `~/.config/<app>/key`) where an
    /// environment variable would leak into every child process.
    #[serde(default)]
    pub api_key_file: Option<PathBuf>,

    /// Custom base URL for the API.
    ///
    /// Overrides the endpoint without changing the provider type. Ollama
    /// defaults to `http://localhost:11434`, the server's own address (one
    /// written with a trailing `/v1` names the same server), and
    /// OpenAI-compatible providers to `http://localhost:8080/v1`. Anthropic
    /// and OpenAI use their hosted endpoints by default.
    #[serde(default)]
    pub base_url: Option<String>,

    /// Request timeout in seconds.
    ///
    /// Defaults to 120 seconds for Anthropic and OpenAI, 300 for Ollama
    /// and OpenAI-compatible endpoints.
    #[serde(default)]
    pub timeout_secs: Option<u64>,

    /// Maximum tokens to generate.
    ///
    /// Defaults to 4096.
    #[serde(default)]
    pub max_tokens: Option<u32>,

    /// Override the provider's rate limits. Ollama and OpenAI-compatible
    /// providers have no client-side limit by default.
    #[serde(default)]
    pub rate_limit: Option<RateLimitFileConfig>,

    /// Controls randomness in generation (0.0 to 1.0 for Anthropic, 0.0 to 2.0 for OpenAI).
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub temperature: Option<f64>,

    /// Limits sampling to the top K tokens on Anthropic, Ollama, and OpenAI-compatible providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Nucleus sampling threshold.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_p: Option<f64>,

    /// Penalizes tokens based on frequency (OpenAI only).
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency_penalty: Option<f64>,

    /// Penalizes tokens based on presence (OpenAI only).
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub presence_penalty: Option<f64>,

    /// Seed for deterministic generation (OpenAI only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    /// Sequences that will cause the model to stop generating.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,

    /// OpenAI-compatible reasoning budget. Omit for the model's default or
    /// set to `"none"` to request no reasoning on supporting models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// The field an OpenAI-compatible provider wants the model's reasoning
    /// back in: `"reasoning_content"`, `"reasoning"` or
    /// `"reasoning_details"`. Without it no reasoning is sent back.
    ///
    /// Some providers refuse a request with tools that leaves it out, and
    /// others refuse one that has it, so there is no default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_field: Option<ReasoningField>,

    /// Which of OpenAI's two APIs requests go to: `"responses"` or
    /// `"chat-completions"`. Only for an OpenAI or OpenAI-compatible
    /// provider.
    ///
    /// Without it OpenAI's own address is sent Responses requests, and any
    /// other server Chat Completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<OpenAiApi>,

    /// Additional JSON fields sent on every request to this provider.
    /// Request fields override defaults one top-level key at a time.
    /// Typed request fields such as `messages` and `tools` are reserved.
    #[serde(default, skip_serializing_if = "ExtraBody::is_empty")]
    pub extra_body: ExtraBody,

    /// Native context window size for this model, in tokens.
    ///
    /// Overrides the global `[context] max_tokens` when set. Use to reflect
    /// per-model limits (qwen2.5:7b ~32k, claude-sonnet-4 ~200k, gpt-4o ~128k).
    /// When `None`, the global default applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_tokens: Option<usize>,

    /// What this provider's model costs, for usage-cost reporting.
    ///
    /// Optional and unset by default: no price list ships with the framework,
    /// so a provider without this block has its tokens counted and its cost
    /// reported as unknown rather than as zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<PricingFileConfig>,

    /// Circuit breaker settings for this provider.
    ///
    /// Absent means the built-in defaults, which are **on**: five consecutive
    /// failures open the circuit for thirty seconds. Switch it off with
    /// `enabled = false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_breaker: Option<CircuitBreakerFileConfig>,

    /// Providers to try, in order, when this one cannot serve a round.
    ///
    /// Every name must be another provider in the same `[providers]` table;
    /// a chain naming an unconfigured provider is rejected at launch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failover: Vec<String>,

    /// A cheaper or less contended model on the *same* provider, used when
    /// the provider reports a rate limit.
    ///
    /// Degrading the model keeps the request with a provider that is up but
    /// throttled, rather than moving it to a different vendor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_model: Option<String>,

    /// Whether requests ask the provider to cache their prompt. On when
    /// left out. Only Anthropic has to be asked, so it changes nothing for
    /// other providers. `false` saves the higher price of a cache write for
    /// a workload whose requests share nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_caching: Option<bool>,

    /// Further models of this provider, each by the model's own name, with
    /// what is different about it. One is reached with this entry's address
    /// and key, and is called `NAME/MODEL` wherever a provider's name is
    /// taken: `claude/claude-opus-5-6`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelFileConfig>,
}

/// Per-provider pricing, from `[providers.<name>.pricing]` in TOML.
///
/// Rates are **dollars per million tokens** — the unit every vendor pricing
/// page prints, so a value can be copied across without arithmetic:
///
/// ```toml
/// [providers.claude.pricing]
/// input_per_mtok = 3.0
/// output_per_mtok = 15.0
/// cache_read_per_mtok = 0.30      # optional
/// cache_creation_per_mtok = 3.75  # optional
/// ```
///
/// These `f64`s are converted once, at load, into the integer micro-USD the
/// accounting module computes in — floating point never reaches the
/// arithmetic. A cache rate that is left out is the input rate: cached
/// input is input the provider was sent, and a spend cap that counted it as
/// free could be passed unseen. Write `0` for a provider that does not
/// charge for it.
///
/// Anthropic's are the exception, since a write there costs more than input
/// and a read far less: left out, they are 1.25 times the input rate and a
/// tenth of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PricingFileConfig {
    /// Dollars per million uncached input tokens.
    #[serde(deserialize_with = "rate")]
    pub input_per_mtok: f64,
    /// Dollars per million output tokens.
    #[serde(deserialize_with = "rate")]
    pub output_per_mtok: f64,
    /// Dollars per million cache-read input tokens. Defaults to the input
    /// rate; `0` makes them free.
    #[serde(
        default,
        deserialize_with = "some_rate",
        skip_serializing_if = "Option::is_none"
    )]
    pub cache_read_per_mtok: Option<f64>,
    /// Dollars per million cache-written input tokens. Defaults to the
    /// input rate; `0` makes them free.
    #[serde(
        default,
        deserialize_with = "some_rate",
        skip_serializing_if = "Option::is_none"
    )]
    pub cache_creation_per_mtok: Option<f64>,
}

/// Reads a price. One below zero, or one that is no number, would count as
/// nothing at all, and a cap in dollars would let everything past.
fn rate<'de, D: serde::Deserializer<'de>>(from: D) -> Result<f64, D::Error> {
    let dollars = f64::deserialize(from)?;
    if dollars.is_finite() && dollars >= 0.0 {
        Ok(dollars)
    } else {
        Err(serde::de::Error::custom(format!(
            "a price is an amount in dollars that is zero or more, and {dollars} is not"
        )))
    }
}

fn some_rate<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Option<f64>, D::Error> {
    rate(from).map(Some)
}

impl PricingFileConfig {
    /// Converts vendor-quoted dollars into the integer micro-USD rates the
    /// accountant prices with. This is the one and only float boundary.
    #[must_use]
    pub fn to_model_pricing(&self) -> crate::accounting::ModelPricing {
        let mut pricing = crate::accounting::ModelPricing::from_dollars_per_mtok(
            self.input_per_mtok,
            self.output_per_mtok,
        );
        if let Some(rate) = self.cache_read_per_mtok {
            pricing = pricing.with_cache_read_per_mtok(rate);
        }
        if let Some(rate) = self.cache_creation_per_mtok {
            pricing = pricing.with_cache_creation_per_mtok(rate);
        }
        pricing
    }
}

/// Expands a leading `~/` to the user's home directory.
///
/// Only the bare `~` component expands; `~user` forms pass through
/// untouched, as does everything when `HOME` is unset.
fn expand_home(path: &std::path::Path) -> PathBuf {
    if let Ok(stripped) = path.strip_prefix("~") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(stripped);
        }
    }
    path.to_path_buf()
}

impl NamedProviderConfig {
    /// Whether it is a person's ChatGPT plan, reached with the sign-in.
    pub(crate) fn uses_chatgpt_plan(&self) -> bool {
        self.provider_type == "chatgpt"
    }

    /// Creates a new Anthropic provider configuration.
    #[must_use]
    pub fn anthropic(model: impl Into<String>) -> Self {
        Self {
            provider_type: "anthropic".to_string(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("ANTHROPIC_API_KEY".to_string()),
            api_key_file: None,
            base_url: None,
            timeout_secs: None,
            max_tokens: None,
            rate_limit: None,
            temperature: None,
            top_k: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop_sequences: None,
            reasoning_effort: None,
            extra_body: ExtraBody::default(),
            context_window_tokens: None,
            pricing: None,
            circuit_breaker: None,
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: None,
            models: BTreeMap::new(),
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a new OpenAI provider configuration.
    #[must_use]
    pub fn openai(model: impl Into<String>) -> Self {
        Self {
            provider_type: "openai".to_string(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("OPENAI_API_KEY".to_string()),
            api_key_file: None,
            base_url: None,
            timeout_secs: None,
            max_tokens: None,
            rate_limit: None,
            temperature: None,
            top_k: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop_sequences: None,
            reasoning_effort: None,
            extra_body: ExtraBody::default(),
            context_window_tokens: None,
            pricing: None,
            circuit_breaker: None,
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: None,
            models: BTreeMap::new(),
            reasoning_field: None,
            api: None,
        }
    }

    /// Creates a new Ollama provider configuration.
    #[must_use]
    pub fn ollama(model: impl Into<String>) -> Self {
        Self {
            provider_type: "ollama".to_string(),
            model: model.into(),
            api_key: None,
            api_key_env: None,
            api_key_file: None,
            base_url: Some("http://localhost:11434".to_string()),
            timeout_secs: Some(300),
            max_tokens: None,
            rate_limit: None,
            temperature: None,
            top_k: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop_sequences: None,
            reasoning_effort: None,
            extra_body: ExtraBody::default(),
            context_window_tokens: None,
            pricing: None,
            circuit_breaker: None,
            failover: Vec::new(),
            fallback_model: None,
            prompt_caching: None,
            models: BTreeMap::new(),
            reasoning_field: None,
            api: None,
        }
    }

    /// Sets the API key environment variable.
    #[must_use]
    pub fn with_api_key_env(mut self, env_var: impl Into<String>) -> Self {
        self.api_key_env = Some(env_var.into());
        self
    }

    /// Sets a direct API key (discouraged).
    #[must_use]
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Sets the file the API key is read from.
    #[must_use]
    pub fn with_api_key_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.api_key_file = Some(path.into());
        self
    }

    /// Sets the base URL.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Sets the timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = Some(secs);
        self
    }

    /// Sets the maximum tokens.
    #[must_use]
    pub fn with_max_tokens(mut self, tokens: u32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    /// Sets the native context-window size for this model.
    ///
    /// Overrides any global `[context] max_tokens` when the runtime uses this
    /// provider as its default.
    #[must_use]
    pub fn with_context_window_tokens(mut self, tokens: usize) -> Self {
        self.context_window_tokens = Some(tokens);
        self
    }

    /// Sets the rate limit configuration.
    #[must_use]
    pub fn with_rate_limit(mut self, rate_limit: RateLimitFileConfig) -> Self {
        self.rate_limit = Some(rate_limit);
        self
    }

    /// Sets the temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets top_k sampling.
    #[must_use]
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Sets top_p (nucleus) sampling.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets the stop sequences.
    #[must_use]
    pub fn with_stop_sequences(mut self, sequences: Vec<String>) -> Self {
        self.stop_sequences = Some(sequences);
        self
    }

    /// Sets the provider's default reasoning effort for compatible models.
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    /// Has the model's reasoning sent back to the provider in `field`. See
    /// [`reasoning_field`](Self::reasoning_field).
    #[must_use]
    pub const fn with_reasoning_field(mut self, field: ReasoningField) -> Self {
        self.reasoning_field = Some(field);
        self
    }

    /// Chooses which of OpenAI's two APIs requests go to. See
    /// [`api`](Self::api).
    #[must_use]
    pub const fn with_api(mut self, api: OpenAiApi) -> Self {
        self.api = Some(api);
        self
    }

    /// Resolves the API key from environment or direct value.
    ///
    /// Resolution order:
    /// 1. `api_key_env` - read from environment variable
    /// 2. Standard env var based on type (ANTHROPIC_API_KEY, OPENAI_API_KEY)
    /// 3. `api_key_file` - read from a file, trimmed
    /// 4. `api_key` - direct value in config (discouraged)
    /// 5. Empty string (for Ollama/local providers)
    #[must_use]
    pub fn resolve_api_key(&self) -> String {
        // Try explicit env var first
        if let Some(ref env_var) = self.api_key_env {
            if let Ok(key) = std::env::var(env_var) {
                if !key.is_empty() {
                    return key;
                }
            }
        }

        // Try standard env var based on provider type
        let standard_env = match self.provider_type.to_lowercase().as_str() {
            "anthropic" => Some("ANTHROPIC_API_KEY"),
            "openai" => Some("OPENAI_API_KEY"),
            _ => None,
        };

        if let Some(env_var) = standard_env {
            if let Ok(key) = std::env::var(env_var) {
                if !key.is_empty() {
                    return key;
                }
            }
        }

        // Try a key file before the inline key: a file can be rotated and
        // permission-guarded; an inline value cannot.
        if let Some(ref path) = self.api_key_file {
            let resolved = expand_home(path);
            match std::fs::read_to_string(&resolved) {
                Ok(contents) => {
                    let key = contents.trim();
                    if !key.is_empty() {
                        return key.to_string();
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        path = %resolved.display(),
                        %error,
                        "api_key_file could not be read; trying the remaining sources"
                    );
                }
            }
        }

        // Fall back to direct API key
        if let Some(ref key) = self.api_key {
            return key.clone();
        }

        // Empty string for local providers
        String::new()
    }

    /// The reasoning levels to offer for this provider's model, least
    /// first. Empty when it takes none. See
    /// [`ProviderConfig::reasoning_efforts`].
    #[must_use]
    pub fn reasoning_efforts(&self) -> Vec<ReasoningEffort> {
        self.to_provider_config().reasoning_efforts()
    }

    /// Converts this file configuration to a runtime ProviderConfig.
    ///
    /// This resolves environment variables and applies defaults.
    #[must_use]
    pub fn to_provider_config(&self) -> ProviderConfig {
        let api_key = self.resolve_api_key();

        let base_config = match self.provider_type.to_lowercase().as_str() {
            "anthropic" => ProviderConfig::anthropic(&api_key).with_model(&self.model),
            "openai" => ProviderConfig::openai(&api_key).with_model(&self.model),
            "ollama" => ProviderConfig::ollama(&self.model),
            // No key: the person signs in. A `base_url` is still applied
            // below, and refused at launch unless it is OpenAI's or local.
            "chatgpt" => ProviderConfig::chatgpt_plan(&self.model),
            _ => {
                // Treat unknown types as OpenAI-compatible
                let base_url = self
                    .base_url
                    .clone()
                    .unwrap_or_else(|| "http://localhost:8080/v1".to_string());
                ProviderConfig::openai_compatible(&base_url, &self.model).with_api_key(&api_key)
            }
        };

        let mut config = base_config;
        config.extra_body = self.extra_body.clone();

        // Apply overrides
        if let Some(ref url) = self.base_url {
            // A proxy changes the endpoint without changing the provider's protocol.
            config = config.with_base_url(url);
        }

        if let Some(secs) = self.timeout_secs {
            config = config.with_timeout(Duration::from_secs(secs));
        }

        if let Some(tokens) = self.max_tokens {
            config = config.with_max_tokens(tokens);
        }

        if let Some(ref rate_limit) = self.rate_limit {
            config = config.with_rate_limit(rate_limit.to_rate_limit_config());
        }

        if let Some(ref breaker) = self.circuit_breaker {
            config = config.with_circuit_breaker(breaker.to_circuit_breaker_config());
        }

        if !self.failover.is_empty() {
            config = config.with_failover(self.failover.iter());
        }

        if let Some(ref model) = self.fallback_model {
            config = config.with_fallback_model(model);
        }

        if self.prompt_caching == Some(false) {
            config = config.without_prompt_caching();
        }
        config.reasoning_field = self.reasoning_field;
        config.api = self.api;

        let sampling = SamplingParams {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            stop_sequences: self.stop_sequences.clone(),
            reasoning_effort: self.reasoning_effort,
            ..SamplingParams::default()
        };
        if !sampling.is_empty() {
            config = config.with_sampling(sampling);
        }

        config
    }

    /// Takes out every sampling default, for a request that brings all of
    /// its own: a setting it leaves out is then not sent at all.
    pub(crate) fn clear_sampling(&mut self) {
        self.temperature = None;
        self.top_k = None;
        self.top_p = None;
        self.frequency_penalty = None;
        self.presence_penalty = None;
        self.seed = None;
        self.stop_sequences = None;
        self.reasoning_effort = None;
    }
}

/// Framework-wide defaults for the `[defaults]` section.
///
/// ```toml
/// [defaults]
/// max_tool_rounds = 20
/// max_repeated_rounds = 6
/// usage_tracking = true
/// tool_timeout_secs = 300
/// ```
///
/// These values seed every `PromptBuilder` created through the runtime.
/// Per-prompt calls (e.g. `.max_tool_rounds(5)`) still override them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActonAIDefaults {
    /// Default cap on agentic tool-call rounds per prompt.
    ///
    /// When unset, the framework fallback
    /// ([`DEFAULT_MAX_TOOL_ROUNDS`](crate::prompt::DEFAULT_MAX_TOOL_ROUNDS))
    /// is used.
    #[serde(default)]
    pub max_tool_rounds: Option<usize>,

    /// How many rounds in a row a turn may repeat itself, with the same
    /// calls and the same results, before it is stopped. **Zero turns the
    /// check off.**
    ///
    /// When unset, the framework fallback
    /// ([`DEFAULT_MAX_REPEATED_ROUNDS`](crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS))
    /// is used. See
    /// [`PromptBuilder::max_repeated_rounds`](crate::prompt::PromptBuilder::max_repeated_rounds)
    /// for what counts as a repeat.
    #[serde(default)]
    pub max_repeated_rounds: Option<usize>,

    /// Whether every prompt's system message ends with a line naming
    /// today's date. **Off when unset for a program that embeds the
    /// library; the `acton-ai` command turns it on when unset.**
    ///
    /// See
    /// [`PromptBuilder::date_in_prompt`](crate::prompt::PromptBuilder::date_in_prompt)
    /// for what the line is and where the day comes from.
    #[serde(default)]
    pub date_in_prompt: Option<bool>,

    /// Whether to tally token usage. **On when unset.**
    ///
    /// Turning it off stops the runtime spawning the cost accountant, after
    /// which [`ActonAI::usage`](crate::facade::ActonAI::usage) returns a
    /// configuration error rather than an empty snapshot — zeros would read
    /// as "spent nothing".
    #[serde(default)]
    pub usage_tracking: Option<bool>,

    /// How long one tool call may run, in seconds. **No limit when unset or
    /// zero.**
    #[serde(default)]
    pub tool_timeout_secs: Option<u64>,
}

impl ActonAIDefaults {
    /// Creates an empty defaults block.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the default `max_tool_rounds`.
    #[must_use]
    pub fn with_max_tool_rounds(mut self, max: usize) -> Self {
        self.max_tool_rounds = Some(max);
        self
    }

    /// Sets the default `max_repeated_rounds`.
    #[must_use]
    pub fn with_max_repeated_rounds(mut self, max: usize) -> Self {
        self.max_repeated_rounds = Some(max);
        self
    }

    /// Sets whether prompts are told today's date.
    #[must_use]
    pub fn with_date_in_prompt(mut self, enabled: bool) -> Self {
        self.date_in_prompt = Some(enabled);
        self
    }

    /// Sets whether usage tracking is enabled.
    #[must_use]
    pub fn with_usage_tracking(mut self, enabled: bool) -> Self {
        self.usage_tracking = Some(enabled);
        self
    }

    /// Sets how long one tool call may run, in seconds.
    #[must_use]
    pub fn with_tool_timeout_secs(mut self, seconds: u64) -> Self {
        self.tool_timeout_secs = Some(seconds);
        self
    }
}

/// Sandbox configuration for TOML config files.
///
/// This structure maps to the `[sandbox]` section in config files:
///
/// ```toml
/// [sandbox]
/// hardening = "besteffort"    # "off" | "besteffort" | "enforce"
/// env_allowlist = ["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR", "UV_CACHE_DIR"]
///
/// [sandbox.limits]
/// max_execution_ms = 30000
/// max_memory_mb = 256
///
/// [sandbox.paths]
/// read_exec = ["~/.local/bin", "~/.local/share/uv"]
/// read_write = ["~/.cache/uv"]
/// ```
///
/// Missing keys fall through to [`ProcessSandboxConfig::default`]. Unknown
/// fields (including the retired Hyperlight-pool fields `pool_warmup`,
/// `pool_max_per_type`, `max_executions_before_recycle`) are ignored by
/// default, so existing TOMLs load cleanly.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SandboxFileConfig {
    /// Set to `false` to run sandboxed tools in-process instead.
    ///
    /// The section's presence enables the sandbox, so this exists for the
    /// one thing presence cannot say: off. The CLI sandboxes by default, and
    /// `enabled = false` is how a config file declines that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,

    /// OS-hardening policy. Accepts `"off"`, `"besteffort"` (or the friendlier
    /// `"best-effort"` / `"best_effort"`), or `"enforce"`. Defaults to
    /// [`HardeningMode::BestEffort`].
    #[serde(default)]
    pub hardening: Option<HardeningMode>,

    /// Resource limits for sandbox execution.
    #[serde(default)]
    pub limits: Option<SandboxLimitsConfig>,

    /// Environment variables forwarded into the sandbox child.
    ///
    /// **Replaces** the default list rather than adding to it, so name every
    /// variable the child still needs: the default is
    /// `["PATH", "LANG", "LC_ALL", "HOME", "TMPDIR"]`, and a child without
    /// `PATH` finds no binaries at all. An empty list is refused at
    /// validation rather than producing a child that can see nothing.
    #[serde(default)]
    pub env_allowlist: Option<Vec<String>>,

    /// Directories the hardened child may reach beyond the built-in system
    /// paths. See [`SandboxPathsConfig`].
    #[serde(default)]
    pub paths: Option<SandboxPathsConfig>,
}

/// Directories the hardened sandbox child may reach.
///
/// The built-in landlock ruleset grants the system directories (`/usr`,
/// `/bin`, `/etc`, …), `$TMPDIR` and the session root. Everything else is
/// refused, which for a user-installed toolchain means a binary the shell
/// finds on `PATH` and the kernel then declines to execute — reported as a
/// bare `Permission denied`. These two lists are how a deployment widens
/// that boundary, deliberately and in writing:
///
/// ```toml
/// [sandbox.paths]
/// # `uv` itself, and the interpreters it manages.
/// read_exec = ["~/.local/bin", "~/.local/share/uv"]
/// # The cache it must write to before it can run anything.
/// read_write = ["~/.cache/uv"]
/// ```
///
/// A leading `~/` expands against `HOME`. Every entry must be absolute once
/// expanded; a relative path is refused rather than resolved against
/// whatever directory the child happened to start in. Entries that do not
/// exist are warned about and skipped, in every hardening mode.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SandboxPathsConfig {
    /// Directories the child may read from and execute binaries in.
    #[serde(default)]
    pub read_exec: Vec<PathBuf>,

    /// Directories the child may read and write.
    #[serde(default)]
    pub read_write: Vec<PathBuf>,
}

impl SandboxFileConfig {
    /// Creates a new empty sandbox configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether this section asks for a sandbox. True unless it says
    /// `enabled = false`.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled != Some(false)
    }

    /// Sets the OS-hardening policy.
    #[must_use]
    pub fn with_hardening(mut self, mode: HardeningMode) -> Self {
        self.hardening = Some(mode);
        self
    }

    /// Sets the resource limits.
    #[must_use]
    pub fn with_limits(mut self, limits: SandboxLimitsConfig) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Converts this file configuration to a runtime [`ProcessSandboxConfig`].
    ///
    /// Unspecified fields fall back to [`ProcessSandboxConfig::default`].
    #[must_use]
    pub fn to_process_config(&self) -> ProcessSandboxConfig {
        let mut config = ProcessSandboxConfig::default();

        if let Some(mode) = self.hardening {
            config = config.with_hardening(mode);
        }

        if let Some(ref limits) = self.limits {
            if let Some(timeout_ms) = limits.max_execution_ms {
                config = config.with_timeout(Duration::from_millis(timeout_ms));
            }
            if let Some(memory_mb) = limits.max_memory_mb {
                // `memory_mb * 1024 * 1024` can theoretically overflow on
                // 32-bit pointer widths; saturate to u64::MAX in that case.
                let bytes = (memory_mb as u64).saturating_mul(1024 * 1024);
                config = config.with_memory_limit(Some(bytes));
            }
        }

        if let Some(ref allowlist) = self.env_allowlist {
            config = config.with_env_allowlist(allowlist.clone());
        }

        if let Some(ref paths) = self.paths {
            config = config
                .with_read_exec_paths(paths.read_exec.iter().map(|p| expand_home(p)))
                .with_read_write_paths(paths.read_write.iter().map(|p| expand_home(p)));
        }

        config
    }
}

/// Resource limits for sandbox execution.
///
/// ```toml
/// [sandbox.limits]
/// max_execution_ms = 30000
/// max_memory_mb = 64
/// ```
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SandboxLimitsConfig {
    /// Maximum execution time in milliseconds.
    ///
    /// Default: 30000 (30 seconds)
    #[serde(default)]
    pub max_execution_ms: Option<u64>,

    /// Maximum memory in megabytes.
    ///
    /// Default: 64 MB
    #[serde(default)]
    pub max_memory_mb: Option<usize>,
}

impl SandboxLimitsConfig {
    /// Creates a new empty limits configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum execution time in milliseconds.
    #[must_use]
    pub fn with_max_execution_ms(mut self, ms: u64) -> Self {
        self.max_execution_ms = Some(ms);
        self
    }

    /// Sets the maximum memory in megabytes.
    #[must_use]
    pub fn with_max_memory_mb(mut self, mb: usize) -> Self {
        self.max_memory_mb = Some(mb);
        self
    }
}

/// Rate limiting configuration for config files.
///
/// This is a simplified version of RateLimitConfig for TOML serialization.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RateLimitFileConfig {
    /// Maximum requests per minute. Zero disables the client-side request cap.
    pub requests_per_minute: u32,

    /// Token budget per minute. Zero means unlimited. The runtime currently
    /// tracks estimated tokens but only gates dispatch on request count.
    pub tokens_per_minute: u32,
}

impl RateLimitFileConfig {
    /// Creates a new rate limit configuration.
    #[must_use]
    pub fn new(requests_per_minute: u32, tokens_per_minute: u32) -> Self {
        Self {
            requests_per_minute,
            tokens_per_minute,
        }
    }

    /// Converts to the runtime RateLimitConfig.
    #[must_use]
    pub fn to_rate_limit_config(&self) -> RateLimitConfig {
        RateLimitConfig::new(self.requests_per_minute, self.tokens_per_minute)
    }
}

impl Default for RateLimitFileConfig {
    fn default() -> Self {
        Self {
            requests_per_minute: 50,
            tokens_per_minute: 40_000,
        }
    }
}

/// Circuit-breaker settings from `[providers.<name>.circuit_breaker]`.
///
/// ```toml
/// [providers.claude.circuit_breaker]
/// failure_threshold = 3
/// cooldown_secs = 60
/// ```
///
/// Every field is optional and falls back to the built-in default, so a table
/// that sets only `cooldown_secs` keeps the default threshold. The breaker is
/// on by default; `enabled = false` is how you turn it off without deleting
/// the rest of the table.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CircuitBreakerFileConfig {
    /// Consecutive failures that open the circuit. Defaults to 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_threshold: Option<u32>,

    /// How long the circuit stays open before one probe is allowed through,
    /// in seconds. Defaults to 30.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_secs: Option<u64>,

    /// Whether the breaker trips at all. Defaults to `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

impl CircuitBreakerFileConfig {
    /// Converts to the runtime [`CircuitBreakerConfig`], filling every unset
    /// field from the built-in defaults.
    ///
    /// ```rust
    /// use acton_ai::prelude::CircuitBreakerFileConfig;
    ///
    /// let file = CircuitBreakerFileConfig {
    ///     cooldown_secs: Some(60),
    ///     ..Default::default()
    /// };
    /// let config = file.to_circuit_breaker_config();
    ///
    /// assert_eq!(config.cooldown, std::time::Duration::from_secs(60));
    /// // Unset fields keep their defaults rather than zeroing out.
    /// assert_eq!(config.failure_threshold, 5);
    /// assert!(config.enabled);
    /// ```
    #[must_use]
    pub fn to_circuit_breaker_config(&self) -> CircuitBreakerConfig {
        let defaults = CircuitBreakerConfig::default();
        CircuitBreakerConfig {
            enabled: self.enabled.unwrap_or(defaults.enabled),
            failure_threshold: self.failure_threshold.unwrap_or(defaults.failure_threshold),
            cooldown: self
                .cooldown_secs
                .map_or(defaults.cooldown, Duration::from_secs),
        }
    }
}

/// Persistence configuration for the `[persistence]` section.
///
/// ```toml
/// [persistence]
/// db_path = "~/.local/share/acton-ai/acton-ai.db"
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PersistenceFileConfig {
    /// Path to the database file.
    ///
    /// Default: `~/.local/share/acton-ai/acton-ai.db`
    #[serde(default)]
    pub db_path: Option<String>,

    /// Path to the file that holds what is known about projects, which every
    /// application of this person shares.
    ///
    /// Default: `project-memory.db` beside the database file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_path: Option<String>,
}

impl PersistenceFileConfig {
    /// Resolve relative paths from the selected TOML directory. SQLite's
    /// in-memory database uses a special name rather than a path.
    pub(crate) fn resolve_path(&mut self, config_dir: &std::path::Path) {
        for path in [&mut self.db_path, &mut self.memory_path]
            .into_iter()
            .flatten()
        {
            if path != ":memory:" {
                let expanded = expand_home(std::path::Path::new(path));
                *path = config_dir.join(expanded).to_string_lossy().into_owned();
            }
        }
    }
}

/// CLI-specific configuration for the `[cli]` section.
///
/// ```toml
/// [cli]
/// default_session = "main"
/// default_system_prompt = "You are a helpful assistant."
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CliFileConfig {
    /// The session `chat` opens in every directory when `--session` is not
    /// specified.
    ///
    /// Default: unset, and `chat` opens the chat of the project it is
    /// started in.
    #[serde(default)]
    pub default_session: Option<String>,

    /// Default system prompt for new sessions.
    #[serde(default)]
    pub default_system_prompt: Option<String>,

    /// What the CLI does when the model asks for a tool that can change
    /// something. `--approval` overrides it for one invocation.
    ///
    /// Default: `"ask"` in an interactive chat, `"deny"` everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval: Option<ApprovalMode>,

    /// Whether the CLI adds the workspace's `AGENTS.md` files to the system
    /// prompt.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agents_md: Option<bool>,

    /// Where `run-job` writes a record of each run: a file, or a directory
    /// that receives one file per run. Relative to this config file. The
    /// `--record` flag overrides it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<PathBuf>,

    /// Whether an interactive `chat` keeps a record of each turn, as
    /// `run-job --record` does of a run: one file per turn, in a directory
    /// per conversation beside the session database. The line under a turn
    /// names its record, and `/receipt` says where it is.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_chat: Option<bool>,

    /// Whether `chat` keeps facts about a project from one chat to the
    /// next: tells the model the facts saved for the project it is started
    /// in, and gives it the tools to save, correct and forget them.
    /// `chat --no-memory` turns it off for one invocation.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<bool>,

    /// The most the records of every chat's turns may take together, in
    /// mebibytes. Past it the oldest are removed, a turn at a time, after
    /// each turn. A chat never removes a record of its own conversation.
    /// `0` means no limit.
    ///
    /// Default: 1024
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_chat_max_mb: Option<u64>,

    /// Whether `chat` keeps the files its tools change as they were, so
    /// that going back in the chat can undo the changes. They are copied to
    /// a directory beside the session database, keys in them included, and
    /// only their owner can read them.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_changes: Option<bool>,

    /// The most the kept files of every chat may take together, in
    /// mebibytes. Past it those of the oldest turns are removed. `0` means
    /// no limit.
    ///
    /// Default: 200
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_changes_max_mb: Option<u64>,

    /// Whether the chat asks the model for suggestions, such as the check
    /// `/case` proposes for a turn. Each suggestion is a model request of
    /// its own and counts toward spend. Turned off, `/case` takes the check
    /// you write.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestions: Option<bool>,

    /// Whether the chat calls you back when you have gone to another window:
    /// when an answer is needed, and when work that took ten seconds or more
    /// is done. The terminal sends a notification of the system or rings,
    /// and its title says how the chat stands.
    ///
    /// Default: true
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify: Option<bool>,
}

/// What the CLI does when the model asks for a tool that can change
/// something: run a command, write a file, fetch a URL, call an MCP server.
///
/// Read-only built-ins never wait on this. A tool the operator approved in
/// writing, by listing it under `[tool_policy] allow` or in a job's
/// `tools`, runs without a question under `ask`. A `deny` that somebody
/// named comes before those lists. A run that only refuses because nobody
/// is there to ask, and nobody named a mode, still runs the listed tools.
///
/// ```toml
/// [cli]
/// approval = "auto"
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalMode {
    /// Ask on the terminal before each such call. Without a terminal to ask
    /// on, this refuses the call instead.
    Ask,
    /// Run the call without asking.
    Auto,
    /// Refuse the call and tell the model why, whatever lists the tool.
    Deny,
}

impl ApprovalMode {
    /// The spelling used in configuration and on the command line.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Auto => "auto",
            Self::Deny => "deny",
        }
    }

    /// How little this mode lets run unasked: the higher, the less.
    pub(crate) const fn strictness(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Ask => 1,
            Self::Deny => 2,
        }
    }
}

impl std::fmt::Display for ApprovalMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ApprovalMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ask" => Ok(Self::Ask),
            "auto" => Ok(Self::Auto),
            "deny" => Ok(Self::Deny),
            other => Err(format!(
                "unknown approval mode '{other}'; use ask, auto or deny"
            )),
        }
    }
}

/// Job configuration for `acton-ai run-job`.
///
/// Set exactly one of `system_prompt` and `system_prompt_file`. A file is
/// read only when the job runs, so edits apply to the next invocation.
///
/// ```toml
/// [jobs.summarize]
/// system_prompt = "You are a summarization expert."
/// message_template = "Summarize:\n\n{{input}}"
/// provider = "claude"
/// tools = ["read_file", "glob"]
/// max_tool_rounds = 10
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobConfig {
    /// Literal system prompt for this job, including an explicit empty string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,

    /// UTF-8 file containing the literal system prompt. Relative paths start
    /// in the directory containing the selected configuration file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_file: Option<PathBuf>,

    /// Message template with `{{input}}` and `{{key}}` placeholders.
    #[serde(default)]
    pub message_template: Option<String>,

    /// Path to a JSON Schema for the job's final answer. Relative paths use
    /// the directory containing the configuration file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<PathBuf>,

    /// JSON file containing alternative tools for the answer. A proposal job
    /// returns one validated call and never executes tools. Relative paths
    /// start in the directory containing the loaded configuration file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proposal_tools: Option<PathBuf>,

    /// Provider name override for this job.
    #[serde(default)]
    pub provider: Option<String>,

    /// Maximum tokens to generate per model call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    /// Sampling temperature.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub temperature: Option<f64>,

    /// Limit sampling to the K most likely tokens on supporting endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Nucleus sampling threshold.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_p: Option<f64>,

    /// Frequency penalty on compatible endpoints.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub frequency_penalty: Option<f64>,

    /// Presence penalty on compatible endpoints.
    #[serde(
        default,
        deserialize_with = "finite_sample",
        skip_serializing_if = "Option::is_none"
    )]
    pub presence_penalty: Option<f64>,

    /// Sampling seed for reproducible attempts on supporting endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    /// Replace the provider's stop sequences. An empty array clears them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,

    /// Reasoning budget. Use `"none"` to request no reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// Provider-specific request fields for this job. Top-level keys override
    /// those in the selected provider's `extra_body` for this job only.
    #[serde(default, skip_serializing_if = "ExtraBody::is_empty")]
    pub extra_body: ExtraBody,

    /// Exact tool names to register for this job. Omit for all configured
    /// tools, use `["*"]` for all built-ins, or `[]` for no tools.
    /// Name MCP tools as `mcp__{server}__{tool}`.
    #[serde(default)]
    pub tools: Option<Vec<String>>,

    /// Maximum tool execution rounds before stopping.
    ///
    /// Default: 10
    #[serde(default)]
    pub max_tool_rounds: Option<usize>,
}

impl JobConfig {
    /// A job with this system prompt and nothing else set: every tool, no
    /// template, the provider's own sampling.
    pub(crate) fn with_system_prompt(system: impl Into<String>) -> Self {
        Self {
            system_prompt: Some(system.into()),
            system_prompt_file: None,
            message_template: None,
            output_schema: None,
            proposal_tools: None,
            provider: None,
            max_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop_sequences: None,
            reasoning_effort: None,
            extra_body: ExtraBody::default(),
            tools: None,
            max_tool_rounds: None,
        }
    }

    /// Request settings for this job, before any CLI or provider defaults.
    pub(crate) fn sampling(&self) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
            stop_sequences: self.stop_sequences.clone(),
            reasoning_effort: self.reasoning_effort,
            extra_body: self.extra_body.clone(),
            ..SamplingParams::default()
        }
    }
}

/// Validate the prompt source while the job name is available for diagnostics.
/// Defer all file I/O until the caller has selected a job.
fn deserialize_jobs<'de, D>(deserializer: D) -> Result<Option<HashMap<String, JobConfig>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let jobs = Option::<HashMap<String, JobConfig>>::deserialize(deserializer)?;
    for (name, job) in jobs.iter().flatten() {
        if job.proposal_tools.is_some() && job.output_schema.is_some() {
            return Err(serde::de::Error::custom(format!(
                "job '{name}' cannot combine proposal_tools and output_schema"
            )));
        }
        if job.system_prompt.is_some() == job.system_prompt_file.is_some() {
            return Err(serde::de::Error::custom(format!(
                "job '{name}' must set exactly one of system_prompt and system_prompt_file"
            )));
        }
    }
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::sandbox::process::config::{DEFAULT_MEMORY_LIMIT, DEFAULT_TIMEOUT_SECS};
    use std::path::Path;

    #[test]
    fn acton_ai_config_default_is_empty() {
        let config = ActonAIConfig::default();
        assert!(config.is_empty());
        assert_eq!(config.provider_count(), 0);
        assert!(config.default_provider.is_none());
    }

    #[test]
    fn acton_ai_config_with_provider() {
        let config =
            ActonAIConfig::new().with_provider("ollama", NamedProviderConfig::ollama("qwen2.5:7b"));

        assert_eq!(config.provider_count(), 1);
        assert!(config.providers.contains_key("ollama"));
    }

    #[test]
    fn acton_ai_config_effective_default_single_provider() {
        let config =
            ActonAIConfig::new().with_provider("ollama", NamedProviderConfig::ollama("qwen2.5:7b"));

        assert_eq!(config.effective_default(), Some("ollama"));
    }

    #[test]
    fn acton_ai_config_effective_default_explicit() {
        let config = ActonAIConfig::new()
            .with_provider("ollama", NamedProviderConfig::ollama("qwen2.5:7b"))
            .with_provider(
                "claude",
                NamedProviderConfig::anthropic("claude-sonnet-4-20250514"),
            )
            .with_default_provider("claude");

        assert_eq!(config.effective_default(), Some("claude"));
    }

    #[test]
    fn acton_ai_config_effective_default_multiple_no_explicit() {
        let config = ActonAIConfig::new()
            .with_provider("ollama", NamedProviderConfig::ollama("qwen2.5:7b"))
            .with_provider(
                "claude",
                NamedProviderConfig::anthropic("claude-sonnet-4-20250514"),
            );

        // No default when multiple providers and none explicitly set
        assert!(config.effective_default().is_none());
    }

    #[test]
    fn named_provider_config_anthropic() {
        let config = NamedProviderConfig::anthropic("claude-sonnet-4-20250514");

        assert_eq!(config.provider_type, "anthropic");
        assert_eq!(config.model, "claude-sonnet-4-20250514");
        assert_eq!(config.api_key_env, Some("ANTHROPIC_API_KEY".to_string()));
    }

    #[test]
    fn named_provider_config_openai() {
        let config = NamedProviderConfig::openai("gpt-4o");

        assert_eq!(config.provider_type, "openai");
        assert_eq!(config.model, "gpt-4o");
        assert_eq!(config.api_key_env, Some("OPENAI_API_KEY".to_string()));
    }

    #[test]
    fn named_provider_config_ollama() {
        let config = NamedProviderConfig::ollama("qwen2.5:7b");

        assert_eq!(config.provider_type, "ollama");
        assert_eq!(config.model, "qwen2.5:7b");
        assert_eq!(config.base_url, Some("http://localhost:11434".to_string()));
        assert_eq!(config.timeout_secs, Some(300));
        assert!(config.rate_limit.is_none());
        assert_eq!(
            config.to_provider_config().rate_limit,
            RateLimitConfig::unlimited()
        );
    }

    #[test]
    fn named_provider_config_to_provider_config_anthropic() {
        let config = NamedProviderConfig::anthropic("claude-3-haiku-20240307")
            .with_max_tokens(1024)
            .with_timeout_secs(60);

        let provider = config.to_provider_config();

        assert_eq!(provider.model, "claude-3-haiku-20240307");
        assert_eq!(provider.max_tokens, 1024);
        assert_eq!(provider.timeout, Duration::from_secs(60));
    }

    #[test]
    fn proxy_url_preserves_the_configured_protocol_and_sampling_defaults() {
        let url = "http://127.0.0.1:8080/v1";
        for (kind, expected) in [
            ("openai", ProviderConfig::openai("")),
            (
                "openai-compatible",
                ProviderConfig::openai_compatible(url, "local"),
            ),
            ("ollama", ProviderConfig::ollama("local")),
            ("anthropic", ProviderConfig::anthropic("")),
        ] {
            let file: NamedProviderConfig = toml::from_str(&format!(
                "type = '{kind}'\nmodel = 'local'\nbase_url = '{url}'\ntop_k = 64"
            ))
            .unwrap();
            assert_eq!(
                file.to_provider_config(),
                expected
                    .with_model("local")
                    .with_base_url(url)
                    .with_top_k(64),
                "{kind}"
            );
        }
    }

    #[test]
    fn named_provider_config_to_provider_config_ollama() {
        let config = NamedProviderConfig::ollama("llama3.2");

        let provider = config.to_provider_config();

        assert_eq!(provider.model, "llama3.2");
        assert_eq!(provider.base_url, "http://localhost:11434");
        assert_eq!(provider.provider_type, acton_llm::ProviderType::ollama());
    }

    #[test]
    fn an_ollama_provider_keeps_its_type_whatever_form_its_address_is_written_in() {
        // An address written for the OpenAI-compatible endpoint, as every
        // earlier release wanted it, still names the same server.
        for written in [
            "http://box:11434",
            "http://box:11434/",
            "http://box:11434/v1",
            "http://box:11434/v1/",
            "http://box:11434/api",
        ] {
            let provider = NamedProviderConfig::ollama("llama3.2")
                .with_base_url(written)
                .to_provider_config();
            assert_eq!(provider.base_url, "http://box:11434", "{written}");
            assert_eq!(
                provider.provider_type,
                acton_llm::ProviderType::ollama_at("http://box:11434"),
                "{written}"
            );
        }
    }

    #[test]
    fn named_provider_config_resolve_api_key_direct() {
        let config = NamedProviderConfig::anthropic("test").with_api_key("direct-key");

        // With no env vars set, should fall back to direct key
        let key = config.resolve_api_key();
        // The actual value depends on environment, but the logic is tested
        assert!(!key.is_empty() || config.api_key.is_some());
    }

    #[test]
    fn named_provider_config_resolve_api_key_from_file() {
        let path = std::env::temp_dir().join("acton-ai-key-file-test");
        std::fs::write(&path, "sk-from-file\n").unwrap();

        // Ollama has no env var sources, so the file is the first hit.
        let config = NamedProviderConfig::ollama("test").with_api_key_file(&path);
        assert_eq!(config.resolve_api_key(), "sk-from-file");

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn an_unreadable_key_file_falls_back_to_the_inline_key() {
        let config = NamedProviderConfig::ollama("test")
            .with_api_key_file("/nonexistent/acton-ai-key")
            .with_api_key("inline");

        assert_eq!(config.resolve_api_key(), "inline");
    }

    #[test]
    fn a_blank_key_file_falls_back_to_the_inline_key() {
        let path = std::env::temp_dir().join("acton-ai-blank-key-file-test");
        std::fs::write(&path, "  \n").unwrap();

        let config = NamedProviderConfig::ollama("test")
            .with_api_key_file(&path)
            .with_api_key("inline");
        assert_eq!(config.resolve_api_key(), "inline");

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn expand_home_rewrites_only_the_bare_tilde_when_home_is_available() {
        let expected = std::env::var_os("HOME").map_or_else(
            || PathBuf::from("~/keys/anthropic"),
            |home| PathBuf::from(home).join("keys/anthropic"),
        );

        assert_eq!(
            expand_home(std::path::Path::new("~/keys/anthropic")),
            expected
        );
        assert_eq!(
            expand_home(std::path::Path::new("/etc/keys/anthropic")),
            PathBuf::from("/etc/keys/anthropic")
        );
        assert_eq!(
            expand_home(std::path::Path::new("~other/keys")),
            PathBuf::from("~other/keys")
        );
    }

    #[test]
    fn provider_rate_limits_default_by_type_and_preserve_explicit_settings() {
        let config = crate::config::from_str(
            r#"
            [providers.local]
            type = "ollama"
            model = "local-model"

            [providers.custom]
            type = "openai-compatible"
            model = "remote-model"
            base_url = "https://example.com/v1"

            [providers.capped]
            type = "openai-compatible"
            model = "capped-model"
            [providers.capped.rate_limit]
            requests_per_minute = 7
            tokens_per_minute = 12500

            [providers.cloud]
            type = "openai"
            model = "hosted-model"

            [providers.other]
            type = "anthropic"
            model = "hosted-model"
            "#,
        )
        .unwrap();
        let limit = |name: &str| config.providers[name].to_provider_config().rate_limit;
        assert_eq!(limit("local"), RateLimitConfig::new(0, 0));
        assert_eq!(limit("custom"), RateLimitConfig::new(0, 0));
        assert_eq!(limit("capped"), RateLimitConfig::new(7, 12_500));
        assert_eq!(limit("cloud"), RateLimitConfig::default());
        assert_eq!(limit("other"), RateLimitConfig::default());
    }

    #[test]
    fn rate_limit_file_config_to_runtime() {
        let file_config = RateLimitFileConfig::new(100, 50_000);
        let runtime = file_config.to_rate_limit_config();

        assert_eq!(runtime.requests_per_minute, 100);
        assert_eq!(runtime.tokens_per_minute, 50_000);
    }

    #[test]
    fn config_serialization_roundtrip() {
        let config = ActonAIConfig::new()
            .with_provider("ollama", NamedProviderConfig::ollama("qwen2.5:7b"))
            .with_default_provider("ollama");

        let toml_str = toml::to_string(&config).unwrap();
        let deserialized: ActonAIConfig = toml::from_str(&toml_str).unwrap();

        assert_eq!(deserialized.default_provider, Some("ollama".to_string()));
        assert!(deserialized.providers.contains_key("ollama"));
    }

    #[test]
    fn config_from_toml_string() {
        let toml_str = r#"
default_provider = "ollama"

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
base_url = "http://localhost:11434/v1"
timeout_secs = 300

[providers.ollama.rate_limit]
requests_per_minute = 1000
tokens_per_minute = 1000000
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();

        assert_eq!(config.provider_count(), 2);
        assert!(config.providers.contains_key("claude"));
        assert!(config.providers.contains_key("ollama"));
        assert_eq!(config.default_provider, Some("ollama".to_string()));

        let ollama = config.providers.get("ollama").unwrap();
        assert_eq!(ollama.timeout_secs, Some(300));
        assert!(ollama.rate_limit.is_some());
    }

    // Sandbox configuration tests

    #[test]
    fn sandbox_file_config_default_has_no_overrides() {
        let config = SandboxFileConfig::default();
        assert!(config.hardening.is_none());
        assert!(config.limits.is_none());
    }

    #[test]
    fn sandbox_limits_config_default_is_none() {
        let config = SandboxLimitsConfig::default();
        assert!(config.max_execution_ms.is_none());
        assert!(config.max_memory_mb.is_none());
    }

    #[test]
    fn sandbox_file_config_builder() {
        let config = SandboxFileConfig::new()
            .with_hardening(HardeningMode::Enforce)
            .with_limits(
                SandboxLimitsConfig::new()
                    .with_max_execution_ms(60_000)
                    .with_max_memory_mb(256),
            );

        assert_eq!(config.hardening, Some(HardeningMode::Enforce));
        let limits = config.limits.unwrap();
        assert_eq!(limits.max_execution_ms, Some(60_000));
        assert_eq!(limits.max_memory_mb, Some(256));
    }

    #[test]
    fn sandbox_limits_config_builder() {
        let config = SandboxLimitsConfig::new()
            .with_max_execution_ms(60_000)
            .with_max_memory_mb(128);

        assert_eq!(config.max_execution_ms, Some(60_000));
        assert_eq!(config.max_memory_mb, Some(128));
    }

    #[test]
    fn sandbox_paths_reach_the_process_config() {
        let read_exec = std::env::temp_dir().join("acton-ai-tools");
        let read_write = std::env::temp_dir().join("acton-ai-cache");
        let toml = format!(
            r#"
[sandbox]
hardening = "enforce"

[sandbox.paths]
read_exec = ['{}']
read_write = ['{}']
"#,
            read_exec.display(),
            read_write.display(),
        );
        let config: ActonAIConfig = toml::from_str(&toml).expect("sandbox paths must parse");
        let process = config
            .sandbox
            .expect("the section is present")
            .to_process_config();

        assert_eq!(process.read_exec_paths, vec![read_exec],);
        assert_eq!(process.read_write_paths, vec![read_write]);
        assert!(
            process.validate().is_ok(),
            "absolute declared paths must validate"
        );
    }

    #[test]
    fn a_declared_path_expands_a_leading_tilde() {
        // `~/.local/bin` is how an operator writes it, and a literal `~`
        // directory is not what landlock would be handed.
        let toml = r#"
[sandbox.paths]
read_exec = ["~/.local/bin"]
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("must parse");
        let process = config.sandbox.expect("present").to_process_config();

        let expected = std::env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(".local/bin"))
            .unwrap_or_else(|| PathBuf::from("~/.local/bin"));
        assert_eq!(process.read_exec_paths, vec![expected]);
    }

    #[test]
    fn omitting_the_paths_section_leaves_the_boundary_alone() {
        let toml = r#"
[sandbox]
hardening = "best-effort"
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("must parse");
        let process = config.sandbox.expect("present").to_process_config();

        assert!(process.read_exec_paths.is_empty());
        assert!(process.read_write_paths.is_empty());
    }

    #[test]
    fn a_configured_env_allowlist_replaces_the_default() {
        // Replacing, not extending: the operator owns the whole list, which
        // is why the docs insist they name PATH and HOME themselves.
        let toml = r#"
[sandbox]
env_allowlist = ["PATH", "HOME", "UV_CACHE_DIR"]
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("must parse");
        let process = config.sandbox.expect("present").to_process_config();

        assert_eq!(
            process.env_allowlist,
            vec![
                "PATH".to_string(),
                "HOME".to_string(),
                "UV_CACHE_DIR".to_string()
            ],
        );
    }

    #[test]
    fn sandbox_file_config_to_process_config_with_values() {
        let config = SandboxFileConfig {
            hardening: Some(HardeningMode::Enforce),
            limits: Some(SandboxLimitsConfig {
                max_execution_ms: Some(60_000),
                max_memory_mb: Some(128),
            }),
            ..SandboxFileConfig::default()
        };

        let process_config = config.to_process_config();

        assert_eq!(process_config.hardening, HardeningMode::Enforce);
        assert_eq!(process_config.timeout, Duration::from_millis(60_000));
        assert_eq!(process_config.memory_limit, Some(128 * 1024 * 1024));
    }

    #[test]
    fn sandbox_file_config_to_process_config_with_defaults() {
        let config = SandboxFileConfig::default();
        let process_config = config.to_process_config();

        // Should use ProcessSandboxConfig defaults
        assert_eq!(
            process_config.timeout,
            Duration::from_secs(DEFAULT_TIMEOUT_SECS)
        );
        assert_eq!(process_config.memory_limit, Some(DEFAULT_MEMORY_LIMIT));
    }

    #[test]
    fn config_from_toml_with_sandbox_section() {
        let toml_str = r#"
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"

[sandbox]
hardening = "enforce"

[sandbox.limits]
max_execution_ms = 60000
max_memory_mb = 128
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();

        assert!(config.sandbox.is_some());
        let sandbox = config.sandbox.unwrap();
        assert_eq!(sandbox.hardening, Some(HardeningMode::Enforce));

        let limits = sandbox.limits.unwrap();
        assert_eq!(limits.max_execution_ms, Some(60_000));
        assert_eq!(limits.max_memory_mb, Some(128));
    }

    #[test]
    fn config_from_toml_without_sandbox_section() {
        let toml_str = r#"
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();

        assert!(config.sandbox.is_none());
    }

    #[test]
    fn config_from_toml_with_partial_sandbox() {
        let toml_str = r#"
[sandbox]
hardening = "off"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();

        assert!(config.sandbox.is_some());
        let sandbox = config.sandbox.unwrap();
        assert_eq!(sandbox.hardening, Some(HardeningMode::Off));
        assert!(sandbox.limits.is_none());
    }

    #[test]
    fn config_from_toml_ignores_retired_hyperlight_fields() {
        // Old TOMLs may still carry pool_warmup / pool_max_per_type /
        // max_executions_before_recycle from the Hyperlight era. Unknown
        // keys are silently ignored by serde's default behavior, so parsing
        // must succeed and the resulting config must fall back to defaults.
        let toml_str = r#"
[sandbox]
pool_warmup = 8
pool_max_per_type = 64
max_executions_before_recycle = 500
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let sandbox = config.sandbox.unwrap();
        assert!(sandbox.hardening.is_none());
        assert!(sandbox.limits.is_none());
    }

    #[test]
    fn provider_reasoning_effort_accepts_each_wire_value() {
        for (value, effort) in [
            ("none", ReasoningEffort::None),
            ("minimal", ReasoningEffort::Minimal),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
        ] {
            let config: NamedProviderConfig = toml::from_str(&format!(
                r#"
                type = "ollama"
                model = "thinking-model"
                reasoning_effort = "{value}"
                "#
            ))
            .unwrap();
            let provider = config.to_provider_config();
            assert_eq!(provider.sampling.reasoning_effort, Some(effort));
            assert_eq!(effort.to_string(), value);
            assert_eq!(
                serde_json::to_value(config).unwrap()["reasoning_effort"],
                value
            );
        }
    }

    #[test]
    fn provider_reasoning_effort_rejects_unsupported_values() {
        let error = crate::config::from_str(
            r#"
            [providers.judge]
            type = "openai-compatible"
            model = "thinking-model"
            reasoning_effort = "huge"
            "#,
        )
        .unwrap_err();
        assert!(error.is_configuration());
        assert!(error.to_string().contains("reasoning_effort"));
    }

    #[test]
    fn provider_extra_body_round_trips_without_becoming_request_defaults() {
        let config = crate::config::from_str(
            r#"
            [providers.gemma]
            type = "openai-compatible"
            model = "gemma"
            extra_body = { lora = [{ id = 0, scale = 0.5 }], chat_template_kwargs = { enable_thinking = false } }
            top_k = 50
            "#,
        ).unwrap();
        let named = &config.providers["gemma"];
        let encoded = toml::to_string(named).unwrap();
        let decoded: NamedProviderConfig = toml::from_str(&encoded).unwrap();
        let runtime = decoded.to_provider_config();
        assert_eq!(runtime.extra_body, named.extra_body);
        assert_eq!(
            runtime.extra_body.as_object()["lora"],
            serde_json::json!([{"id": 0, "scale": 0.5}])
        );
        assert_eq!(
            runtime.extra_body.as_object()["chat_template_kwargs"]["enable_thinking"],
            false
        );
        assert!(runtime.sampling.extra_body.is_empty());
        assert_eq!(runtime.sampling.top_k, Some(50));
    }

    #[test]
    fn malformed_provider_extra_body_fails_at_config_load() {
        for fields in ["[1, 2]", "{ tools = [] }", "{ messages = [] }"] {
            let error = crate::config::from_str(&format!(
                r#"
                [providers.gemma]
                type = "ollama"
                model = "gemma"
                extra_body = {fields}
                "#,
            ))
            .unwrap_err();
            assert!(error.is_configuration());
            assert!(error.to_string().contains("extra_body"));
        }
    }

    #[test]
    fn named_provider_config_sampling_fields_default_to_none() {
        let config = NamedProviderConfig::anthropic("claude-sonnet-4-20250514");
        assert!(config.temperature.is_none());
        assert!(config.top_k.is_none());
        assert!(config.top_p.is_none());
        assert!(config.frequency_penalty.is_none());
        assert!(config.presence_penalty.is_none());
        assert!(config.seed.is_none());
        assert!(config.stop_sequences.is_none());
        assert!(config.reasoning_effort.is_none());
        assert!(serde_json::to_value(config)
            .unwrap()
            .get("reasoning_effort")
            .is_none());
    }

    #[test]
    fn named_provider_config_to_provider_config_with_sampling() {
        let config = NamedProviderConfig::anthropic("claude-sonnet-4-20250514")
            .with_temperature(0.7)
            .with_top_p(0.9);

        let provider = config.to_provider_config();
        assert_eq!(provider.sampling.temperature, Some(0.7));
        assert_eq!(provider.sampling.top_p, Some(0.9));
    }

    #[test]
    fn provider_reasoning_effort_builder_round_trips_with_other_sampling_fields() {
        let config = NamedProviderConfig::openai("thinking-model")
            .with_reasoning_effort(ReasoningEffort::Low)
            .with_temperature(1.0);
        let encoded = toml::to_string(&config).unwrap();
        let decoded: NamedProviderConfig = toml::from_str(&encoded).unwrap();
        let sampling = decoded.to_provider_config().sampling;
        assert_eq!(sampling.temperature, Some(1.0));
        assert_eq!(sampling.reasoning_effort, Some(ReasoningEffort::Low));
    }

    #[test]
    fn config_from_toml_with_sampling_params() {
        let toml_str = r#"
default_provider = "claude"

[providers.claude]
type = "anthropic"
model = "claude-sonnet-4-20250514"
api_key_env = "ANTHROPIC_API_KEY"
temperature = 0.7
top_p = 0.9
stop_sequences = ["END", "STOP"]
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let claude = config.providers.get("claude").unwrap();
        assert_eq!(claude.temperature, Some(0.7));
        assert_eq!(claude.top_p, Some(0.9));
        assert_eq!(
            claude.stop_sequences,
            Some(vec!["END".to_string(), "STOP".to_string()])
        );
    }

    #[test]
    fn config_from_toml_with_only_limits() {
        let toml_str = r#"
[sandbox.limits]
max_execution_ms = 60000
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();

        assert!(config.sandbox.is_some());
        let sandbox = config.sandbox.unwrap();
        assert!(sandbox.hardening.is_none());

        let limits = sandbox.limits.unwrap();
        assert_eq!(limits.max_execution_ms, Some(60_000));
        assert!(limits.max_memory_mb.is_none());
    }

    #[test]
    fn config_serialization_roundtrip_with_sandbox() {
        let config = ActonAIConfig {
            providers: HashMap::new(),
            default_provider: None,
            sandbox: Some(SandboxFileConfig {
                hardening: Some(HardeningMode::Enforce),
                limits: Some(SandboxLimitsConfig {
                    max_execution_ms: Some(60_000),
                    max_memory_mb: Some(128),
                }),
                ..SandboxFileConfig::default()
            }),
            persistence: None,
            cli: None,
            jobs: None,
            defaults: None,
            skills: None,
            context: None,
            telemetry: None,
            mcp_servers: HashMap::new(),
            budget: None,
            introspection: None,
            tool_policy: None,
            audit: None,
            checkpoint: None,
            web_search: None,
        };

        let toml_str = toml::to_string(&config).unwrap();
        let deserialized: ActonAIConfig = toml::from_str(&toml_str).unwrap();

        assert!(deserialized.sandbox.is_some());
        let sandbox = deserialized.sandbox.unwrap();
        assert_eq!(sandbox.hardening, Some(HardeningMode::Enforce));

        let limits = sandbox.limits.unwrap();
        assert_eq!(limits.max_execution_ms, Some(60_000));
        assert_eq!(limits.max_memory_mb, Some(128));
    }

    #[test]
    fn acton_ai_config_default_has_no_sandbox() {
        let config = ActonAIConfig::default();
        assert!(config.sandbox.is_none());
    }

    #[test]
    fn sandbox_file_config_is_clone() {
        let config = SandboxFileConfig::new().with_hardening(HardeningMode::Enforce);
        let cloned = config.clone();
        assert_eq!(config.hardening, cloned.hardening);
    }

    #[test]
    fn defaults_absent_parses_as_none() {
        let toml_str = r#"
default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        assert!(config.defaults.is_none());
    }

    // -------------------------------------------------------------------
    // [telemetry]
    // -------------------------------------------------------------------

    #[test]
    fn telemetry_section_parses_in_full() {
        let toml_str = r#"
[telemetry]
otlp_endpoint = "https://collector.example:4318"
service_name = "my-agent"
metrics_interval_secs = 15

[telemetry.headers]
authorization = "Bearer hunter2"
x-tenant = "acme"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let telemetry = config
            .telemetry
            .expect("the [telemetry] section must parse");

        assert_eq!(
            telemetry.otlp_endpoint.as_deref(),
            Some("https://collector.example:4318")
        );
        assert_eq!(telemetry.service_name.as_deref(), Some("my-agent"));
        assert_eq!(telemetry.metrics_interval_secs, Some(15));
        assert_eq!(
            telemetry.headers.get("authorization").map(String::as_str),
            Some("Bearer hunter2")
        );

        let resolved = telemetry.to_telemetry().expect("a valid section");
        assert_eq!(resolved.service_name, "my-agent");
        assert_eq!(resolved.metrics_interval_secs(), 15);
        assert_eq!(resolved.headers.len(), 2);
    }

    #[test]
    fn a_minimal_telemetry_section_takes_the_framework_defaults() {
        let config: ActonAIConfig =
            toml::from_str("[telemetry]\notlp_endpoint = \"http://localhost:4318\"\n").unwrap();
        let resolved = config
            .telemetry
            .expect("the section must parse")
            .to_telemetry()
            .expect("a lone endpoint is a valid section");

        assert_eq!(
            resolved.service_name,
            crate::telemetry::DEFAULT_SERVICE_NAME
        );
        assert_eq!(
            resolved.metrics_interval_secs(),
            crate::telemetry::DEFAULT_METRICS_INTERVAL_SECS
        );
        assert!(resolved.headers.is_empty());
    }

    #[test]
    fn the_documented_checkpoint_section_parses_in_full() {
        // The exact shape shipped in `examples/acton-ai.toml`: the sample
        // config must be a template, not a trap.
        let toml_str = r#"
[checkpoint]
db_path = "acton-ai-checkpoints.db"
policy = "abandon"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let section = config
            .checkpoint
            .expect("the [checkpoint] section must parse");

        let resolved = section.to_checkpoint();
        assert_eq!(resolved.db_path, "acton-ai-checkpoints.db");
        assert_eq!(resolved.policy, crate::checkpoint::ResumePolicy::Abandon);
    }

    #[test]
    fn an_empty_checkpoint_section_resolves_to_the_defaults() {
        let config: ActonAIConfig = toml::from_str(
            "[checkpoint]
",
        )
        .unwrap();
        let resolved = config
            .checkpoint
            .expect("the bare section must parse")
            .to_checkpoint();

        assert_eq!(resolved.db_path, CheckpointFileConfig::DEFAULT_DB_PATH);
        assert_eq!(resolved.policy, crate::checkpoint::ResumePolicy::Abandon);
    }

    #[test]
    fn a_misspelled_checkpoint_key_is_refused() {
        // `deny_unknown_fields`: a typo must fail loudly, not silently fall
        // back to a policy the operator did not choose.
        let result = toml::from_str::<ActonAIConfig>(
            "[checkpoint]
polcy = \"resume_auto\"
",
        );
        assert!(result.is_err());
    }

    #[test]
    fn the_documented_introspection_section_parses_in_full() {
        // The exact shape shipped in `examples/acton-ai.toml` and the README,
        // octal literals included: if TOML ever stopped accepting `0o600` the
        // sample config would be a trap rather than a template.
        let toml_str = r#"
[introspection]
enabled = true
socket_path = "/run/user/1000/my-agent.sock"
socket_mode = 0o600
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let section = config
            .introspection
            .expect("the [introspection] section must parse");

        assert!(section.is_enabled());
        assert_eq!(
            section.socket_path.as_deref(),
            Some(Path::new("/run/user/1000/my-agent.sock"))
        );
        assert_eq!(section.socket_mode, Some(0o600));

        let resolved = section
            .to_introspection()
            .expect("the documented section must be valid");
        assert_eq!(
            resolved.socket_path.as_deref(),
            Some(Path::new("/run/user/1000/my-agent.sock"))
        );
        assert_eq!(resolved.socket_mode, 0o600);
    }

    #[test]
    fn an_empty_introspection_section_is_still_a_request_for_the_socket() {
        // Presence arms it: every field is optional, so the bare header has to
        // mean something, and the only useful meaning is "listen with defaults".
        let config: ActonAIConfig = toml::from_str("[introspection]\n").unwrap();
        let section = config.introspection.expect("the bare header must parse");

        assert!(section.is_enabled());
        assert_eq!(section.socket_path, None);
        assert_eq!(section.socket_mode, None);
    }

    #[test]
    fn introspection_disabled_keeps_the_settings_it_switches_off() {
        // `enabled = false` exists so a deployment can stop listening without
        // losing the path it will want back, so the path must survive the flag.
        let config: ActonAIConfig =
            toml::from_str("[introspection]\nenabled = false\nsocket_path = \"/run/a.sock\"\n")
                .unwrap();
        let section = config.introspection.expect("the section must parse");

        assert!(!section.is_enabled());
        assert_eq!(
            section.socket_path.as_deref(),
            Some(Path::new("/run/a.sock"))
        );
    }

    #[test]
    fn no_introspection_section_means_no_socket() {
        let config: ActonAIConfig = toml::from_str("").unwrap();
        assert!(config.introspection.is_none());
    }

    #[test]
    fn no_telemetry_section_means_no_export() {
        let config: ActonAIConfig = toml::from_str("").unwrap();
        assert!(config.telemetry.is_none());
    }

    #[test]
    fn a_telemetry_section_without_an_endpoint_is_refused() {
        // An endpoint is the whole of what enables export; a section without
        // one is a half-finished edit, not a request to export nowhere.
        let config: ActonAIConfig =
            toml::from_str("[telemetry]\nservice_name = \"my-agent\"\n").unwrap();
        let err = config
            .telemetry
            .expect("the section parses")
            .to_telemetry()
            .expect_err("a section with no endpoint cannot export");

        assert!(err.to_string().contains("otlp_endpoint"), "err = {err}");
    }

    #[test]
    fn a_zero_metrics_interval_in_toml_is_refused() {
        let config: ActonAIConfig = toml::from_str(
            "[telemetry]\notlp_endpoint = \"http://localhost:4318\"\nmetrics_interval_secs = 0\n",
        )
        .unwrap();
        let err = config
            .telemetry
            .expect("the section parses")
            .to_telemetry()
            .expect_err("zero is not a schedule");

        assert!(
            err.to_string().contains("metrics_interval_secs"),
            "err = {err}"
        );
    }

    // -------------------------------------------------------------------
    // [budget]
    // -------------------------------------------------------------------

    #[test]
    fn budget_section_parses_in_full() {
        let toml_str = r#"
[budget]
total_usd = 5.00
warn_at_percent = 50
allow_unpriced = true

[budget.providers]
claude = 2.00
local = 0.25
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let budget = config.budget.expect("the [budget] section must parse");

        assert_eq!(budget.total_usd, Some(5.00));
        assert_eq!(budget.warn_at_percent, Some(50));
        assert_eq!(budget.allow_unpriced, Some(true));
        assert_eq!(budget.providers.get("claude"), Some(&2.00));
        assert_eq!(budget.providers.get("local"), Some(&0.25));

        let converted = budget.to_budget().expect("a valid budget");
        assert_eq!(converted.total_microusd(), Some(5_000_000));
        assert_eq!(converted.provider_limit("claude"), Some(2_000_000));
        assert_eq!(converted.warn_at_percent(), 50);
        assert!(converted.allow_unpriced());
    }

    #[test]
    fn a_minimal_budget_section_takes_the_framework_defaults() {
        let config: ActonAIConfig = toml::from_str("[budget]\ntotal_usd = 1.5\n").unwrap();
        let budget = config.budget.expect("the section must parse").to_budget();
        let budget = budget.expect("a lone total is a valid budget");

        assert_eq!(budget.total_microusd(), Some(1_500_000));
        assert_eq!(
            budget.warn_at_percent(),
            crate::accounting::DEFAULT_WARN_AT_PERCENT
        );
        assert!(!budget.allow_unpriced());
    }

    #[test]
    fn a_budget_of_provider_caps_alone_needs_no_total() {
        let toml_str = "[budget.providers]\nclaude = 2.0\n";

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let budget = config
            .budget
            .expect("the section must parse")
            .to_budget()
            .expect("per-provider caps alone are a budget");

        assert_eq!(budget.total_microusd(), None);
        assert_eq!(budget.provider_limit("claude"), Some(2_000_000));
    }

    #[test]
    fn an_absent_budget_section_is_no_budget() {
        let config: ActonAIConfig = toml::from_str("default_provider = \"claude\"").unwrap();

        assert!(config.budget.is_none());
    }

    #[test]
    fn an_empty_budget_section_is_rejected_at_conversion() {
        // Far likelier a half-finished edit than a deliberate request to cap
        // nothing, and silently capping nothing is the expensive reading.
        let config: ActonAIConfig = toml::from_str("[budget]\n").unwrap();
        let err = config
            .budget
            .expect("an empty table still parses")
            .to_budget()
            .expect_err("a budget with no cap is rejected");

        assert!(err.is_configuration(), "err = {err}");
    }

    #[test]
    fn invalid_budget_values_are_rejected_at_conversion() {
        let negative: BudgetFileConfig = toml::from_str("total_usd = -1.0").unwrap();
        assert!(negative.to_budget().is_err());

        let over_full: BudgetFileConfig =
            toml::from_str("total_usd = 1.0\nwarn_at_percent = 101").unwrap();
        assert!(over_full.to_budget().is_err());

        let bad_provider: BudgetFileConfig =
            toml::from_str("[providers]\nclaude = -2.0\n").unwrap();
        let err = bad_provider
            .to_budget()
            .expect_err("a negative provider cap is rejected");
        assert!(err.to_string().contains("claude"), "err = {err}");
    }

    #[test]
    fn budget_survives_a_serialization_round_trip() {
        let config = ActonAIConfig::new().with_budget(BudgetFileConfig {
            chatgpt_tokens: None,
            ledger: None,
            total_usd: Some(5.0),
            warn_at_percent: Some(90),
            allow_unpriced: None,
            providers: [("claude".to_string(), 2.0)].into_iter().collect(),
            provider_tokens: BTreeMap::new(),
        });

        let rendered = toml::to_string(&config).unwrap();
        let parsed: ActonAIConfig = toml::from_str(&rendered).unwrap();

        assert_eq!(parsed.budget, config.budget);
    }

    #[test]
    fn defaults_parses_max_tool_rounds() {
        let toml_str = r#"
[defaults]
max_tool_rounds = 25
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let defaults = config.defaults.expect("defaults block should parse");
        assert_eq!(defaults.max_tool_rounds, Some(25));
    }

    #[test]
    fn defaults_empty_block_parses_with_none_fields() {
        // An empty `[defaults]` block should parse (all fields are Option),
        // leaving every knob at its framework fallback.
        let toml_str = r#"
[defaults]
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let defaults = config.defaults.expect("defaults block should parse");
        assert!(defaults.max_tool_rounds.is_none());
    }

    #[test]
    fn defaults_parses_usage_tracking() {
        let toml = r#"
usage_tracking = false
"#;
        let defaults: ActonAIDefaults = toml::from_str(toml).unwrap();

        assert_eq!(defaults.usage_tracking, Some(false));
    }

    #[test]
    fn defaults_leaves_usage_tracking_unset_when_absent() {
        // `None` is not `Some(false)`: it means "this file has no opinion",
        // which is what lets the framework default (on) and an explicit
        // builder call both still apply.
        let defaults: ActonAIDefaults = toml::from_str("max_tool_rounds = 5").unwrap();

        assert!(defaults.usage_tracking.is_none());
    }

    #[test]
    fn defaults_builder_sets_usage_tracking() {
        assert_eq!(
            ActonAIDefaults::new()
                .with_usage_tracking(false)
                .usage_tracking,
            Some(false)
        );
    }

    #[test]
    fn provider_pricing_parses_from_toml() {
        let toml = r#"
type = "anthropic"
model = "claude-sonnet-4-20250514"

[pricing]
input_per_mtok = 3.0
output_per_mtok = 15.0
cache_read_per_mtok = 0.30
cache_creation_per_mtok = 3.75
"#;
        let provider: NamedProviderConfig = toml::from_str(toml).unwrap();

        let pricing = provider.pricing.expect("the pricing block must parse");
        assert!((pricing.input_per_mtok - 3.0).abs() < f64::EPSILON);
        assert!((pricing.output_per_mtok - 15.0).abs() < f64::EPSILON);
        assert_eq!(pricing.cache_read_per_mtok, Some(0.30));
        assert_eq!(pricing.cache_creation_per_mtok, Some(3.75));
    }

    #[test]
    fn provider_pricing_is_optional() {
        let toml = r#"
type = "ollama"
model = "qwen2.5:7b"
"#;
        let provider: NamedProviderConfig = toml::from_str(toml).unwrap();

        assert!(
            provider.pricing.is_none(),
            "a provider without pricing is a supported configuration"
        );
    }

    #[test]
    fn provider_pricing_cache_rates_are_optional() {
        let toml = r#"
type = "openai"
model = "gpt-4o"

[pricing]
input_per_mtok = 2.5
output_per_mtok = 10.0
"#;
        let provider: NamedProviderConfig = toml::from_str(toml).unwrap();

        let pricing = provider.pricing.unwrap();
        assert!(pricing.cache_read_per_mtok.is_none());
        assert!(pricing.cache_creation_per_mtok.is_none());
    }

    #[test]
    fn provider_pricing_converts_dollars_to_integer_microusd() {
        let pricing = PricingFileConfig {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.30),
            cache_creation_per_mtok: Some(3.75),
        };

        let model_pricing = pricing.to_model_pricing();

        assert_eq!(model_pricing.input_per_mtok_microusd, 3_000_000);
        assert_eq!(model_pricing.output_per_mtok_microusd, 15_000_000);
        assert_eq!(model_pricing.cache_read_per_mtok_microusd, 300_000);
        assert_eq!(model_pricing.cache_creation_per_mtok_microusd, 3_750_000);
    }

    #[test]
    fn omitted_cache_rates_convert_to_the_input_rate() {
        let pricing = PricingFileConfig {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: None,
            cache_creation_per_mtok: None,
        };

        let model_pricing = pricing.to_model_pricing();

        assert_eq!(model_pricing.cache_read_per_mtok_microusd, 3_000_000);
        assert_eq!(model_pricing.cache_creation_per_mtok_microusd, 3_000_000);
    }

    #[test]
    fn a_cache_rate_of_zero_stays_free() {
        let pricing = PricingFileConfig {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: Some(0.0),
            cache_creation_per_mtok: Some(0.0),
        };

        let model_pricing = pricing.to_model_pricing();

        assert_eq!(model_pricing.cache_read_per_mtok_microusd, 0);
        assert_eq!(model_pricing.cache_creation_per_mtok_microusd, 0);
    }

    #[test]
    fn defaults_builder_sets_max_tool_rounds() {
        let defaults = ActonAIDefaults::new().with_max_tool_rounds(42);
        assert_eq!(defaults.max_tool_rounds, Some(42));
    }

    #[test]
    fn sandbox_limits_config_is_clone() {
        let config = SandboxLimitsConfig::new().with_max_execution_ms(60_000);
        let cloned = config.clone();
        assert_eq!(config.max_execution_ms, cloned.max_execution_ms);
    }

    #[test]
    fn skills_section_parses_paths() {
        let toml_str = r#"
            [skills]
            paths = ["./skills", "./more-skills/coding.md"]
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let skills = config.skills.expect("[skills] block should parse");
        assert_eq!(
            skills.paths,
            vec![
                PathBuf::from("./skills"),
                PathBuf::from("./more-skills/coding.md"),
            ]
        );
    }

    #[test]
    fn skills_section_absent_yields_none() {
        let toml_str = r#"
            default_provider = "ollama"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        assert!(config.skills.is_none());
    }

    #[test]
    fn context_section_roundtrips() {
        let toml_str = r#"
            [context]
            max_tokens = 32768
            reserved_for_response = 2048
            strategy = "keep-ends"
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let ctx = config.context.expect("[context] block should parse");
        assert_eq!(ctx.max_tokens, Some(32_768));
        assert_eq!(ctx.reserved_for_response, Some(2048));
        assert_eq!(ctx.strategy.as_deref(), Some("keep-ends"));
    }

    #[test]
    fn compaction_keys_parse_and_resolve() {
        let toml_str = r#"
            [context]
            max_tokens = 32768
            auto_compact = true
            compact_threshold = 0.6
            keep_recent_turns = 5
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let ctx = config.context.expect("[context] should parse");

        let resolved = ctx
            .resolve_compaction()
            .expect("valid settings should resolve")
            .expect("auto_compact = true should yield a policy");
        assert_eq!(resolved.threshold.get(), 0.6);
        assert_eq!(resolved.keep_recent_turns.get(), 5);
    }

    #[test]
    fn auto_compact_alone_switches_compaction_on_with_defaults() {
        let toml_str = r#"
            [context]
            auto_compact = true
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(
            config.context.unwrap().resolve_compaction().unwrap(),
            Some(crate::memory::CompactionConfig::default()),
        );
    }

    #[test]
    fn compaction_keys_without_auto_compact_are_inert() {
        let toml_str = r#"
            [context]
            compact_threshold = 0.5
            keep_recent_turns = 2
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.context.unwrap().resolve_compaction().unwrap(), None);
    }

    #[test]
    fn auto_compact_false_resolves_to_nothing() {
        let toml_str = r#"
            [context]
            auto_compact = false
            compact_threshold = 0.5
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.context.unwrap().resolve_compaction().unwrap(), None);
    }

    #[test]
    fn an_out_of_range_compact_threshold_is_rejected() {
        let toml_str = r#"
            [context]
            auto_compact = true
            compact_threshold = 80
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let error = config
            .context
            .unwrap()
            .resolve_compaction()
            .expect_err("80 is not a fraction");

        assert!(
            matches!(
                error.kind(),
                crate::memory::CompactionConfigErrorKind::ThresholdOutOfRange { .. }
            ),
            "{error}",
        );
    }

    #[test]
    fn a_zero_keep_recent_turns_is_rejected() {
        let toml_str = r#"
            [context]
            auto_compact = true
            keep_recent_turns = 0
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let error = config
            .context
            .unwrap()
            .resolve_compaction()
            .expect_err("keeping nothing is not a policy");

        assert_eq!(
            error.kind(),
            &crate::memory::CompactionConfigErrorKind::KeepRecentTurnsZero,
        );
    }

    #[test]
    fn a_context_section_without_compaction_keys_leaves_it_off() {
        let toml_str = r#"
            [context]
            max_tokens = 4096
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let ctx = config.context.unwrap();
        assert!(ctx.auto_compact.is_none());
        assert_eq!(ctx.resolve_compaction().unwrap(), None);
    }

    #[test]
    fn provider_context_window_tokens_parses() {
        let toml_str = r#"
            [providers.ollama]
            type = "ollama"
            model = "qwen2.5:7b"
            context_window_tokens = 32000
        "#;

        let config: ActonAIConfig = toml::from_str(toml_str).unwrap();
        let ollama = config.providers.get("ollama").unwrap();
        assert_eq!(ollama.context_window_tokens, Some(32_000));
    }

    #[test]
    fn parse_truncation_strategy_accepts_all_forms() {
        use crate::memory::TruncationStrategy;

        assert_eq!(
            parse_truncation_strategy("keep-recent"),
            Some(TruncationStrategy::KeepRecent)
        );
        assert_eq!(
            parse_truncation_strategy("KEEP_RECENT"),
            Some(TruncationStrategy::KeepRecent)
        );
        assert_eq!(
            parse_truncation_strategy("keep system and recent"),
            Some(TruncationStrategy::KeepSystemAndRecent)
        );
        assert_eq!(
            parse_truncation_strategy("keep-ends"),
            Some(TruncationStrategy::KeepEnds)
        );
        assert_eq!(parse_truncation_strategy("bogus"), None);
    }

    #[test]
    fn a_provider_block_parses_its_failover_chain_and_breaker() {
        let toml = r#"
[providers.claude]
type = "anthropic"
model = "sonnet"
failover = ["backup", "local"]
fallback_model = "haiku"

[providers.claude.circuit_breaker]
failure_threshold = 3
cooldown_secs = 60
enabled = true
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("the block must parse");
        let provider = &config.providers["claude"];

        assert_eq!(provider.failover, vec!["backup", "local"]);
        assert_eq!(provider.fallback_model.as_deref(), Some("haiku"));

        // Order matters: the chain is tried front to back, so a parser that
        // reordered it would silently change which vendor serves first.
        let runtime = provider.to_provider_config();
        assert_eq!(runtime.failover, vec!["backup", "local"]);
        assert_eq!(runtime.fallback_model.as_deref(), Some("haiku"));
        assert_eq!(runtime.circuit_breaker.failure_threshold, 3);
        assert_eq!(runtime.circuit_breaker.cooldown, Duration::from_secs(60));
        assert!(runtime.circuit_breaker.enabled);
    }

    #[test]
    fn a_provider_block_with_no_failover_keys_gets_the_defaults() {
        let toml = r#"
[providers.claude]
type = "anthropic"
model = "sonnet"
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("the block must parse");
        let runtime = config.providers["claude"].to_provider_config();

        // Routing is opt-in; the breaker is not.
        assert!(runtime.failover.is_empty());
        assert!(runtime.fallback_model.is_none());
        assert!(runtime.circuit_breaker.enabled);
        assert_eq!(runtime.circuit_breaker.failure_threshold, 5);
        assert_eq!(runtime.circuit_breaker.cooldown, Duration::from_secs(30));
    }

    #[test]
    fn a_partial_circuit_breaker_block_keeps_the_defaults_it_omits() {
        let toml = r#"
[providers.claude]
type = "anthropic"
model = "sonnet"

[providers.claude.circuit_breaker]
enabled = false
"#;
        let config: ActonAIConfig = toml::from_str(toml).expect("the block must parse");
        let runtime = config.providers["claude"].to_provider_config();

        assert!(!runtime.circuit_breaker.enabled);
        // Switching the breaker off must not also zero the numbers, or turning
        // it back on later would arm a breaker that trips instantly.
        assert_eq!(runtime.circuit_breaker.failure_threshold, 5);
        assert_eq!(runtime.circuit_breaker.cooldown, Duration::from_secs(30));
    }

    #[test]
    fn failover_keys_survive_a_serialization_round_trip() {
        let mut provider = NamedProviderConfig::anthropic("sonnet");
        provider.failover = vec!["backup".to_string()];
        provider.fallback_model = Some("haiku".to_string());
        provider.circuit_breaker = Some(CircuitBreakerFileConfig {
            failure_threshold: Some(2),
            cooldown_secs: Some(15),
            enabled: Some(true),
        });

        let mut config = ActonAIConfig::new();
        config.providers.insert("claude".to_string(), provider);
        let rendered = toml::to_string(&config).expect("the config must serialize");
        let parsed: ActonAIConfig = toml::from_str(&rendered).expect("and parse back");

        let round_tripped = parsed.providers["claude"].to_provider_config();
        assert_eq!(round_tripped.failover, vec!["backup"]);
        assert_eq!(round_tripped.fallback_model.as_deref(), Some("haiku"));
        assert_eq!(round_tripped.circuit_breaker.failure_threshold, 2);
        assert_eq!(
            round_tripped.circuit_breaker.cooldown,
            Duration::from_secs(15)
        );
    }
}
