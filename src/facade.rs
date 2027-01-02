//! High-level facade for ActonAI.
//!
//! This module provides a simplified API for common use cases, hiding the
//! complexity of actor setup, logging, and provider configuration.
//!
//! # Single Provider Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), ActonAIError> {
//!     let runtime = ActonAI::builder()
//!         .app_name("my-app")
//!         .ollama("qwen2.5:7b")
//!         .launch()
//!         .await?;
//!
//!     runtime
//!         .prompt("What is the capital of France?")
//!         .on_token(|t| print!("{t}"))
//!         .collect()
//!         .await?;
//!
//!     println!();
//!     Ok(())
//! }
//! ```
//!
//! # Multi-Provider Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), ActonAIError> {
//!     let runtime = ActonAI::builder()
//!         .app_name("my-app")
//!         .provider_named("claude", ProviderConfig::anthropic("sk-..."))
//!         .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
//!         .default_provider("local")
//!         .launch()
//!         .await?;
//!
//!     // Use default provider (local)
//!     runtime.prompt("Quick question").collect().await?;
//!
//!     // Use specific provider
//!     runtime.prompt("Complex reasoning").provider("claude").collect().await?;
//!
//!     Ok(())
//! }
//! ```
//!
//! # Config File Example
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), ActonAIError> {
//!     let runtime = ActonAI::builder()
//!         .app_name("my-app")
//!         .from_config()?  // Load providers from config file
//!         .with_builtins()
//!         .launch()
//!         .await?;
//!
//!     runtime.prompt("Hello").collect().await?;
//!     Ok(())
//! }
//! ```

use crate::accounting::{
    Books, Budget, BudgetConfig, BudgetEvent, GetUsage, PricingTable, UsageSnapshot, WithoutPrice,
    CHATGPT_SIGN_IN,
};
use crate::actor_host::ActorHost;
use crate::config::{self, ActonAIConfig, SandboxFileConfig};
use crate::conversation::ConversationBuilder;
use crate::error::{ActonAIError, ActonAIErrorKind, Advice};
use crate::launch::Announcer;
use crate::llm::outages::{Outages, ShareOutages};
use crate::llm::RequestPacer;
use crate::llm::{
    DescribeModel, FailoverEvent, HoldWindow, LLMClient, LLMProvider, ModelDescription,
    ModelLimits, ProviderConfig,
};
use crate::logging::{init_and_store_logging, LoggingConfig};
use crate::memory::{ContextWindow, ContextWindowSource};
use crate::messages::{Content, Message, ToolDefinition};
use crate::prompt::PromptBuilder;
use crate::tools::builtins::BuiltinTools;
use crate::tools::sandbox::{ProcessSandboxConfig, ProcessSandboxFactory, SandboxFactory};
use crate::types::AllowanceId;
use acton_reactive::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

mod beside;
mod limits;
pub(crate) mod listing;
mod registry;
pub(crate) mod roster;
pub(crate) use limits::Limits;
pub use limits::{LimitsChanged, WindowKept};
pub use listing::{ListProviderModels, ModelList, NotListed, ProviderModels};
pub use registry::{AddModel, ModelAdded, ProvidersChanged};

/// The default provider name used when registering single providers.
pub const DEFAULT_PROVIDER_NAME: &str = "default";

/// High-level facade for interacting with ActonAI.
///
/// `ActonAI` encapsulates the runtime and LLM providers, providing
/// a simplified API for common operations. It handles all the actor setup
/// and subscription management automatically.
///
/// # Single Provider Example
///
/// ```rust,ignore
/// let runtime = ActonAI::builder()
///     .app_name("my-app")
///     .ollama("llama3.2")
///     .launch()
///     .await?;
///
/// runtime
///     .prompt("Hello!")
///     .on_token(|t| print!("{t}"))
///     .collect()
///     .await?;
/// ```
///
/// # Multi-Provider Example
///
/// ```rust,ignore
/// let runtime = ActonAI::builder()
///     .app_name("my-app")
///     .provider_named("claude", ProviderConfig::anthropic("sk-..."))
///     .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
///     .default_provider("local")
///     .launch()
///     .await?;
///
/// // Use specific provider
/// runtime.prompt("Complex task").provider("claude").collect().await?;
/// ```
/// Internal state shared via `Arc`.
pub(crate) struct ActonAIInner {
    /// The threads the actors run on, for as long as this runtime lives.
    _host: Option<ActorHost>,
    /// The ChatGPT sign-in, when a provider uses one.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    pub(crate) chatgpt: Option<crate::chatgpt::ChatGpt>,
    /// The underlying actor runtime
    pub(crate) runtime: ActorRuntime,
    /// Routes each stream to its waiting prompt by correlation ID.
    pub(crate) stream_collector: ActorHandle,
    /// Supervises the running turns.
    pub(crate) turns: ActorHandle,
    /// Knows when that supervisor, and so every turn, has stopped.
    pub(crate) turns_stopped: crate::prompt::Stopped,
    /// The providers there are, as the registry last published them.
    pub(crate) roster: roster::RosterView,
    /// The actor that owns which providers there are.
    pub(crate) registry: ActorHandle,
    /// How long the registry may take to add a model.
    model_wait: Duration,
    /// The name of the default provider
    pub(crate) default_provider: String,
    /// Built-in tools (if enabled)
    pub(crate) builtins: Option<BuiltinTools>,
    /// Whether to automatically enable builtins on each prompt
    pub(crate) auto_builtins: bool,
    /// Loaded skill registry shared across every prompt (if configured).
    ///
    /// When present, [`ActonAI::prompt`] and [`ActonAI::continue_with`]
    /// auto-register `list_skills` and `activate_skill` tools backed by this
    /// registry so skills are available without per-call wiring.
    pub(crate) skills: Option<crate::skills::Skills>,
    /// Whether the application was given skill paths. The model is then
    /// offered the skill tools whatever was in them.
    pub(crate) skill_paths_given: bool,
    /// Shared sandbox factory used to wrap sandboxed builtin tool calls.
    ///
    /// `None` when no sandbox is configured; in that case sandboxed tools
    /// still execute in-process (matching pre-ProcessSandbox behavior) but
    /// with no OS-level isolation.
    pub(crate) sandbox_factory: Option<Arc<dyn SandboxFactory>>,
    /// The configuration behind [`ActonAIInner::sandbox_factory`].
    ///
    /// Kept beside the factory so a running system can *say* what isolation
    /// it is enforcing. An operator who cannot tell whether hardening is on
    /// has to take it on faith, and a sandbox taken on faith is not a
    /// control.
    pub(crate) sandbox_config: Option<ProcessSandboxConfig>,
    /// The one directory this runtime's filesystem built-ins may touch.
    ///
    /// `None` leaves them with the process-wide defaults. Resolved to an
    /// absolute, symlink-free path at launch, so the boundary cannot move
    /// when the process changes directory.
    pub(crate) workspace: Option<PathBuf>,
    /// The environment variables that hold this runtime's provider API
    /// keys. Shell commands the model writes do not inherit them.
    pub(crate) withheld_env: Vec<String>,
    /// Folders no builtin may read or change, wherever they lie: where a
    /// sign-in is kept.
    pub(crate) kept_out: Vec<PathBuf>,
    /// Folders the file tools refuse and a shell command can reach.
    pub(crate) shielded: Vec<PathBuf>,
    /// Files and folders the file tools may read and not change.
    pub(crate) unwritable: Vec<PathBuf>,
    /// Folders the file tools read beside the workspace.
    pub(crate) also_read: Vec<PathBuf>,
    /// The application's own folders that hold the workspace, and so could
    /// not be shielded.
    pub(crate) left_open: Vec<PathBuf>,
    /// What keeps a sandboxed command in on this system.
    pub(crate) confinement: crate::safe_defaults::Confinement,
    /// What the launch said about all of this.
    pub(crate) safeguard_notices: Vec<String>,
    /// Whether nothing but a person keeps a shell command out of the
    /// sign-in, so that each one must be asked about.
    pub(crate) shell_needs_asking: bool,
    /// Whether a prompt's system message ends with today's date, seeded
    /// into every new `PromptBuilder`.
    pub(crate) default_date_in_prompt: bool,
    /// How long one tool call may run, seeded into every new `PromptBuilder`.
    pub(crate) default_tool_timeout: Option<Duration>,
    /// What bounds a turn: each provider's context window, the summaries
    /// policy and the round limits, as the limits keeper last published
    /// them.
    pub(crate) limits: tokio::sync::watch::Receiver<Arc<limits::Limits>>,
    /// Which of the limits follow the configuration while the runtime
    /// runs.
    pub(crate) limits_follow: limits::Follows,
    /// What the launch announced about each provider's window.
    launch_notices: HashMap<String, Vec<String>>,
    /// What the launch announced about how each MCP server is started.
    mcp_launch_notices: HashMap<String, Vec<String>>,
    /// What the launch announced about the budget.
    budget_launch_notices: Vec<String>,
    /// Whether a conversation keeps its turns' tool work, unless it says.
    keep_tool_rounds: bool,
    /// The cap on kept tool results that was set, if one was.
    tool_history_tokens: Option<usize>,
    /// Handle to the cost accountant, when usage tracking is enabled.
    ///
    /// `None` means tracking was switched off, which
    /// [`ActonAI::usage`] reports as a configuration error rather than as an
    /// empty snapshot — zeros would read as "spent nothing".
    pub(crate) accountant: Option<ActorHandle>,
    /// What passes this runtime's spend on, when the accountant is another
    /// runtime's.
    spend_relay: Option<ActorHandle>,
    /// The actor that writes the budget's ledger file, when there is one.
    ///
    /// Kept so that shutdown can stop it after the accountant, whose last
    /// writes it has to take.
    pub(crate) spend_journal: Option<ActorHandle>,
    /// The caps in force, when a budget was configured.
    ///
    /// Kept beside the accountant handle so the prompt loop can skip the
    /// pre-flight ask entirely — not merely ignore its answer — when nothing
    /// is capped and nothing can be. See `asks_before_requests`.
    pub(crate) budget: Option<BudgetConfig>,
    /// Whether the accountant is asked before every request: there is a
    /// cap, or the configuration can be given one while the runtime runs.
    pub(crate) asks_before_requests: bool,
    /// What this runtime works for, which its requests count under too.
    allowances: Arc<[AllowanceId]>,
    /// Whether the caps came from the configuration and so follow it
    /// while the runtime runs.
    pub(crate) caps_follow_config: bool,
    /// The prices that were set in code, when the others follow the
    /// configuration.
    pub(crate) own_prices: Option<PricingTable>,
    /// Whether the settings are kept by the runtime this one works beside.
    pub(crate) settings_are_shared: bool,
    /// Tools contributed by configured MCP servers, and the supervised actors
    /// owning their connections.
    ///
    /// `None` when no `[mcp_servers.*]` entry and no
    /// [`with_mcp_server`](ActonAIBuilder::with_mcp_server) call was made.
    /// When present, these tools are injected into every prompt: configuring
    /// a server *is* the request to use it, so there is no separate opt-in.
    pub(crate) mcp: Option<crate::mcp::McpTools>,
    /// Custom tools registered once on the builder and injected into every
    /// prompt and conversation turn.
    ///
    /// Staged with [`ActonAIBuilder::with_tool`],
    /// [`with_tool_executor`](ActonAIBuilder::with_tool_executor), or
    /// [`add_tool`](ActonAIBuilder::add_tool); empty when none were. Names
    /// were checked against the built-ins, skill tools, MCP tools, and each
    /// other at launch, so injection can never silently shadow anything.
    pub(crate) custom_tools: Vec<crate::prompt::SharedToolSpec>,
    /// Installed telemetry, when it was configured.
    ///
    /// `None` means no `[telemetry]` section and no builder call, which is
    /// the state in which nothing here costs anything.
    pub(crate) telemetry: Option<TelemetryRuntime>,
    /// Whether new turns are admitted.
    ///
    /// Always present, and always `Running` at launch. Unlike the surfaces
    /// that drive it, admission itself costs nothing when unused: the prompt
    /// loop reads one relaxed atomic per turn.
    pub(crate) admission: crate::introspection::AdmissionGate,
    /// Where the runtime reads the current time.
    ///
    /// The wall clock unless the builder installed a driven one. Every
    /// calendar timestamp the runtime writes — audit records, stored rows,
    /// heartbeat reports — comes from here.
    pub(crate) time: crate::clock::TimeSource,
    /// What the runtime's actors measure their waits by.
    pub(crate) wait_clock: crate::clock::WaitClock,
    /// What it knows of outages together with other runtimes, if it does.
    pub(crate) outages: Option<Outages>,
    /// The clock actor: the one entry point for ticks.
    pub(crate) clock: ActorHandle,
    /// The configuration keeper: what the configuration said and the file
    /// it came from.
    pub(crate) config_keeper: ActorHandle,
    /// The keys this runtime calls its services with. They are kept here to
    /// be taken out of whatever is written down, and never sent anywhere.
    /// See [`ActonAI::secrets`].
    pub(crate) keys: crate::secrets::Secrets,
    /// The control socket, when introspection was configured.
    ///
    /// `None` means nothing is listening, which is the default. Compiling the
    /// `ipc` feature in does not create a socket; only `[introspection]` or
    /// [`ActonAIBuilder::introspection`] does.
    pub(crate) introspection: Option<IntrospectionRuntime>,
    /// The rules applied to every tool call, when a policy was configured.
    ///
    /// `None` is what lets the prompt loop skip the gate entirely rather than
    /// consult an empty policy on every call — the same shape `budget` uses.
    pub(crate) tool_policy: Option<crate::policy::ToolPolicy>,
    /// What the application's system prompt says of tools.
    pub(crate) tool_prompt: Option<crate::conversation::ToolPrompt>,
    /// Who rules on a tool call, as launch resolved it.
    pub(crate) approval_in_force: crate::safe_defaults::ApprovalInForce,
    /// The approval desk, when calls go through one.
    pub(crate) approvals: Option<crate::approval::desk::Approvals>,
    /// Handle to the audit log, when a trail was configured.
    pub(crate) audit: Option<ActorHandle>,
    /// The checkpoint store and resume policy, when checkpointing was
    /// configured. `None` means no store is open, no prompt writes anything,
    /// and launch inspected nothing — the pre-feature behavior exactly.
    pub(crate) checkpoint: Option<CheckpointRuntime>,
    /// Redaction and path settings for the trail, kept beside the handle so
    /// the loop can redact without asking the actor anything.
    pub(crate) audit_config: Option<crate::audit::AuditConfig>,
    /// Whether the runtime has been shut down
    pub(crate) is_shutdown: AtomicBool,
}

impl ActonAIInner {
    /// What the file tools may touch beside the folder they work in.
    fn reach(&self) -> crate::tools::builtins::Reach<'_> {
        crate::tools::builtins::Reach {
            kept_out: &self.kept_out,
            shielded: &self.shielded,
            unwritable: &self.unwritable,
            also_read: &self.also_read,
        }
    }
}

/// The checkpoint store a launched runtime owns, or shares with the one it
/// works beside, and the policy it was started with.
#[derive(Clone)]
pub(crate) struct CheckpointRuntime {
    /// The `MemoryStore` actor holding the checkpoint database.
    pub(crate) store: ActorHandle,
    /// What launch did — and [`ActonAI::resume_interrupted`] does — about
    /// interrupted turns.
    pub(crate) policy: crate::checkpoint::ResumePolicy,
    /// Failed attempts an unattended sweep grants a turn before abandoning
    /// it instead of resuming it again.
    pub(crate) max_resume_attempts: u32,
}

/// The introspection socket a launched runtime owns.
///
/// Holding one means a listener is accepting connections, so the socket file
/// exists and must be taken down before the runtime is.
pub(crate) struct IntrospectionRuntime {
    /// Where the socket is bound. Kept so [`ActonAI::introspection_socket`]
    /// can tell a caller the address the process actually resolved, which is
    /// otherwise unknowable when the default PID-suffixed scheme was used.
    pub(crate) socket_path: std::path::PathBuf,
    /// Behind a `Mutex` because shutdown runs through a shared `Arc`, and
    /// stopping the listener needs ownership of the handle.
    #[cfg(all(feature = "ipc", unix))]
    listener: std::sync::Mutex<Option<acton_reactive::ipc::IpcListenerHandle>>,
}

impl IntrospectionRuntime {
    /// Stops accepting connections and removes the socket file.
    ///
    /// Idempotent. Called first in [`ActonAI::shutdown`], before the actors:
    /// a listener still accepting after the actor behind it has stopped would
    /// answer `acton-ai status` with a connection that hangs or a routing
    /// error, which is a worse answer than a closed socket.
    pub(crate) fn shutdown(&self) {
        #[cfg(all(feature = "ipc", unix))]
        {
            let taken = self.listener.lock().ok().and_then(|mut slot| slot.take());
            if let Some(listener) = taken {
                listener.stop();
            }
            // acton-reactive's accept loop unlinks the socket too, but only
            // after it notices the cancellation, from a spawned task — so
            // "has the file gone?" immediately after `shutdown()` would be a
            // race. Doing it here makes the answer deterministic. The two are
            // not redundant: `stop()` ends the accept loop, this ends the
            // filesystem entry, and each on its own leaves half a listener
            // behind.
            if let Err(error) = std::fs::remove_file(&self.socket_path) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    tracing::debug!(
                        path = %self.socket_path.display(),
                        %error,
                        "introspection socket file could not be removed"
                    );
                }
            }
        }
    }
}

/// The telemetry a launched runtime owns.
///
/// Holding one means telemetry is on and the [`TelemetryActor`] was spawned.
/// The guard inside is `None` when the providers belong to the surrounding
/// application ([`ActonAIBuilder::telemetry_from_globals`]) — this crate must
/// then never shut them down, because it does not own them and other parts of
/// the application are still using them.
///
/// [`TelemetryActor`]: crate::telemetry::TelemetryActor
pub(crate) struct TelemetryRuntime {
    /// Behind a `Mutex` because shutdown runs through a shared `Arc`, and
    /// shutting the providers down needs ownership.
    #[cfg(feature = "otel")]
    guard: std::sync::Mutex<Option<crate::telemetry::TelemetryGuard>>,
}

impl TelemetryRuntime {
    /// Flushes and shuts down the providers this runtime installed.
    ///
    /// Idempotent, and a no-op when the providers came from the application.
    pub(crate) fn shutdown(&self) {
        #[cfg(feature = "otel")]
        {
            let taken = self.guard.lock().ok().and_then(|mut slot| slot.take());
            if let Some(mut guard) = taken {
                guard.shutdown();
            }
        }
    }
}

/// How long a program waits for a service's list of models: longer than any
/// client lets its service take.
const LIST_WAIT: Duration = Duration::from_secs(30);

pub struct ActonAI {
    pub(crate) inner: Arc<ActonAIInner>,
}

impl Clone for ActonAI {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl std::fmt::Debug for ActonAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActonAI")
            .field(
                "is_shutdown",
                &self.inner.is_shutdown.load(Ordering::SeqCst),
            )
            .field("has_builtins", &self.inner.builtins.is_some())
            .field("auto_builtins", &self.inner.auto_builtins)
            .field("provider_count", &self.provider_count())
            .field("default_provider", &self.inner.default_provider)
            .field(
                "default_max_tool_rounds",
                &self.inner.limits.borrow().max_tool_rounds,
            )
            .field("usage_tracking", &self.inner.accountant.is_some())
            .field("telemetry", &self.inner.telemetry.is_some())
            .finish_non_exhaustive()
    }
}

impl ActonAI {
    /// Creates a new builder for configuring ActonAI.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("llama3.2")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn builder() -> ActonAIBuilder {
        ActonAIBuilder::default()
    }

    /// Creates a prompt builder for sending a message to the LLM.
    ///
    /// If built-in tools were configured with [`with_builtins`](ActonAIBuilder::with_builtins)
    /// or [`with_builtin_tools`](ActonAIBuilder::with_builtin_tools), they are automatically
    /// enabled on the prompt. Use [`manual_builtins`](ActonAIBuilder::manual_builtins) during
    /// builder configuration to disable auto-enabling.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// runtime
    ///     .prompt("What is 2 + 2?")
    ///     .system("Be concise.")
    ///     .on_token(|t| print!("{t}"))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn prompt(&self, content: impl Into<Content>) -> PromptBuilder {
        let mut builder = PromptBuilder::new(self.clone(), content.into());
        if self.inner.auto_builtins && self.inner.builtins.is_some() {
            builder = builder.use_builtins();
        }
        builder = self.inject_skill_tools(builder);
        builder = self.inject_mcp_tools(builder);
        // A configured `[checkpoint]` section is the request to checkpoint
        // every turn, so each prompt records under a fresh ID without any
        // per-call wiring. An explicit `.checkpoint(store, id)` on the
        // builder afterwards replaces this sink, which is what lets a caller
        // pin an ID they intend to resume by name.
        if let Some(ref checkpoint) = self.inner.checkpoint {
            builder =
                builder.checkpoint(checkpoint.store.clone(), crate::types::CheckpointId::new());
        }
        builder = self.inject_custom_tools(builder);
        builder
    }

    /// The keys and tokens this runtime knows now: those of its providers
    /// and its search service, and of a saved ChatGPT sign-in. Take them
    /// out of a conversation before you save it.
    ///
    /// Sign-in tokens are replaced as they are renewed, so ask each time.
    /// They are read from the disk.
    ///
    /// A key that is only a word somebody made up for a server on this
    /// machine is not among them, and neither is a well-known placeholder
    /// such as `lm-studio` for a server on a private network.
    #[must_use = "the secrets are taken out of nothing by themselves"]
    pub async fn secrets(&self) -> crate::secrets::Secrets {
        self.secret_source().now().await
    }

    /// Where to ask for the [`secrets`](Self::secrets), for an actor that
    /// writes for as long as this runtime runs, such as a
    /// [`FactStore`](crate::memory::FactStore).
    #[must_use]
    pub fn secret_source(&self) -> crate::secrets::SecretSource {
        crate::secrets::SecretSource::new(
            self.inner.keys.clone(),
            crate::record::writer::LiveSecrets::of(self),
        )
    }

    /// The ChatGPT sign-in, when a provider is configured to use a
    /// person's ChatGPT plan: who is signed in, and how to sign in and out.
    ///
    /// `None` when no provider uses one.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    #[must_use]
    pub fn chatgpt(&self) -> Option<&crate::chatgpt::ChatGpt> {
        self.inner.chatgpt.as_ref()
    }

    /// Returns a reference to the underlying actor runtime.
    ///
    /// This provides an escape hatch for advanced use cases that need
    /// direct access to the actor system.
    #[must_use]
    pub fn runtime(&self) -> &ActorRuntime {
        &self.inner.runtime
    }

    /// Returns a mutable reference to the underlying actor runtime.
    ///
    /// This provides an escape hatch for advanced use cases that need
    /// direct access to the actor system.
    ///
    /// # Panics
    ///
    /// Panics if there are other clones of this `ActonAI` handle. This
    /// matches the previous `&mut self` semantics — you can only call it
    /// if you have exclusive access.
    pub fn runtime_mut(&mut self) -> &mut ActorRuntime {
        &mut Arc::get_mut(&mut self.inner)
            .expect("cannot get mutable runtime: ActonAI is shared")
            .runtime
    }

    /// Returns a clone of the default LLM provider handle.
    ///
    /// This can be used to send requests directly to the provider
    /// for advanced use cases.
    #[must_use]
    pub fn provider_handle(&self) -> ActorHandle {
        self.provider_handle_named(&self.inner.default_provider)
            .expect("default provider must exist")
    }

    /// Returns a clone of a named LLM provider handle.
    ///
    /// Returns `None` if no provider with the given name exists.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// if let Some(handle) = runtime.provider_handle_named("claude") {
    ///     // Send requests directly to the claude provider
    /// }
    /// ```
    #[must_use]
    pub fn provider_handle_named(&self, name: &str) -> Option<ActorHandle> {
        Some(self.inner.roster.get(name)?.handle.clone())
    }

    /// Returns the name of the default provider.
    #[must_use]
    pub fn default_provider_name(&self) -> &str {
        &self.inner.default_provider
    }

    /// The model a configured provider serves, if that provider exists.
    ///
    /// Used to label telemetry with the model actually dispatched to, rather
    /// than leaving it to be inferred from the provider name.
    #[must_use]
    pub fn provider_model(&self, name: &str) -> Option<String> {
        Some(self.inner.roster.get(name)?.model.clone())
    }

    /// What this runtime's configuration said, and the file it was read
    /// from.
    ///
    /// Asked of the runtime's configuration keeper, so it describes the
    /// configuration in use and not a file that happens to be nearby. Every
    /// credential is listed as `[redacted]`. See
    /// [`config::Settings`]. What
    /// [`list_settings`](Self::list_settings) says of the approval mode goes
    /// for this one too.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn settings(&self) -> Result<crate::config::Settings, ActonAIError> {
        self.inner
            .config_keeper
            .ask(crate::config::ReadSettings)
            .await
            .map_err(|error| {
                ActonAIError::configuration(
                    "settings",
                    format!("the configuration keeper did not answer: {error}"),
                )
            })
    }

    /// The settings that have a control, as a settings screen lists
    /// them: each with its name, the value in force and where it came
    /// from, the values it takes, when a change counts, and what the next
    /// start will have when that differs. No credential is in it.
    ///
    /// A value in the list is what
    /// [`SettingChange::set`](crate::config::SettingChange::set) takes.
    /// A key the file sets that has no entry here is in
    /// [`settings`](Self::settings): the two together are the whole
    /// configuration.
    ///
    /// For runtimes launched [`beside`](ActonAIBuilder::beside) each other it
    /// is one list. It cannot tell the approval mode of each: the one in it is
    /// the one they share, and a runtime may rule by another that it was
    /// launched with. Show the one of
    /// [`Approvals::mode`](crate::approval::desk::Approvals::mode) where it
    /// matters which.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn list_settings(&self) -> Result<crate::config::SettingsList, ActonAIError> {
        self.inner
            .config_keeper
            .ask(crate::config::ListSettings)
            .await
            .map_err(|error| {
                ActonAIError::configuration(
                    "settings",
                    format!("the configuration keeper did not answer: {error}"),
                )
            })
    }

    /// The keys the configuration file now sets to something other than
    /// what is in force, for a front end that wants to say the file was
    /// changed from outside. The file is read when this is called;
    /// nothing watches it.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn settings_file_differences(
        &self,
    ) -> Result<crate::config::FileDifferences, ActonAIError> {
        self.inner
            .config_keeper
            .ask(crate::config::CompareWithFile)
            .await
            .map_err(|error| {
                ActonAIError::configuration(
                    "settings",
                    format!("the configuration keeper did not answer: {error}"),
                )
            })
    }

    /// Asks the runtime's configuration keeper to change settings.
    ///
    /// The change is checked, written to the configuration file when it
    /// is to be saved, applied, and announced to the runtime as
    /// [`ConfigChanged`](crate::config::ConfigChanged). The answer comes
    /// once the runtime uses the new value, so the next question goes by
    /// it. Only a context window that a provider's server has to be asked
    /// about is known later: see [`LimitsChanged`]. A refusal is an
    /// `Ok` answer that says why, and leaves everything as it was. See
    /// [`ChangeSettings`](crate::config::ChangeSettings) for who may
    /// change what.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn change_settings(
        &self,
        change: crate::config::ChangeSettings,
    ) -> Result<crate::config::SettingsOutcome, ActonAIError> {
        self.inner.config_keeper.ask(change).await.map_err(|error| {
            ActonAIError::configuration(
                "settings",
                format!("the configuration keeper did not answer: {error}"),
            )
        })
    }

    /// Ends what was changed about the setting `key` for this run, so that
    /// it is again what it was before.
    ///
    /// `key` is a setting's as the list of settings gives it. See
    /// [`EndForThisRun`](crate::config::EndForThisRun) for what a setting
    /// goes back to, and for when this needs a person's word.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn end_for_this_run<K: Into<String>>(
        &self,
        key: impl IntoIterator<Item = K>,
        by: crate::config::Caller,
    ) -> Result<crate::config::SettingsOutcome, ActonAIError> {
        let end = crate::config::EndForThisRun::new(key, by);
        self.inner.config_keeper.ask(end).await.map_err(|error| {
            ActonAIError::configuration(
                "settings",
                format!("the configuration keeper did not answer: {error}"),
            )
        })
    }

    /// Sends the word a person typed for a change the configuration
    /// keeper is holding: the one
    /// [`SettingsOutcome::Held`](crate::config::SettingsOutcome::Held)
    /// named. The change is made when the word is right and what it was
    /// judged against has not changed; otherwise the answer says why not,
    /// or holds it again under a new ticket.
    ///
    /// The word must be one a person typed. Never pass one that a model,
    /// a tool or a file supplied.
    ///
    /// # Errors
    ///
    /// When the keeper does not answer, which means the runtime is shutting
    /// down.
    pub async fn confirm_change(
        &self,
        ticket: crate::types::SettingsTicket,
        word: impl Into<String>,
    ) -> Result<crate::config::SettingsOutcome, ActonAIError> {
        let confirm = crate::config::ConfirmChange {
            ticket,
            word: word.into(),
        };
        self.inner
            .config_keeper
            .ask(confirm)
            .await
            .map_err(|error| {
                ActonAIError::configuration(
                    "settings",
                    format!("the configuration keeper did not answer: {error}"),
                )
            })
    }

    /// Drops a change the configuration keeper is holding for a person's
    /// word. A ticket that is not waiting is ignored.
    pub async fn withdraw_change(&self, ticket: crate::types::SettingsTicket) {
        self.inner
            .config_keeper
            .send(crate::config::WithdrawChange { ticket })
            .await;
    }

    /// The runtime's configuration keeper, for an actor that sends it
    /// [`ReadSettings`](crate::config::ReadSettings) and handles the
    /// [`Settings`](crate::config::Settings) it answers with as a message.
    #[must_use]
    pub fn config_keeper(&self) -> &ActorHandle {
        &self.inner.config_keeper
    }

    /// Every configured provider, as someone choosing between them sees it:
    /// the default first, then the others by name.
    ///
    /// This is what a model picker lists. Each entry has the provider's
    /// name and model, whether a conversation sent to it leaves this
    /// machine or network, the size of its context window, and the
    /// reasoning efforts a request to it can carry. No key or address is in
    /// it.
    #[must_use]
    pub fn providers(&self) -> Vec<crate::providers::ProviderInfo> {
        let roster = self.inner.roster.now();
        let mut providers: Vec<_> = roster
            .iter()
            .map(|(name, one)| self.info_of(name, one))
            .collect();
        crate::providers::sort_for_a_picker(&mut providers);
        providers
    }

    /// Adds a further model of a provider while the runtime runs, for a
    /// person or the program, and returns it as [`providers`](Self::providers)
    /// lists it from then on.
    ///
    /// The model is reached at the provider's address with the provider's
    /// key or sign-in, and is called `PROVIDER/MODEL`. What it uses counts
    /// under the caps on the provider from its first request. It is not
    /// saved: to have it at the next start as well, set its table,
    /// `providers.PROVIDER.models.MODEL`, through
    /// [`change_settings`](Self::change_settings).
    ///
    /// Its server is asked what it takes, where the runtime does that at a
    /// launch, so this can wait for a local server to load the model. A
    /// front end that is an actor sends an [`AddModel`] to
    /// [`provider_registry`](Self::provider_registry) and goes on. Every
    /// model that is added is announced with a [`ProvidersChanged`].
    ///
    /// ```rust,ignore
    /// let added = ai.add_model("claude", "claude-opus-5-6").await?;
    /// conversation.set_provider(&added.name).await?;
    /// ```
    ///
    /// # Errors
    ///
    /// When the model was refused, with the reason to show: there is no such
    /// provider, the application supplied its client, or there is a cap in
    /// dollars and no price for the model. Nothing changed then.
    pub async fn add_model(
        &self,
        provider: &str,
        model: &str,
    ) -> Result<crate::providers::ProviderInfo, ActonAIError> {
        let refused = |why: String| ActonAIError::configuration("providers", why);
        // Longer than its server is given to answer.
        let wait = self.inner.model_wait + Duration::from_secs(10);
        let answer = self
            .inner
            .registry
            .ask_with_timeout(
                AddModel::new(provider, model, crate::config::Caller::Person),
                wait,
            )
            .await
            .map_err(|error| refused(format!("the model was not added in time: {error}")))?;
        match answer {
            ModelAdded::Added { name, .. } => self
                .provider_info(&name)
                .ok_or_else(|| refused(format!("'{name}' is gone again"))),
            ModelAdded::Refused { why } => Err(refused(why)),
        }
    }

    /// Asks a provider's service which models it has, for a person to pick
    /// from. One that is not in the runtime yet joins with
    /// [`add_model`](Self::add_model).
    ///
    /// The answer has a [`ModelList`] with the time it was made, or says why
    /// there is none and what the last one was. The service is asked each
    /// time, so call this when a person opens the list.
    ///
    /// # Errors
    ///
    /// When there is no such provider, or the runtime has stopped. A service
    /// that does not answer is not an error here: the answer says so.
    pub async fn list_models(&self, provider: &str) -> Result<ProviderModels, ActonAIError> {
        if !self.has_provider(provider) {
            return Err(ActonAIError::configuration(
                "providers",
                format!("there is no provider '{provider}'"),
            ));
        }
        self.inner
            .registry
            .ask_with_timeout(ListProviderModels::new(provider), LIST_WAIT)
            .await
            .map_err(|_| ActonAIError::runtime_shutdown())
    }

    /// The actor that owns which providers this runtime has. Send it an
    /// [`AddModel`] or a [`ListProviderModels`].
    #[must_use]
    pub fn provider_registry(&self) -> &ActorHandle {
        &self.inner.registry
    }

    /// One configured provider as [`providers`](Self::providers) lists it,
    /// or `None` for a name that is not a configured provider.
    #[must_use]
    pub fn provider_info(&self, name: &str) -> Option<crate::providers::ProviderInfo> {
        Some(self.info_of(name, &*self.inner.roster.get(name)?))
    }

    fn info_of(&self, name: &str, running: &roster::Running) -> crate::providers::ProviderInfo {
        let facts = &running.facts;
        crate::providers::ProviderInfo {
            name: name.to_string(),
            model: running.model.clone(),
            service: running.service.clone(),
            is_default: name == self.default_provider_name(),
            location: facts.location.clone(),
            context_window: self
                .limits()
                .windows
                .get(name)
                .map(|(window, source)| (window.config().max_tokens, *source)),
            reasoning_efforts: facts.reasoning_efforts.clone(),
            thinking: facts.thinking.clone(),
            uses_chatgpt_plan: facts.chatgpt_plan,
        }
    }

    /// Whether the provider `name` is a person's ChatGPT plan. `false` for
    /// a name this runtime does not have.
    #[must_use]
    pub fn uses_chatgpt_plan(&self, name: &str) -> bool {
        self.inner
            .roster
            .get(name)
            .is_some_and(|one| one.facts.chatgpt_plan)
    }

    /// Why no request can be made on the ChatGPT plan right now. `None`
    /// when one can, when the runtime has no sign-in, and when that does not
    /// say.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    pub(crate) async fn plan_unavailable(&self) -> Option<crate::chatgpt::PlanUnavailable> {
        self.chatgpt()?.status().await.ok()?.plan_unavailable()
    }

    /// The sampling settings a request to `name` is sent with.
    ///
    /// The provider's configured defaults with `request` laid over them, which
    /// is the merge the provider actor performs when it dispatches. `None`
    /// when neither side sets anything.
    #[must_use]
    pub(crate) fn sampling_sent(
        &self,
        name: &str,
        request: Option<&crate::llm::SamplingParams>,
    ) -> Option<crate::llm::SamplingParams> {
        let mut base = self.inner.limits.borrow().sampling.get(name).cloned();
        let one = self.inner.roster.get(name);
        if let (Some(base), true) = (&mut base, one.is_some_and(|of| of.facts.leaves_effort_out)) {
            base.reasoning_effort = None;
        }
        match (base, request) {
            (Some(base), Some(request)) => Some(base.merge_with(request)),
            (base, None) => base.filter(|base| !base.is_empty()),
            (None, request) => request.cloned(),
        }
    }

    /// Checks that `provider`, and every provider that may take over from
    /// it, has a place for the sampling settings a request would bring.
    ///
    /// A setting an API has no field for is refused and never dropped, and
    /// without this that happens when the first request is sent. Call it
    /// before work that a refusal would waste, such as an evaluation of many
    /// cases. The providers' own settings are checked when the runtime
    /// launches.
    ///
    /// # Errors
    ///
    /// An error that names the setting, the provider, and what to do.
    pub fn check_sampling(
        &self,
        provider: &str,
        sampling: &crate::llm::SamplingParams,
    ) -> Result<(), ActonAIError> {
        let others = self.provider_failover(provider).unwrap_or_default();
        for name in std::iter::once(provider).chain(others.iter().map(String::as_str)) {
            let Some(one) = self.inner.roster.get(name) else {
                continue;
            };
            one.facts.rules.check(sampling).map_err(|error| {
                let (field, reason) = setting_refused(error);
                ActonAIError::configuration(field, format!("provider '{name}': {reason}"))
            })?;
        }
        Ok(())
    }

    /// The failover chain configured for a provider, if it has one.
    ///
    /// The returned list is that of the *fallbacks*, in order; the provider
    /// itself is not in it. `None` means no chain was configured, which is
    /// the state in which the prompt loop asks nothing extra per round.
    #[must_use]
    pub fn provider_failover(&self, name: &str) -> Option<Vec<String>> {
        let one = self.inner.roster.get(name)?;
        (!one.failover.is_empty()).then(|| one.failover.clone())
    }

    /// Returns the default `max_tool_rounds` seeded into every new prompt.
    ///
    /// Resolved at launch from the cascade
    /// [`DEFAULT_MAX_TOOL_ROUNDS`](crate::prompt::DEFAULT_MAX_TOOL_ROUNDS)
    /// → `[defaults]` TOML → [`ActonAIBuilder::max_tool_rounds`]. Per-prompt
    /// [`PromptBuilder::max_tool_rounds`](crate::prompt::PromptBuilder::max_tool_rounds)
    /// calls still override this value.
    #[must_use]
    pub fn default_max_tool_rounds(&self) -> usize {
        self.inner.limits.borrow().max_tool_rounds
    }

    /// Returns how many rounds in a row a turn may repeat itself before it
    /// is stopped, unless its prompt says otherwise. Zero means the check
    /// is off.
    ///
    /// Resolved at launch from the cascade
    /// [`DEFAULT_MAX_REPEATED_ROUNDS`](crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS)
    /// → `[defaults]` TOML → [`ActonAIBuilder::max_repeated_rounds`]. See
    /// [`PromptBuilder::max_repeated_rounds`](crate::prompt::PromptBuilder::max_repeated_rounds)
    /// for what counts as a repeat.
    #[must_use]
    pub fn default_max_repeated_rounds(&self) -> usize {
        self.inner.limits.borrow().max_repeated_rounds
    }

    /// What bounds a turn that starts now. A turn takes this once and
    /// keeps it until it ends.
    pub(crate) fn limits(&self) -> Arc<limits::Limits> {
        self.inner.limits.borrow().clone()
    }

    /// Which of the limits follow the configuration while this runtime
    /// runs.
    pub(crate) fn limits_live(&self) -> limits::Follows {
        self.inner.limits_follow
    }

    /// Whether the context windows follow the configuration while this
    /// runtime runs.
    ///
    /// When they do, a changed `context_window_tokens` on a provider or a
    /// changed `[context]` section sizes the windows again, and
    /// [`LimitsChanged`] is broadcast. A turn in flight keeps the window it
    /// started with. They do not follow when the application handed the
    /// builder a window, or launched without windows: what code fixed, a
    /// setting does not move.
    #[must_use]
    pub fn windows_follow_configuration(&self) -> bool {
        self.inner.limits_follow.windows
    }

    /// Whether the summaries policy follows the `[context]` section while
    /// this runtime runs. It does unless the builder was given a policy
    /// or told to go without one.
    #[must_use]
    pub fn summaries_follow_configuration(&self) -> bool {
        self.inner.limits_follow.summaries
    }

    /// Whether each provider's reasoning effort and temperature follow the
    /// configuration while this runtime runs. A changed one counts from the
    /// provider's next request that names none of its own, and
    /// [`LimitsChanged`] names the provider. They follow in every runtime a
    /// program launches; the `acton-ai` command's own chat keeps them itself.
    #[must_use]
    pub fn sampling_follows_configuration(&self) -> bool {
        self.inner.limits_follow.sampling
    }

    /// Whether the round limits follow `[defaults]` while this runtime
    /// runs: `max_tool_rounds` first, `max_repeated_rounds` second. A limit
    /// set on the builder does not.
    #[must_use]
    pub fn round_limits_follow_configuration(&self) -> (bool, bool) {
        (
            self.inner.limits_follow.tool_rounds,
            self.inner.limits_follow.repeated_rounds,
        )
    }

    /// Returns whether a prompt's system message ends with today's date
    /// unless the prompt says otherwise.
    #[must_use]
    pub fn default_date_in_prompt(&self) -> bool {
        self.inner.default_date_in_prompt
    }

    /// Returns how long one tool call may run unless its prompt says
    /// otherwise. `None` means there is no limit.
    #[must_use]
    pub fn default_tool_timeout(&self) -> Option<Duration> {
        self.inner.default_tool_timeout
    }

    /// Returns an iterator over the names of all registered providers, as
    /// there are now, in alphabetical order.
    pub fn provider_names(&self) -> impl Iterator<Item = String> {
        let names: Vec<String> = self.inner.roster.now().names().cloned().collect();
        names.into_iter()
    }

    /// Returns the number of registered providers.
    #[must_use]
    pub fn provider_count(&self) -> usize {
        self.inner.roster.now().len()
    }

    /// Returns true if a provider with the given name exists.
    #[must_use]
    pub fn has_provider(&self, name: &str) -> bool {
        self.inner.roster.get(name).is_some()
    }

    /// Returns whether the runtime has been shut down.
    #[must_use]
    pub fn is_shutdown(&self) -> bool {
        self.inner.is_shutdown.load(Ordering::SeqCst)
    }

    /// Returns whether usage tracking is enabled for this runtime.
    #[must_use]
    pub fn is_usage_tracking(&self) -> bool {
        self.inner.accountant.is_some()
    }

    /// Returns whether the runtime was started with a spending cap.
    ///
    /// When true, every provider dispatch is preceded by a budget check and
    /// can fail with
    /// [`crate::error::ActonAIErrorKind::BudgetExceeded`]. So can one after
    /// a first cap was set while the runtime runs, which
    /// [`caps_follow_configuration`](Self::caps_follow_configuration) says
    /// is possible. The `budget` of [`usage`](Self::usage) holds the caps in
    /// force now.
    #[must_use]
    pub fn is_budget_enforced(&self) -> bool {
        self.inner.budget.is_some()
    }

    /// Whether a change to a cap in the configuration counts while this
    /// runtime runs.
    ///
    /// The cost accountant replaces its caps whenever
    /// [`change_settings`](Self::change_settings) changes the `[budget]`
    /// section, also in a runtime that started without one. Everything
    /// spent since the runtime started is counted, whenever the cap was
    /// set, so a cap below it refuses the next request. False for caps set
    /// on the builder with [`budget`](ActonAIBuilder::budget), for a count
    /// shared with [`spend_on`](ActonAIBuilder::spend_on), and with usage
    /// tracking off. A runtime launched
    /// [`beside`](ActonAIBuilder::beside) another says what that one says,
    /// where it uses its books.
    ///
    /// The prices in the configuration follow it in the same runtimes. A
    /// new price counts for everything used since the start.
    #[must_use]
    pub fn caps_follow_configuration(&self) -> bool {
        self.inner.caps_follow_config
    }

    /// What each provider's tokens cost, as configured.
    ///
    /// The prices in force now. A price from the configuration follows it
    /// while the runtime runs, wherever the caps do (see
    /// [`caps_follow_configuration`](Self::caps_follow_configuration)), and
    /// [`LimitsChanged::prices`] names the provider. One set on the builder
    /// with [`pricing`](ActonAIBuilder::pricing) stays. A provider with no
    /// entry has no price: its usage is counted in tokens, and no cost can
    /// be shown for it.
    #[must_use]
    pub fn pricing(&self) -> PricingTable {
        self.limits().pricing.clone()
    }

    /// Whether the provider `name` has a price, so that what it costs can
    /// be shown and counted against a cap.
    #[must_use]
    pub fn is_priced(&self, name: &str) -> bool {
        self.limits().pricing.get(name).is_some()
    }

    /// The actor that counts what this runtime uses. `None` when it was
    /// built without usage tracking.
    pub(crate) fn accountant(&self) -> Option<&ActorHandle> {
        self.inner.accountant.as_ref()
    }

    /// The books to pre-flight against, or `None` when nothing is
    /// capped and no cap can be set while the runtime runs.
    ///
    /// Returning `None` is what lets the prompt loop skip the ask round-trip
    /// altogether rather than paying for it and discarding the answer.
    pub(crate) fn books(&self) -> Option<Books> {
        let accountant =
            (self.inner.accountant.clone()).filter(|_| self.inner.asks_before_requests)?;
        Some(Books {
            accountant,
            relay: self.inner.spend_relay.clone(),
            allowances: Arc::clone(&self.inner.allowances),
            roster: self.inner.roster.clone(),
        })
    }

    /// The tool-approval policy in force, or `None` when none was configured.
    ///
    /// `None` is what keeps an unconfigured runtime's tool path exactly as it
    /// was: the loop never builds an invocation, never awaits a hook, and
    /// never allocates.
    pub(crate) fn tool_policy(&self) -> Option<&crate::policy::ToolPolicy> {
        self.inner.tool_policy.as_ref()
    }

    /// The application's own words on its tools, which a request is fitted by.
    pub(crate) fn tool_prompt(&self) -> Option<&crate::conversation::ToolPrompt> {
        self.inner.tool_prompt.as_ref()
    }

    /// The audit log and its settings, or `None` when no trail is configured.
    pub(crate) fn audit(&self) -> Option<(&ActorHandle, &crate::audit::AuditConfig)> {
        self.inner
            .audit
            .as_ref()
            .zip(self.inner.audit_config.as_ref())
    }

    /// Whether tool invocations are being recorded.
    #[must_use]
    pub fn is_audited(&self) -> bool {
        self.inner.audit.is_some()
    }

    /// The audit settings in force, or `None` when no trail is configured.
    ///
    /// What an embedder reads to find the trail on disk — its path, and the
    /// identity sidecar beside it via
    /// [`AuditConfig::trail_id_path`](crate::audit::AuditConfig::trail_id_path)
    /// — without re-reading the TOML the runtime already resolved.
    #[must_use]
    pub fn audit_config(&self) -> Option<&crate::audit::AuditConfig> {
        self.inner.audit_config.as_ref()
    }

    /// Stops the turn `turn_id`, wherever it runs in this runtime.
    ///
    /// This only broadcasts [`CancelTurn`](crate::messages::CancelTurn), so
    /// an actor may broadcast that itself instead. It returns once the
    /// request is on its way, not once the turn has stopped: the turn's
    /// caller hears of that as an error whose
    /// [`is_turn_cancelled`](ActonAIError::is_turn_cancelled) is true, in a
    /// [`TurnEnded`](crate::conversation::TurnEnded) when the turn reports
    /// to an actor.
    ///
    /// A turn that has already ended is left as it ended.
    pub async fn cancel_turn(&self, turn_id: &crate::types::TurnId) {
        self.inner
            .runtime
            .broker()
            .broadcast(crate::messages::CancelTurn::new(turn_id.clone()))
            .await;
    }

    /// Where the audit trail's hash chain currently ends.
    ///
    /// Doubles as a barrier: mailboxes are FIFO, so a reply proves every
    /// invocation recorded before this call has already been written. That is
    /// how an audited flow is awaited without sleeping.
    ///
    /// The head also carries the trail's identity
    /// ([`ChainHead::trail_id`](crate::audit::ChainHead::trail_id)), settled
    /// at launch and sealed into every entry.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when no audit trail is configured — an
    /// empty chain would read as "nothing happened" rather than "nothing was
    /// being recorded" — or a provider error if the audit actor cannot be
    /// reached.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let head = ai.audit_head().await?;
    /// println!("{} entries, head {}", head.entries, head.hash);
    /// ```
    pub async fn audit_head(&self) -> Result<crate::audit::ChainHead, ActonAIError> {
        let Some(audit) = self.inner.audit.as_ref() else {
            return Err(ActonAIError::configuration_with(
                "audit",
                "no audit trail is configured, so nothing was recorded",
                Advice {
                    in_file: Some("Add an `[audit]` section to the configuration file".to_string()),
                    in_code: Some("Turn it on with ActonAIBuilder::audit(..)".to_string()),
                },
            ));
        };

        audit.ask(crate::audit::GetChainHead).await.map_err(|e| {
            ActonAIError::provider_error(format!("could not reach the audit log: {e}"))
        })
    }

    /// How the audit writer is doing.
    ///
    /// Unlike [`audit_head`](Self::audit_head), an unconfigured trail is an
    /// answer rather than an error — [`AuditHealth::disabled`] — because a
    /// status surface needs to render "not recording" alongside "healthy"
    /// and "degraded" from one call, and the three must never read alike.
    ///
    /// A barrier like `audit_head`, and a stronger one: the reply reflects
    /// the outcome of every invocation recorded before this call, not just
    /// its sealing. The actor learns an append's outcome from a note it sends
    /// itself once the write finishes, so a plain health ask queued behind a
    /// best-effort record could be served before that note; this asks for the
    /// head first — which cannot answer until the write has finished and the
    /// note is queued — and only then for the health.
    ///
    /// # Errors
    ///
    /// Returns a provider error if the audit actor cannot be reached.
    ///
    /// [`AuditHealth::disabled`]: crate::audit::AuditHealth::disabled
    pub async fn audit_health(&self) -> Result<crate::audit::AuditHealth, ActonAIError> {
        let Some(audit) = self.inner.audit.as_ref() else {
            return Ok(crate::audit::AuditHealth::disabled());
        };

        let unreachable =
            |e| ActonAIError::provider_error(format!("could not reach the audit log: {e}"));

        audit
            .ask(crate::audit::GetChainHead)
            .await
            .map_err(unreachable)?;
        audit
            .ask(crate::audit::GetAuditHealth)
            .await
            .map_err(unreachable)
    }

    /// What an audit append promises, or `None` when no trail is configured.
    #[must_use]
    pub fn audit_durability(&self) -> Option<crate::audit::AuditDurability> {
        self.inner
            .audit_config
            .as_ref()
            .map(crate::audit::AuditConfig::durability)
    }

    /// Records a turn that the host refused before entering the prompt loop.
    ///
    /// This is the public single-writer path for admission decisions owned by
    /// an embedder, such as entitlement, control-plane, or audit-backlog
    /// checks. Prompt content is not recorded, only its byte count.
    ///
    /// The returned receipt arrives after the append has met the configured
    /// [`AuditDurability`](crate::audit::AuditDurability).
    ///
    /// # Errors
    ///
    /// Returns a configuration error if auditing is disabled, or a provider
    /// error if the audit actor cannot be reached.
    pub async fn record_refused_turn(
        &self,
        turn: crate::types::TurnId,
        conversation: Option<crate::types::ConversationId>,
        decision: &str,
        reason: &str,
        prompt_size_bytes: u64,
    ) -> Result<crate::audit::AppendReceipt, ActonAIError> {
        let Some((audit, config)) = self.audit() else {
            return Err(ActonAIError::configuration(
                "audit",
                "cannot record a refused turn because no audit trail is configured",
            ));
        };
        let provider = self.default_provider_name().to_string();
        let record = crate::audit::TurnRecord {
            timestamp: self.now().to_rfc3339(),
            correlation_id: crate::types::CorrelationId::new(),
            conversation_id: conversation,
            user: config.user().map(str::to_string),
            turn_id: turn,
            outcome: crate::audit::TurnAuditOutcome::Refused {
                decision: decision.to_string(),
                reason: reason.to_string(),
            },
            prompt_size_bytes,
            response_size_bytes: 0,
            provider: provider.clone(),
            model: self.provider_model(&provider).unwrap_or_default(),
            usage: crate::messages::Usage::default(),
            context_sources: Vec::new(),
            agent: None,
            delegated_by: None,
        };

        audit
            .ask(crate::audit::RecordTurnDurably::new(record))
            .await
            .map_err(|error| {
                ActonAIError::provider_error(format!(
                    "could not reach the audit log to record the refused turn: {error}"
                ))
            })
    }

    /// Whether this runtime checkpoints its turns.
    #[must_use]
    pub fn is_checkpointing(&self) -> bool {
        self.inner.checkpoint.is_some()
    }

    /// The `MemoryStore` actor holding the checkpoint database, when
    /// checkpointing is configured.
    ///
    /// Exposed for callers who pin their own checkpoint IDs with
    /// [`PromptBuilder::checkpoint`](crate::prompt::PromptBuilder::checkpoint)
    /// or inspect records with the low-level store messages.
    #[must_use]
    pub fn checkpoint_store(&self) -> Option<ActorHandle> {
        self.inner
            .checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.store.clone())
    }

    /// The [`ResumePolicy`](crate::checkpoint::ResumePolicy) this runtime
    /// applied to interrupted turns at launch, when checkpointing is
    /// configured.
    ///
    /// Exists so an embedder can refuse a policy it cannot honour. One that
    /// executes tools only under a connected client's approval, say, must
    /// not run under
    /// [`ResumeAuto`](crate::checkpoint::ResumePolicy::ResumeAuto): the
    /// background resume would settle pending tool calls with nobody to ask.
    /// `None` when the runtime does not checkpoint at all.
    #[must_use]
    pub fn checkpoint_policy(&self) -> Option<crate::checkpoint::ResumePolicy> {
        self.inner
            .checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.policy)
    }

    /// Lists the turns a previous process left unfinished.
    ///
    /// In-progress and failed records, newest first. Abandoned and completed
    /// turns are not here: neither has work left to do. Neither are turns
    /// running in **this** process right now — a record whose ID a live
    /// prompt loop has claimed is in progress, not interrupted, and resuming
    /// it would give one checkpoint two concurrent owners.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when checkpointing is not configured,
    /// and a checkpoint error when the store cannot be read.
    pub async fn interrupted_turns(
        &self,
    ) -> Result<Vec<crate::checkpoint::CheckpointRecord>, ActonAIError> {
        let checkpoint = self.checkpoint_runtime()?;
        let mut records = list_checkpoints_with_status(
            &checkpoint.store,
            crate::checkpoint::CheckpointStatus::InProgress,
        )
        .await?;
        records.extend(
            list_checkpoints_with_status(
                &checkpoint.store,
                crate::checkpoint::CheckpointStatus::Failed,
            )
            .await?,
        );

        // Turns live in this process are filtered out, not offered up for a
        // second owner. The claim registry is the same actor the listing just
        // came from, and even a listing that races a claim is safe: the
        // resumed builder claims before it plans, so the loser of the race is
        // refused rather than double-executed.
        let claims: crate::memory::CheckpointClaims = checkpoint
            .store
            .ask(crate::memory::ListCheckpointClaims)
            .await
            .map_err(|e| {
                ActonAIError::checkpoint_without_id(format!(
                    "the store did not answer the claim listing: {e}"
                ))
            })?;
        let claimed: std::collections::HashSet<_> = claims.ids.into_iter().collect();
        records.retain(|record| !claimed.contains(&record.id));
        Ok(records)
    }

    /// Picks an interrupted turn back up where its record says it stopped.
    ///
    /// The returned builder is driven like any other prompt — call
    /// `.collect().await` on it. The loop settles whatever the interrupted
    /// round left behind first: finished tool calls keep their recorded
    /// results, unstarted ones execute, and a started call whose tool is not
    /// idempotent is NOT re-run — the model is told its outcome is uncertain
    /// instead. Progress keeps being written under the record's own ID, and
    /// every tool call the resumed turn makes is marked `resumed` in the
    /// audit trail.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when checkpointing is not configured.
    /// The record itself is validated when the builder runs, not here.
    pub fn resume_turn(
        &self,
        record: crate::checkpoint::CheckpointRecord,
    ) -> Result<PromptBuilder, ActonAIError> {
        let checkpoint = self.checkpoint_runtime()?;
        let store = checkpoint.store.clone();
        // Through `prompt()` deliberately, so a resumed turn holds the same
        // builtins, skills, and MCP tools a fresh one would — the tool set
        // the interrupted turn was already working with.
        Ok(self.prompt(String::new()).resume_from(store, record))
    }

    /// Resumes every interrupted turn, one at a time, and returns the IDs of
    /// the ones that finished.
    ///
    /// This is what [`ResumePolicy::ResumeAuto`](crate::checkpoint::ResumePolicy::ResumeAuto)
    /// runs in the background after launch; under
    /// [`ResumeOnRequest`](crate::checkpoint::ResumePolicy::ResumeOnRequest)
    /// the operator calls it — or [`ActonAI::resume_turn`] per turn — when ready.
    /// A turn that fails to resume is logged and marked failed rather than
    /// aborting the rest.
    ///
    /// The sweep is bounded: a `Failed` record whose counted attempts have
    /// reached [`CheckpointConfig::max_resume_attempts`](crate::checkpoint::CheckpointConfig::max_resume_attempts)
    /// is marked `Abandoned` instead of resumed, so a turn that fails the
    /// same way on every process start is not re-dispatched — and re-paid
    /// for — on every restart forever. A deliberate per-turn
    /// [`resume_turn`](ActonAI::resume_turn) is never subject to the ceiling.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when checkpointing is not configured,
    /// and a checkpoint error when the store cannot be listed.
    pub async fn resume_interrupted(
        &self,
    ) -> Result<Vec<crate::types::CheckpointId>, ActonAIError> {
        let max_attempts = self.checkpoint_runtime()?.max_resume_attempts;
        let mut resumed = Vec::new();
        for record in self.interrupted_turns().await? {
            let id = record.id.clone();
            if record.status == crate::checkpoint::CheckpointStatus::Failed
                && record.resume_attempts >= max_attempts
            {
                // Out of attempts: the sweep closes the record rather than
                // paying for the same failure again. The outcome is recorded,
                // so an operator can still list what was given up on.
                self.abandon_checkpoint(record).await?;
                tracing::warn!(
                    checkpoint = %id,
                    attempts = max_attempts,
                    "abandoned a turn that failed on every granted attempt"
                );
                continue;
            }
            match self.resume_turn(record)?.collect().await {
                Ok(_) => resumed.push(id),
                Err(error) => {
                    // The loop already marked the record failed on its way
                    // out, so the turn stays visible for another attempt.
                    tracing::warn!(checkpoint = %id, %error, "an interrupted turn did not resume");
                }
            }
        }
        Ok(resumed)
    }

    /// Writes a record back as abandoned, closing it to further resumes.
    async fn abandon_checkpoint(
        &self,
        record: crate::checkpoint::CheckpointRecord,
    ) -> Result<(), ActonAIError> {
        let store = &self.checkpoint_runtime()?.store;
        let id = record.id.clone();
        let saved: crate::memory::CheckpointSaved = store
            .ask(crate::memory::SaveCheckpoint {
                record: crate::checkpoint::abandon(record),
            })
            .await
            .map_err(|e| {
                ActonAIError::checkpoint(
                    id.clone(),
                    format!("the store did not answer the abandon write: {e}"),
                )
            })?;
        saved.result.map_err(|e| {
            ActonAIError::checkpoint(id, format!("could not record the abandoned outcome: {e}"))
        })
    }

    /// The checkpoint runtime, or the error telling the caller how to get one.
    fn checkpoint_runtime(&self) -> Result<&CheckpointRuntime, ActonAIError> {
        self.inner.checkpoint.as_ref().ok_or_else(|| {
            ActonAIError::configuration_with(
                "checkpoint",
                "checkpointing is not configured",
                Advice {
                    in_file: Some(
                        "Add a `[checkpoint]` section to the configuration file".to_string(),
                    ),
                    in_code: Some("Turn it on with ActonAIBuilder::checkpoint(..)".to_string()),
                },
            )
        })
    }

    /// Returns a snapshot of the tokens — and, where pricing is configured,
    /// the cost — every provider in this runtime has accumulated.
    ///
    /// Taking a snapshot neither resets the totals nor pauses tallying.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when usage tracking was switched off
    /// with [`ActonAIBuilder::usage_tracking`] or `usage_tracking = false`.
    /// It is deliberately not an empty snapshot: a wall of zeros would be
    /// indistinguishable from a runtime that genuinely spent nothing.
    ///
    /// Returns a provider error if the accountant cannot be reached, which
    /// in practice means the runtime is shutting down.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let usage = ai.usage().await?;
    /// // Spent so far, and the cap it counts against when there is one.
    /// if let Some(spend) = usage.spend() {
    ///     println!("${:.2} of {:?}", spend.spent_usd(), spend.cap_usd());
    /// }
    /// println!("{} requests, {} tokens", usage.requests, usage.totals.total_tokens());
    /// if let Some(usd) = usage.total_usd() {
    ///     println!("about ${usd:.4}");
    /// }
    /// ```
    pub async fn usage(&self) -> Result<UsageSnapshot, ActonAIError> {
        let Some(accountant) = self.inner.accountant.as_ref() else {
            return Err(ActonAIError::configuration_with(
                "usage_tracking",
                "usage tracking is disabled, so no usage was recorded",
                Advice {
                    in_file: Some(
                        "Set `usage_tracking = true` under [defaults] in the configuration file"
                            .to_string(),
                    ),
                    in_code: Some(
                        "Turn it on with ActonAIBuilder::usage_tracking(true)".to_string(),
                    ),
                },
            ));
        };

        accountant.ask(GetUsage).await.map_err(|e| {
            ActonAIError::provider_error(format!("could not reach the cost accountant: {e}"))
        })
    }

    /// Returns a reference to the built-in tools, if enabled.
    ///
    /// Returns `None` if built-in tools were not configured with
    /// [`with_builtins`](ActonAIBuilder::with_builtins) or
    /// [`with_builtin_tools`](ActonAIBuilder::with_builtin_tools).
    #[must_use]
    pub fn builtins(&self) -> Option<&BuiltinTools> {
        self.inner.builtins.as_ref()
    }

    /// Returns the loaded skills as they are now, if any are configured.
    ///
    /// Populated when the builder was given
    /// [`with_skill_paths`](ActonAIBuilder::with_skill_paths) (or picked up
    /// `[skills] paths = [...]` from a TOML config), or
    /// [`skill_folders`](ActonAIBuilder::skill_folders). Returns `None`
    /// otherwise.
    #[must_use]
    pub fn skills(&self) -> Option<Arc<crate::skills::SkillRegistry>> {
        self.inner.skills.as_ref().map(crate::skills::Skills::now)
    }

    /// The skills as they are now and as they change, with the person's
    /// answers about those of a project. `None` as for
    /// [`skills`](Self::skills).
    #[must_use]
    pub fn watch_skills(
        &self,
    ) -> Option<tokio::sync::watch::Receiver<Arc<crate::skills::SkillRegistry>>> {
        self.inner.skills.as_ref().map(crate::skills::Skills::watch)
    }

    /// The skills, when they are read from folders and so may change.
    pub(crate) fn skills_from_folders(&self) -> Option<crate::skills::Skills> {
        let skills = self.inner.skills.as_ref();
        skills.filter(|skills| skills.may_change()).cloned()
    }

    /// Looks at the [folders](ActonAIBuilder::skill_folders) that skills are
    /// read from, and returns the skills as they are then. `None` as for
    /// [`skills`](Self::skills).
    ///
    /// Ask before you show the person which skills there are. Nobody looks
    /// by themselves. A file is read again only when it is not the one that
    /// was read before. When something is different, a
    /// [`SkillsChanged`](crate::skills::SkillsChanged) is broadcast too. The
    /// skills of [`with_skill_paths`](ActonAIBuilder::with_skill_paths)
    /// stay as they were at the start.
    ///
    /// The next turn has the skills that were found. When the first skill
    /// of a runtime appears, the model gets its two tools for them, and the
    /// provider reads the history once without its cache.
    ///
    /// # Errors
    ///
    /// Returns [`SkillsError`](crate::skills::SkillsError) when the look
    /// took too long. The skills are as they were.
    pub async fn look_at_skills(
        &self,
    ) -> Result<Option<Arc<crate::skills::SkillRegistry>>, crate::skills::SkillsError> {
        match &self.inner.skills {
            Some(skills) => skills.look().await.map(Some),
            None => Ok(None),
        }
    }

    /// Passes on what the person said about a skill of the project, which
    /// they were shown with its text. The answer is kept, and holds until
    /// the skill's file changes. The model is offered the skill from the
    /// next turn on, or no longer.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError`](crate::instructions::AnswerError) when no
    /// skill of the project is what was shown, or when the answer could not
    /// be written down. Nothing changes then.
    pub async fn answer_about_skill(
        &self,
        shown: crate::agreements::FileShown,
        answer: crate::agreements::Answer,
    ) -> Result<(), crate::instructions::AnswerError> {
        match &self.inner.skills {
            Some(skills) => skills.answer(shown, answer).await,
            None => Err(crate::instructions::AnswerError::NotAsShown),
        }
    }

    /// Returns the default context window applied to every
    /// [`Conversation`](crate::conversation::Conversation) built from this
    /// runtime. `None` indicates the runtime was launched with
    /// [`without_context_window`](ActonAIBuilder::without_context_window).
    #[must_use]
    pub fn context_window(&self) -> Option<crate::memory::ContextWindow> {
        self.context_window_for(self.default_provider_name())
    }

    /// Returns the context window that bounds requests to `provider`.
    ///
    /// Each provider has its own, sized for the model it serves. `None` for
    /// a name that is not a configured provider, and for every provider of a
    /// runtime launched with
    /// [`without_context_window`](ActonAIBuilder::without_context_window).
    #[must_use]
    pub fn context_window_for(&self, provider: &str) -> Option<crate::memory::ContextWindow> {
        self.inner.limits.borrow().window_for(provider)
    }

    /// Returns where the size of `provider`'s context window came from: a
    /// setting, the built-in table, the provider's server, or the default
    /// for a model nothing is known about.
    #[must_use]
    pub fn context_window_source(
        &self,
        provider: &str,
    ) -> Option<crate::memory::ContextWindowSource> {
        self.inner
            .limits
            .borrow()
            .windows
            .get(provider)
            .map(|(_, source)| *source)
    }

    /// Returns what the launch announced about the named provider, in the
    /// order it was announced: that its reasoning effort is not sent as it
    /// is configured, that a smaller context window was loaded than the
    /// runtime would have liked, that the server did not settle one in
    /// time, or that the window is small to work in.
    ///
    /// These are the texts of the launch's
    /// [`LaunchEvent::Notice`](crate::launch::LaunchEvent::Notice)s, kept
    /// for an application that wants to show them again later. Empty for a
    /// provider with nothing to say and for a name that is not configured.
    #[must_use]
    pub fn launch_notices(&self, provider: &str) -> Vec<String> {
        self.inner
            .launch_notices
            .get(provider)
            .cloned()
            .unwrap_or_default()
    }

    /// Returns what the launch had to say about how the MCP server `server`
    /// is started: that it is started without an environment variable that
    /// holds a key of this runtime, and the `inherit_env` line that gives
    /// it back.
    ///
    /// These are the texts of the launch's
    /// [`LaunchEvent::McpNotice`](crate::launch::LaunchEvent::McpNotice)s.
    /// Empty for a server that is started with everything and for a name
    /// that is not configured.
    #[must_use]
    pub fn mcp_launch_notices(&self, server: &str) -> Vec<String> {
        self.inner
            .mcp_launch_notices
            .get(server)
            .cloned()
            .unwrap_or_default()
    }

    /// Returns what the launch had to say about the budget: that its cap on
    /// the ChatGPT sign-in has nothing to count, because no provider uses
    /// the sign-in.
    ///
    /// These are the texts of the launch's
    /// [`LaunchEvent::BudgetNotice`](crate::launch::LaunchEvent::BudgetNotice)s.
    #[must_use]
    pub fn budget_launch_notices(&self) -> Vec<String> {
        self.inner.budget_launch_notices.clone()
    }

    /// Returns what to tell the person running `provider`'s model when its
    /// context window is too small to work in comfortably, and `None` when
    /// it is not.
    ///
    /// The runtime logs the same text as a warning when it starts. An
    /// application that keeps its log out of sight, as a full-screen chat
    /// does, can show it where the person will see it. It is also among
    /// [`launch_notices`](Self::launch_notices). See
    /// [`small_window_notice`](crate::memory::small_window_notice).
    #[must_use]
    pub fn small_window_notice(&self, provider: &str) -> Option<String> {
        let limits = self.limits();
        let (window, source) = limits.windows.get(provider)?;
        let model = self.provider_model(provider).unwrap_or_default();
        crate::memory::small_window_notice(provider, &model, window, *source)
    }

    /// Whether a conversation of this runtime keeps its turns' tool work
    /// unless it says otherwise.
    #[must_use]
    pub fn keeps_tool_rounds(&self) -> bool {
        self.inner.keep_tool_rounds
    }

    /// The cap on kept tool results that was set for this runtime, in
    /// tokens. `None` leaves each conversation a quarter of its window.
    #[must_use]
    pub fn tool_history_tokens(&self) -> Option<usize> {
        self.inner.tool_history_tokens
    }

    /// Returns the auto-compaction policy applied inside the prompt loop
    /// for the default provider.
    ///
    /// `None` means its turns are not compacted. See
    /// [`compaction_for`](Self::compaction_for).
    #[must_use]
    pub fn compaction(&self) -> Option<crate::memory::CompactionConfig> {
        self.compaction_for(self.default_provider_name())
    }

    /// Returns the auto-compaction policy applied to turns that use
    /// `provider`.
    ///
    /// A policy that was asked for, with [`ActonAIBuilder::compaction`] or
    /// `auto_compact = true`, applies to every provider. With nothing said,
    /// compaction is on for a provider whose window size is known and is at
    /// least [`AUTO_COMPACT_MIN_WINDOW`](crate::memory::AUTO_COMPACT_MIN_WINDOW)
    /// tokens. It is off for a smaller window, and for one left on the small
    /// default for an unknown model: measured against a window that small it
    /// would summarize every few rounds, and each summary is a paid request.
    #[must_use]
    pub fn compaction_for(&self, provider: &str) -> Option<crate::memory::CompactionConfig> {
        self.inner.limits.borrow().compaction_for(provider)
    }

    /// Returns a handle that executes tools under this runtime's sandbox.
    ///
    /// `Some` when the builder was configured with
    /// [`with_process_sandbox`](ActonAIBuilder::with_process_sandbox) or
    /// [`with_process_sandbox_config`](ActonAIBuilder::with_process_sandbox_config)
    /// (or an equivalent TOML `[sandbox]` section); `None` otherwise. The
    /// handle shares the runtime's factory, so what it executes is isolated
    /// exactly as a sandboxed builtin would be.
    ///
    /// This exists for embedders that implement their own tool executors —
    /// an ACP agent daemon wrapping builtin execution with its own approval
    /// protocol, say — and need to run the underlying work on the same
    /// sandbox path `.use_builtins()` uses, rather than losing isolation by
    /// calling executors in-process. For wrapping one specific builtin,
    /// [`builtin_executor`](Self::builtin_executor) already pairs the tool
    /// with this decision.
    ///
    /// Note that a sandbox configured here re-execs the **current binary**;
    /// an embedder's `main` must call
    /// [`runner::run_if_sandbox_child`](crate::tools::sandbox::process::runner::run_if_sandbox_child)
    /// first thing, as documented there.
    #[must_use]
    pub fn sandboxed_execution(&self) -> Option<crate::tools::sandbox::SandboxedExecution> {
        self.inner
            .sandbox_factory
            .as_ref()
            .map(|factory| crate::tools::sandbox::SandboxedExecution::new(Arc::clone(factory)))
    }

    /// Who rules on a tool call before it runs, as launch resolved it from
    /// the builder and the configuration.
    ///
    /// An application shows this so a person knows whether they will be
    /// asked. It does not change with the approval mode while the runtime
    /// runs: [`Approvals::mode`](crate::approval::desk::Approvals::mode) of
    /// [`approvals`](Self::approvals) is the mode of now. For the sandbox, see
    /// [`sandbox_config`](Self::sandbox_config).
    #[must_use]
    pub fn approval_in_force(&self) -> crate::safe_defaults::ApprovalInForce {
        self.inner.approval_in_force
    }

    /// The approval desk that rules on this runtime's tool calls, for
    /// whoever can put a question to a person.
    ///
    /// `None` unless the runtime was built with
    /// [`SafeDefaults::ask_through`](crate::safe_defaults::SafeDefaults::ask_through),
    /// and when a hook of the program's own rules instead.
    #[must_use]
    pub fn approvals(&self) -> Option<&crate::approval::desk::Approvals> {
        self.inner.approvals.as_ref()
    }

    /// Returns the sandbox configuration this runtime is enforcing.
    ///
    /// `Some` exactly when [`sandboxed_execution`](Self::sandboxed_execution)
    /// is `Some`, carrying the limits and the
    /// [`HardeningMode`](crate::tools::sandbox::HardeningMode) actually in
    /// force after the builder, the TOML `[sandbox]` section, and the
    /// defaults have all been resolved.
    ///
    /// This is for saying so out loud: a governed deployment is usually
    /// required to report whether isolation and OS hardening are active, and
    /// an operator who has to infer that from a config file is reading an
    /// intention rather than a fact.
    #[must_use]
    pub fn sandbox_config(&self) -> Option<&ProcessSandboxConfig> {
        self.inner.sandbox_config.as_ref()
    }

    /// The directory this runtime's filesystem built-ins are confined to.
    ///
    /// `None` unless [`ActonAIBuilder::workspace`] set one. When present,
    /// [`PromptBuilder::use_builtins`](crate::prompt::PromptBuilder::use_builtins)
    /// — and so every prompt on a runtime with automatic built-ins —
    /// registers the built-ins confined to it, on both the in-process and the
    /// sandboxed path.
    #[must_use]
    pub fn workspace(&self) -> Option<&std::path::Path> {
        self.inner.workspace.as_deref()
    }

    /// What a [`ProjectFiles`](crate::mention::ProjectFiles) needs to list
    /// the files this runtime's file tools may read, for a person who points
    /// at one with `@`.
    ///
    /// The folder is the [`workspace`](Self::workspace), or the current
    /// directory without one. What the tools are kept out of is left out.
    #[must_use]
    pub fn project_files(&self) -> crate::mention::ProjectFilesConfig {
        let folder = self.inner.workspace.clone().unwrap_or_else(|| ".".into());
        let closed = self.inner.kept_out.iter().chain(&self.inner.shielded);
        closed.fold(
            crate::mention::ProjectFilesConfig::new(folder),
            crate::mention::ProjectFilesConfig::keep_out_of,
        )
    }

    /// Returns the named builtin's execution path, sandbox routing included.
    ///
    /// `None` when builtins were not configured on this runtime or the name
    /// is not among them. The returned executor makes the same decision
    /// `.use_builtins()` makes for the prompt loop — and is in fact what the
    /// prompt loop registers — so a tool configured `sandboxed` on a runtime
    /// with a sandbox routes through it, and everything else runs in-process.
    ///
    /// This exists for embedders that wrap builtin execution (approval
    /// flows, protocol adapters, extra logging) while keeping the sandboxing
    /// the runtime would have applied. Note that the prompt loop's
    /// tool-approval gate and audit trail wrap *registered* tools: a wrapper
    /// registered on a prompt keeps both, a direct
    /// [`call`](crate::tools::builtins::BuiltinExecutor::call) outside the
    /// loop deliberately has neither.
    #[must_use]
    pub fn builtin_executor(&self, name: &str) -> Option<crate::tools::builtins::BuiltinExecutor> {
        let builtins = self.inner.builtins.as_ref()?;
        let config = builtins.get_config(name)?;
        let reach = self.inner.reach();
        let confined = match reach.is_plain() {
            true => None,
            false => crate::tools::builtins::reaching_executor(name, None, reach),
        };
        let executor = match self.shell_without_keys(name, None).or(confined) {
            Some(shell) => Arc::new(shell),
            None => builtins.get_executor(name)?,
        };
        let sandbox = if config.sandboxed {
            self.sandboxed_execution()
        } else {
            None
        };
        Some(crate::tools::builtins::BuiltinExecutor::new(
            name, executor, sandbox,
        ))
    }

    /// Returns the named builtin's execution path, confined to `root`.
    ///
    /// The same executor [`builtin_executor`](Self::builtin_executor) hands
    /// out, except that every filesystem-capable builtin is built for exactly
    /// one directory: `root` and nothing else. The process working directory
    /// and the system temp directory — which the unconfined defaults allow —
    /// are *not* reachable, which is the point for a host that serves more
    /// than one workspace from one runtime and must not let a caller's tools
    /// wander into the daemon's own files or a shared `/tmp`.
    ///
    /// The confinement holds on both paths: in-process the executor validates
    /// against `root`, and a sandboxed tool carries `root` into the child, so
    /// the two cannot enforce different boundaries.
    ///
    /// The tools that only read reach the folders of
    /// [`tools_also_read`](ActonAIBuilder::tools_also_read) as well, whatever
    /// `root` is.
    ///
    /// Tools with no filesystem reach (`calculate`, `web_fetch`, …) are
    /// returned unchanged.
    ///
    /// `None` when builtins were not configured on this runtime, or the name
    /// is not among them.
    #[must_use]
    pub fn builtin_executor_in(
        &self,
        name: &str,
        root: &std::path::Path,
    ) -> Option<crate::tools::builtins::BuiltinExecutor> {
        let builtins = self.inner.builtins.as_ref()?;
        let config = builtins.get_config(name)?;
        let executor = match self.shell_without_keys(name, Some(root)).or_else(|| {
            crate::tools::builtins::reaching_executor(name, Some(root), self.inner.reach())
        }) {
            Some(scoped) => Arc::new(scoped),
            None => builtins.get_executor(name)?,
        };
        let sandbox = if config.sandboxed {
            self.sandboxed_execution()
        } else {
            None
        };
        Some(
            crate::tools::builtins::BuiltinExecutor::new(name, executor, sandbox)
                .in_root(root.to_path_buf()),
        )
    }

    /// The variables that a command of the tools' does not inherit.
    pub(crate) fn withheld_env(&self) -> &[String] {
        &self.inner.withheld_env
    }

    /// The shell builtin with this runtime's provider keys kept out of its
    /// commands' environment, when `name` is the shell and there are any.
    ///
    /// A command the model writes inherits the process environment, and the
    /// key the model is called with is usually in it. The model has no use
    /// for that key, and one `env` would put it in the conversation, the
    /// run record and anything a prompt injection sends it to. The sandbox
    /// already starts commands with a short list of variables; this is the
    /// same care for a runtime that runs without one.
    fn shell_without_keys(
        &self,
        name: &str,
        root: Option<&std::path::Path>,
    ) -> Option<crate::tools::BoxedToolExecutor> {
        if name != "bash" || self.inner.withheld_env.is_empty() {
            return None;
        }
        let shell = crate::tools::builtins::BashTool::new()
            .with_kept_out(self.inner.kept_out.clone())
            .without_env(self.inner.withheld_env.iter().cloned());
        Some(Box::new(match root {
            Some(root) => shell.with_root(root.to_path_buf()),
            None => shell,
        }))
    }

    /// Returns the MCP tools discovered at launch, if any server is configured.
    ///
    /// `None` means no `[mcp_servers.*]` entry and no
    /// [`with_mcp_server`](ActonAIBuilder::with_mcp_server) call.
    #[must_use]
    pub fn mcp(&self) -> Option<&crate::mcp::McpTools> {
        self.inner.mcp.as_ref()
    }

    /// Whether a person must be asked about every shell command, because
    /// nothing else keeps one out of a sign-in kept inside the folder the
    /// tools work in. True only after a launch that was given
    /// [`ActonAIBuilder::shell_asked_each_time`]. A front end then offers
    /// no "always allow" for the shell.
    #[must_use]
    pub fn shell_needs_asking(&self) -> bool {
        self.inner.shell_needs_asking
    }

    /// Returns whether built-in tools are enabled.
    #[must_use]
    pub fn has_builtins(&self) -> bool {
        self.inner.builtins.is_some()
    }

    /// Returns whether builtins are automatically enabled on each prompt.
    ///
    /// When true, [`prompt()`](Self::prompt), [`continue_with()`](Self::continue_with),
    /// and [`conversation()`](Self::conversation) automatically add builtins without
    /// requiring [`use_builtins()`](crate::prompt::PromptBuilder::use_builtins).
    #[must_use]
    pub fn is_auto_builtins(&self) -> bool {
        self.inner.auto_builtins
    }

    /// Continues a conversation from existing messages.
    ///
    /// This is a clearer alternative to `.prompt("").messages(...)` when you want
    /// to continue a conversation without adding a new user message. The provided
    /// messages become the conversation history.
    ///
    /// If [`with_builtins`](ActonAIBuilder::with_builtins) was configured, builtins
    /// are automatically enabled (unless [`manual_builtins`](ActonAIBuilder::manual_builtins)
    /// was used).
    ///
    /// Unlike [`prompt`](Self::prompt), this attaches **no** checkpoint sink,
    /// even when the runtime was launched with a `[checkpoint]` section: the
    /// history is the caller's, so the checkpoint's identity is too. A caller
    /// that wants the turn recorded calls
    /// [`PromptBuilder::checkpoint`](crate::prompt::PromptBuilder::checkpoint)
    /// with the store from [`checkpoint_store`](Self::checkpoint_store) and an
    /// ID of its own, usually alongside
    /// [`conversation_id`](crate::prompt::PromptBuilder::conversation_id).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let history = vec![
    ///     Message::user("What is Rust?"),
    ///     Message::assistant("Rust is a systems programming language..."),
    ///     Message::user("How does ownership work?"),
    /// ];
    ///
    /// let response = runtime
    ///     .continue_with(history)
    ///     .system("Be concise.")
    ///     .on_token(|t| print!("{t}"))
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn continue_with(&self, messages: impl IntoIterator<Item = Message>) -> PromptBuilder {
        let mut builder = PromptBuilder::new(self.clone(), String::new());
        builder = builder.messages(messages);
        if self.inner.auto_builtins && self.inner.builtins.is_some() {
            builder = builder.use_builtins();
        }
        builder = self.inject_skill_tools(builder);
        builder = self.inject_mcp_tools(builder);
        builder = self.inject_custom_tools(builder);
        builder
    }

    /// Like [`continue_with`](Self::continue_with), offering only the tools
    /// named in `tools`, whether or not they are registered automatically.
    pub(crate) fn continue_with_only(
        &self,
        messages: impl IntoIterator<Item = Message>,
        tools: &[String],
    ) -> PromptBuilder {
        let mut builder = self.continue_with(messages);
        if !self.inner.auto_builtins {
            builder = builder.use_builtins();
        }
        let tools: Vec<&str> = tools.iter().map(String::as_str).collect();
        builder.only_tools(&tools)
    }

    /// Every tool name [`continue_with_only`](Self::continue_with_only) knows.
    pub(crate) fn tool_names(&self) -> Vec<String> {
        let mut names = self.injected_tool_names();
        if !self.inner.auto_builtins {
            names.extend(self.builtin_names());
        }
        names.sort_unstable();
        names
    }

    fn builtin_names(&self) -> Vec<String> {
        self.inner
            .builtins
            .iter()
            .flat_map(BuiltinTools::configs)
            .map(|(_, config)| config.definition.name.clone())
            .collect()
    }

    /// Registers every discovered MCP tool on `builder`. No-op when no MCP
    /// server is configured.
    ///
    /// There is no opt-out: configuring a server is the request to use it.
    /// Each executor holds a
    /// [`SupervisedChild`](acton_reactive::prelude::SupervisedChild), so a
    /// server that reconnects mid-conversation keeps working without the
    /// prompt being rebuilt.
    #[inline]
    fn inject_mcp_tools(&self, mut builder: PromptBuilder) -> PromptBuilder {
        let Some(mcp) = &self.inner.mcp else {
            return builder;
        };

        for (name, config) in mcp.configs() {
            let Some(executor) = mcp.get_executor(name) else {
                continue;
            };
            builder = builder.with_tool(config.definition.clone(), move |args| {
                let executor = Arc::clone(&executor);
                async move { executor.execute(args).await }
            });
        }

        builder
    }

    /// Registers the `list_skills` / `activate_skill` tools on `builder` when
    /// a skill registry is configured. No-op otherwise.
    ///
    /// Called from both [`prompt`](Self::prompt) and
    /// [`continue_with`](Self::continue_with) so every `PromptBuilder` the
    /// facade hands out — including the ones [`Conversation`] rebuilds per
    /// turn — has the skill tools available without per-call wiring.
    #[inline]
    fn inject_skill_tools(&self, builder: PromptBuilder) -> PromptBuilder {
        // A registry with nothing in it is not worth two tools, unless the
        // application asked for paths and finds out that way.
        let registry = self.skills();
        let registry = registry.filter(|now| now.is_offered() || self.inner.skill_paths_given);
        if let Some(registry) = &registry {
            use crate::tools::builtins::{ActivateSkillTool, ListSkillsTool};
            use crate::tools::ToolExecutorTrait;
            let list_tool = ListSkillsTool::new(Arc::clone(registry));
            let activate_tool = ActivateSkillTool::new(Arc::clone(registry));
            return builder
                .with_tool(ListSkillsTool::config().definition, move |args| {
                    list_tool.execute(args)
                })
                .with_tool(ActivateSkillTool::config().definition, move |args| {
                    activate_tool.execute(args)
                });
        }
        builder
    }

    /// Registers every runtime-wide custom tool on `builder`. No-op when none
    /// were staged.
    ///
    /// Called from both [`prompt`](Self::prompt) and
    /// [`continue_with`](Self::continue_with) — the same pair of sites the
    /// skill and MCP injections use — so every `PromptBuilder` the facade
    /// hands out, including the ones a
    /// [`Conversation`](crate::conversation::Conversation) rebuilds per turn,
    /// carries the tools registered once at build time.
    #[inline]
    fn inject_custom_tools(&self, builder: PromptBuilder) -> PromptBuilder {
        if self.inner.custom_tools.is_empty() {
            return builder;
        }
        builder.with_tool_specs(
            self.inner
                .custom_tools
                .iter()
                .map(crate::prompt::SharedToolSpec::to_tool_spec),
        )
    }

    /// Every tool name [`prompt`](Self::prompt) and
    /// [`continue_with`](Self::continue_with) inject automatically.
    ///
    /// This is the collision set a per-conversation tool is checked against:
    /// a name in this list is already taken on every turn the conversation
    /// will run, so registering it again could only shadow or duplicate.
    pub(crate) fn injected_tool_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        if self.inner.auto_builtins {
            names.extend(self.builtin_names());
        }
        let offered =
            |skills: &crate::skills::Skills| self.inner.skill_paths_given || skills.may_have_any();
        if self.inner.skills.as_ref().is_some_and(offered) {
            use crate::tools::builtins::{ActivateSkillTool, ListSkillsTool};
            names.push(ListSkillsTool::config().definition.name);
            names.push(ActivateSkillTool::config().definition.name);
        }
        if let Some(mcp) = &self.inner.mcp {
            names.extend(
                mcp.configs()
                    .map(|(_, config)| config.definition.name.clone()),
            );
        }
        names.extend(
            self.inner
                .custom_tools
                .iter()
                .map(|spec| spec.name().to_string()),
        );
        names
    }

    /// Starts a managed conversation session.
    ///
    /// This returns a [`ConversationBuilder`] that can be used to configure
    /// and create a [`Conversation`](crate::conversation::Conversation) with
    /// automatic history management.
    ///
    /// Using `Conversation` eliminates the boilerplate of manually tracking
    /// conversation history - messages are automatically added to history
    /// after each exchange.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let conv = runtime.conversation()
    ///     .system("You are a helpful assistant.")
    ///     .build()
    ///     .await;
    ///
    /// // Each send() automatically manages history
    /// let response = conv.send("What is Rust?").await?;
    /// println!("Assistant: {}", response.text);
    ///
    /// // Conversation remembers context
    /// let response = conv.send("How does ownership work?").await?;
    /// println!("Assistant: {}", response.text);
    /// ```
    #[must_use]
    pub fn conversation(&self) -> ConversationBuilder {
        ConversationBuilder::new(self.clone())
    }

    /// Shuts down the runtime gracefully.
    ///
    /// This stops all actors and releases resources.
    ///
    /// # Errors
    ///
    /// Returns an error if the shutdown fails.
    /// Whether this runtime is currently admitting new turns, and if not, why.
    ///
    /// Free to call: one relaxed atomic load.
    #[must_use]
    pub fn admission_state(&self) -> crate::introspection::AdmissionState {
        self.inner.admission.state()
    }

    /// Stops admitting new turns. Turns already running are unaffected.
    ///
    /// The in-process twin of `acton-ai pause`, and available whether or not
    /// the `ipc` feature is compiled in — an embedder with its own control
    /// plane needs this lever without needing a socket.
    ///
    /// A turn refused while paused fails with
    /// [`ActonAIError::is_turns_not_admitted`], which is a refusal rather than
    /// a failure: nothing was sent and nothing was spent.
    ///
    /// Returns the state now in force.
    pub fn pause(&self) -> crate::introspection::AdmissionState {
        self.inner.admission.pause()
    }

    /// Admits new turns again after a [`pause`](Self::pause).
    ///
    /// Also lifts a [`drain`](Self::drain), for the operator who started one
    /// and changed their mind before the process went down.
    ///
    /// Returns the state now in force.
    pub fn resume(&self) -> crate::introspection::AdmissionState {
        self.inner.admission.resume()
    }

    /// Stops admitting new turns, with the intent of shutting down.
    ///
    /// Identical to [`pause`](Self::pause) from a turn's point of view; the
    /// difference is what it tells an operator reading `acton-ai status`. A
    /// paused process is waiting for a human, a draining one is waiting for
    /// its own in-flight work.
    ///
    /// This returns immediately — it closes the door, it does not wait for the
    /// room to empty. `acton-ai drain --wait` polls the status surface for
    /// that; in-process, a caller that needs the same thing awaits its own
    /// outstanding calls, which it is holding anyway.
    ///
    /// Returns the state now in force.
    pub fn drain(&self) -> crate::introspection::AdmissionState {
        self.inner.admission.drain()
    }

    /// The path of this runtime's control socket, when one is listening.
    ///
    /// `None` when introspection was not configured. Worth asking for even
    /// when it was: the default scheme suffixes the PID, so this is the only
    /// way to learn the address from inside the process.
    #[must_use]
    pub fn introspection_socket(&self) -> Option<&std::path::Path> {
        self.inner
            .introspection
            .as_ref()
            .map(|introspection| introspection.socket_path.as_path())
    }

    // =========================================================================
    // Time
    // =========================================================================

    /// Where this runtime reads the current time.
    ///
    /// Hand it to anything that writes timestamps on the runtime's behalf —
    /// [`MemoryStore::spawn_with_time_source`](crate::memory::MemoryStore::spawn_with_time_source),
    /// for one — so that a replay stamps them with the replayed time too.
    #[must_use]
    pub fn time_source(&self) -> &crate::clock::TimeSource {
        &self.inner.time
    }

    /// What this runtime's actors measure their waits by.
    pub(crate) fn wait_clock(&self) -> &crate::clock::WaitClock {
        &self.inner.wait_clock
    }

    /// The current time on this runtime's timeline.
    #[must_use]
    pub fn now(&self) -> crate::clock::EventTime {
        self.inner.time.now()
    }

    /// Records a tick now and broadcasts it to everything that runs on
    /// rhythm.
    ///
    /// The tick is stamped with this runtime's [`now`](Self::now), numbered,
    /// and — when a [`tick_journal`](ActonAIBuilder::tick_journal) is
    /// configured — written to disk before it is broadcast.
    ///
    /// Admission does not gate ticks. A paused or draining process still
    /// records that time passed; whatever the tick would have started is what
    /// admission refuses.
    ///
    /// # Errors
    ///
    /// A clock error when the journal cannot be written — the tick is then
    /// neither recorded nor broadcast — or a provider error when the clock
    /// cannot be reached.
    pub async fn tick(&self) -> Result<crate::clock::Ticked, ActonAIError> {
        self.inner
            .clock
            .ask(crate::clock::RecordTick {
                origin: crate::clock::TickOrigin::InProcess,
            })
            .await
            .map_err(|error| {
                ActonAIError::provider_error(format!("could not reach the clock: {error}"))
            })?
            .result
            .map_err(ActonAIError::clock)
    }

    /// Replays a tick journal through this runtime's clock, in order.
    ///
    /// Each entry moves the runtime's driven time source to the entry's time
    /// and is broadcast as a [`Ticked`](crate::clock::Ticked) with
    /// `replayed: true`, so [`on_tick`](ActonAIBuilder::on_tick) callbacks
    /// and anything else subscribed see the recorded timeline instead of
    /// today's. Returns the number of entries replayed.
    ///
    /// The runtime must have been built with a driven
    /// [`time_source`](ActonAIBuilder::time_source) starting at or before the
    /// journal's first entry, and without a
    /// [`tick_journal`](ActonAIBuilder::tick_journal) of its own.
    ///
    /// # Errors
    ///
    /// A clock error when the journal cannot be read or fails validation, or
    /// when the clock refuses an entry. Entries before the refused one have
    /// already been replayed.
    pub async fn replay_journal(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<usize, ActonAIError> {
        let entries = crate::clock::read_journal(path.as_ref()).map_err(ActonAIError::clock)?;
        let count = entries.len();
        for entry in entries {
            self.inner
                .clock
                .ask(crate::clock::ReplayEntry { entry })
                .await
                .map_err(|error| {
                    ActonAIError::provider_error(format!("could not reach the clock: {error}"))
                })?
                .result
                .map_err(ActonAIError::clock)?;
        }
        Ok(count)
    }

    /// Stops the runtime once its work is settled, and returns what it used.
    ///
    /// For an application that hands the count on to the next runtime with
    /// [`spend_carried`](ActonAIBuilder::spend_carried), or shows a final
    /// figure: a snapshot read while a request is still with its provider
    /// misses that request.
    ///
    /// From the call on, no new prompt is taken. It then waits, for at most
    /// `limit`, until every turn has stopped and no provider has a request
    /// queued or with its server, streamed or not; a request that was
    /// cancelled counts until its provider has let go of it. The usage is
    /// read after that, and the runtime is stopped as by
    /// [`shutdown`](Self::shutdown).
    ///
    /// When the limit passes first, the usage is read as it stands and
    /// [`FinalUsage::settled`] is `false`: what was still running is
    /// stopped with the runtime and may be missing from the figures.
    /// A request sent straight to a provider actor, outside a prompt or a
    /// conversation, is waited for as well.
    ///
    /// ```rust,ignore
    /// let last = first.shutdown_with_usage(Duration::from_secs(10)).await;
    /// if let Err(error) = &last.stopped {
    ///     tracing::warn!(%error, "the runtime did not stop cleanly");
    /// }
    /// let carried = last.usage.map(|usage| usage.to_carry()).unwrap_or_default();
    /// ```
    ///
    /// What was read is handed back even when the stop fails:
    /// [`FinalUsage::stopped`] holds what [`shutdown`](Self::shutdown)
    /// would have returned, so look at it.
    pub async fn shutdown_with_usage(self, limit: Duration) -> FinalUsage {
        // No new work: a prompt started from here on is refused.
        self.inner.is_shutdown.store(true, Ordering::SeqCst);

        let settled = self.settled(limit).await;
        // Every report a finished request sent is in the accountant's
        // mailbox once the broker has passed on what it holds, and the
        // question below queues behind them.
        let _ = self.inner.runtime.broker().ask(FlushBroadcasts).await;
        let usage = match self.inner.accountant.as_ref() {
            Some(accountant) => accountant.ask(GetUsage).await.ok(),
            None => None,
        };
        // The count is read by now, and a stop that fails does not take
        // it back: it travels with the stop's own result.
        let stopped = self.shutdown().await;
        FinalUsage {
            usage,
            settled,
            stopped,
        }
    }

    /// Tells every provider to send nothing more, and returns once each has
    /// dropped what still waited its turn.
    ///
    /// A provider that does not answer has stopped or is stuck, and neither
    /// may hold up a shutdown.
    async fn stop_sending(&self) {
        const LIMIT: Duration = Duration::from_secs(5);
        let roster = self.inner.roster.now();
        let providers = roster.iter().map(|(_, provider)| async {
            if let Err(error) = provider
                .handle
                .ask_with_timeout(crate::llm::SendNothingMore, LIMIT)
                .await
            {
                tracing::debug!(%error, "a provider did not say that it sends nothing more");
            }
        });
        futures::future::join_all(providers).await;
    }

    /// Stops every provider, and returns once each request that was with a
    /// server has been cut short and settled.
    ///
    /// One that takes too long is left to the stop of the whole runtime.
    async fn stop_providers(&self) {
        const LIMIT: Duration = Duration::from_secs(5);
        let roster = self.inner.roster.now();
        let providers = roster.iter().map(|(name, provider)| async move {
            match tokio::time::timeout(LIMIT, provider.handle.stop()).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => tracing::warn!(%name, %error, "a provider did not stop cleanly"),
                Err(_) => tracing::warn!(%name, "a provider takes long to stop"),
            }
        });
        futures::future::join_all(providers).await;
    }

    /// Waits, for at most `limit`, until no turn is open and no provider
    /// has a request queued or with its server. Returns whether that came
    /// true in time.
    ///
    /// Each question is given what is left of the limit: an `ask` on its
    /// own gives up after the framework's default wait, which would read
    /// as "settled" while a long turn is still running.
    async fn settled(&self, limit: Duration) -> bool {
        let until = tokio::time::Instant::now() + limit;
        let left = || until.saturating_duration_since(tokio::time::Instant::now());
        // Turns first: one that is between two requests has nothing with a
        // provider, and would send its next request after a provider said
        // it was idle.
        if !crate::prompt::no_turns_open(&self.inner.turns, left()).await {
            return false;
        }
        let roster = self.inner.roster.now();
        let providers = roster.iter().map(|(_, provider)| async {
            let answer = provider
                .handle
                .ask_with_timeout(crate::llm::WhenIdle, left())
                .await;
            crate::prompt::nothing_left_open(&answer)
        });
        futures::future::join_all(providers)
            .await
            .into_iter()
            .all(|idle| idle)
    }

    pub async fn shutdown(self) -> Result<(), ActonAIError> {
        self.inner.is_shutdown.store(true, Ordering::SeqCst);

        // The settings go on without this runtime.
        if self.inner.settings_are_shared {
            let broker = self.inner.runtime.broker();
            crate::tell::while_running(
                &self.inner.config_keeper,
                crate::config::keeper::Leave { broker },
            )
            .await;
        }

        // The socket goes first, before the actors it fronts. A listener that
        // outlived its actor would accept a connection and then fail to route
        // it, which reads to an operator as a broken process rather than a
        // stopped one.
        if let Some(introspection) = self.inner.introspection.as_ref() {
            introspection.shutdown();
        }

        // Get the runtime clone for shutdown. The Arc may still be shared,
        // so we clone the ActorRuntime (which is itself cheap to clone).
        let mut runtime = self.inner.runtime.clone();

        // What still waits for a rate limit is never sent, and the books hear
        // so while they are open.
        self.stop_sending().await;

        // The books close before everything else stops, and in order: the
        // accountant, then the journal that writes for it. Stopped side by
        // side with the rest, the journal could be gone before the
        // accountant had sent it the last request's cost, and the next
        // process would start with a budget that had forgotten it.
        if let (Some(accountant), Some(journal)) = (
            self.inner.accountant.as_ref(),
            self.inner.spend_journal.as_ref(),
        ) {
            crate::accounting::stop_in_order(&runtime.broker(), accountant, journal).await;
        }
        // On another runtime's books the requests that are still with a
        // server end first, and each says how it ended while there is still
        // someone to pass that on. What is set aside for them would
        // otherwise be kept from the others for as long as the books are
        // open.
        if let Some(relay) = self.inner.spend_relay.as_ref() {
            self.stop_providers().await;
            crate::accounting::stop_relay(&runtime.broker(), relay).await;
        }
        // The MCP servers stop before their supervisor, each through it, so
        // none reports its end to a mailbox that has closed.
        if let Some(mcp) = self.inner.mcp.as_ref() {
            mcp.stop().await;
        }
        // A turn that has just answered is still stopping, and the turn
        // supervisor tidies up after it with a message to itself. That
        // message must not find the supervisor's mailbox closed.
        crate::prompt::quiesce(&self.inner.turns).await;
        let stopped = runtime
            .shutdown_all()
            .await
            .map_err(|e| ActonAIError::launch_failed(e.to_string()));

        // Telemetry goes last, deliberately: the actors above broadcast on
        // their way down, and the telemetry actor records those broadcasts.
        // Flushing first would drop exactly the final batch — the spans and
        // counters covering the end of the run, which are the ones an
        // operator went looking for.
        //
        // Run even when stopping the actors failed: a failed shutdown is
        // precisely when the telemetry is worth having.
        if let Some(telemetry) = self.inner.telemetry.as_ref() {
            telemetry.shutdown();
        }

        stopped
    }
}

/// What a runtime used, read as it stopped.
///
/// Returned by [`ActonAI::shutdown_with_usage`].
#[derive(Debug, Clone)]
#[non_exhaustive]
#[must_use = "`stopped` says whether the runtime stopped cleanly"]
pub struct FinalUsage {
    /// The last snapshot of the runtime's books. `None` when usage tracking
    /// is off. With [`spend_on`](ActonAIBuilder::spend_on) it is the
    /// snapshot of the runtime that keeps the books, which goes on counting.
    pub usage: Option<UsageSnapshot>,
    /// Whether every turn had stopped and every request had ended before
    /// the snapshot was read. `false` when the limit passed first: the
    /// figures may then lack what was still running.
    pub settled: bool,
    /// How the stop itself went: what [`ActonAI::shutdown`] returns. The
    /// usage above was read before the stop and stands either way.
    pub stopped: Result<(), ActonAIError>,
}

/// Configuration for built-in tools.
#[derive(Default, Clone)]
enum BuiltinToolsConfig {
    /// No built-in tools
    #[default]
    None,
    /// All built-in tools
    All,
    /// Specific tools by name
    Select(Vec<String>),
}

/// Configuration for sandbox execution.
#[derive(Default, Clone)]
enum SandboxMode {
    /// No sandbox (default). Sandboxed tools execute in-process.
    #[default]
    None,
    /// Use the portable [`ProcessSandbox`](crate::tools::sandbox::ProcessSandbox)
    /// with the supplied configuration.
    Process(Box<ProcessSandboxConfig>),
}

/// Builder for configuring and launching ActonAI.
///
/// # Single Provider Example
///
/// ```rust,ignore
/// let runtime = ActonAI::builder()
///     .app_name("my-chat-app")
///     .ollama("qwen2.5:7b")
///     .launch()
///     .await?;
/// ```
///
/// # Multi-Provider Example
///
/// ```rust,ignore
/// let runtime = ActonAI::builder()
///     .app_name("my-app")
///     .provider_named("claude", ProviderConfig::anthropic("sk-..."))
///     .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
///     .default_provider("local")
///     .launch()
///     .await?;
/// ```
///
/// # Config File Example
///
/// ```rust,ignore
/// let runtime = ActonAI::builder()
///     .app_name("my-app")
///     .from_config()?  // Load from config file
///     .launch()
///     .await?;
/// ```
#[derive(Default)]
pub struct ActonAIBuilder {
    app_name: Option<String>,
    /// Named provider configurations
    providers: HashMap<String, ProviderConfig>,
    /// Clients the application supplied, by the provider name they serve.
    /// Each is handed to its provider actor at launch, which owns it from
    /// then on.
    provider_clients: HashMap<String, Arc<dyn LLMClient>>,
    /// The app that signs in with ChatGPT, for providers of that type.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    chatgpt: Option<crate::chatgpt::ChatGptApp>,
    /// A sign-in service that is already running, which outlives this runtime.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    chatgpt_service: Option<crate::chatgpt::ChatGpt>,
    /// The name of the default provider
    default_provider_name: Option<String>,
    builtins: BuiltinToolsConfig,
    auto_builtins: bool,
    sandbox_mode: SandboxMode,
    /// The directory staged by [`workspace`](Self::workspace), resolved and
    /// checked in [`launch`](Self::launch).
    workspace: Option<PathBuf>,
    /// Custom tools staged by [`with_tool`](Self::with_tool),
    /// [`with_tool_executor`](Self::with_tool_executor), and
    /// [`add_tool`](Self::add_tool). Name-checked against the built-ins, the
    /// skill tools, the MCP tools, and each other in
    /// [`launch`](Self::launch), then injected into every prompt.
    custom_tools: Vec<crate::prompt::SharedToolSpec>,
    /// Skill paths staged by [`ActonAIBuilder::with_skill_paths`] /
    /// [`with_skill_path`]. Loaded once in [`launch`](Self::launch) into a
    /// shared [`SkillRegistry`](crate::skills::SkillRegistry).
    skill_paths: Vec<PathBuf>,
    /// The folders skills are read from by custom.
    skill_folders: Option<crate::skills::SkillFolders>,
    /// Whether the configuration says to read none of them.
    no_skill_folders: bool,
    /// Framework-wide default for the agentic tool-call loop cap.
    ///
    /// `None` means "use whatever [`apply_config`](Self::apply_config) finds
    /// in the TOML, else fall back to
    /// [`DEFAULT_MAX_TOOL_ROUNDS`](crate::prompt::DEFAULT_MAX_TOOL_ROUNDS)".
    default_max_tool_rounds: Option<usize>,
    /// What it falls back to instead.
    tool_rounds_unless_set: Option<usize>,
    /// How many rounds in a row a turn may repeat itself. Builder beats TOML.
    default_max_repeated_rounds: Option<usize>,
    /// Whether the round limits above are the configuration's, which a
    /// running runtime then follows, and not ones set in code.
    tool_rounds_from_file: bool,
    repeated_rounds_from_file: bool,
    /// Whether the program lays its own effort and temperature over what
    /// each provider was started with, so that a provider keeps that.
    sampling_stays: bool,
    /// See [`no_stand_ins`](Self::no_stand_ins).
    no_stand_ins: bool,
    /// Set by [`follow_config_file`](Self::follow_config_file).
    follow_config_file: Option<bool>,
    /// Whether prompts are told today's date. Builder beats TOML.
    default_date_in_prompt: Option<bool>,
    /// How long one tool call may run. Builder beats TOML.
    default_tool_timeout: Option<Duration>,
    /// Context-window settings loaded from `[context]` in the TOML via
    /// [`apply_config`](Self::apply_config).
    context_config: Option<crate::config::ContextFileConfig>,
    /// Explicit [`ContextWindow`](crate::memory::ContextWindow) override set
    /// via [`context_window`](Self::context_window). Wins over config cascade
    /// at launch.
    context_window_override: Option<crate::memory::ContextWindow>,
    /// How long the launch waits for a provider's server to describe its
    /// model, when not the default.
    model_wait: Option<Duration>,
    /// Takes what the launch has to say in place of the log's warnings.
    launch_reporter: Option<crate::launch::LaunchReporter>,
    /// Whether the launch leaves out an MCP server or a skill path that
    /// fails.
    without_what_failed: bool,
    /// Set by [`without_context_window`](Self::without_context_window) to
    /// explicitly disable per-turn truncation for [`Conversation`].
    context_window_disabled: bool,
    /// Explicit compaction policy set via [`compaction`](Self::compaction).
    /// Wins over `auto_compact` under `[context]` in TOML.
    compaction_override: Option<crate::memory::CompactionConfig>,
    /// Set by [`without_compaction`](Self::without_compaction) to refuse the
    /// TOML section outright.
    compaction_disabled: bool,
    /// Set by [`keep_tool_rounds`](Self::keep_tool_rounds). Wins over
    /// `keep_tool_rounds` under `[context]` in TOML.
    keep_tool_rounds: Option<bool>,
    /// Set by [`tool_history_tokens`](Self::tool_history_tokens). Wins over
    /// the TOML key of that name.
    tool_history_tokens: Option<usize>,
    /// Per-provider native context window, captured from `[providers.<name>].context_window_tokens`
    /// during [`apply_config`](Self::apply_config). At launch the entry for the
    /// resolved default provider wins over the global `[context] max_tokens`.
    context_window_per_provider: HashMap<String, usize>,
    /// External MCP servers staged by [`with_mcp_server`](Self::with_mcp_server)
    /// and by `[mcp_servers.*]` in TOML. Each becomes one supervised
    /// connection actor at launch.
    mcp_servers: HashMap<String, crate::config::McpServerConfig>,
    mcp_event_callback: Option<Arc<dyn Fn(crate::mcp::McpEvent) + Send + Sync>>,
    /// Whether to spawn the cost accountant at launch.
    ///
    /// `None` means "not decided here", which lets `[defaults]
    /// usage_tracking` speak; the framework default when neither does is
    /// **on**. Builder beats TOML beats default, matching `max_tool_rounds`.
    usage_tracking: Option<bool>,
    /// Pricing per configured provider, collected from
    /// `[providers.<name>.pricing]` and converted to integer micro-USD at
    /// load. Empty when nothing is priced, which is a supported state.
    pricing: PricingTable,
    /// Caps set programmatically with [`budget`](Self::budget) or
    /// [`budget_usd`](Self::budget_usd).
    ///
    /// Present, this replaces `[budget]` from the config file **wholesale** —
    /// the same rule `usage_tracking` follows, and for the same reason: a
    /// half-merged budget is a cap nobody wrote.
    budget: Option<Budget>,
    /// The `[budget]` section from a config file, used only when the builder
    /// sets no budget of its own. Resolved at launch rather than in
    /// [`apply_config`](Self::apply_config), so `.budget(..)` wins whether it
    /// is called before or after `.from_config()`.
    budget_file: Option<crate::config::BudgetFileConfig>,
    /// The entry that each further model of a provider belongs to, by the
    /// name the model has here.
    services: std::collections::BTreeMap<String, String>,
    /// Another runtime's accountant and budget, set with
    /// [`spend_on`](Self::spend_on). This runtime then keeps no books of
    /// its own.
    shared_spend: Option<SharedSpend>,
    /// The registry of the runtime whose rate limits this one counts on.
    shared_limits: Option<ActorHandle>,
    /// Whose failures of a provider it counts with its own.
    share_outages: Option<ShareOutages>,
    /// The runtime it works beside, set with [`beside`](Self::beside).
    beside: Option<ActonAI>,
    /// See [`working_for`](Self::working_for).
    works_for: Vec<AllowanceId>,
    spend_carried: crate::accounting::SpendCarried,
    /// Callback registered with [`on_budget_event`](Self::on_budget_event).
    budget_event_callback: Option<Arc<dyn Fn(BudgetEvent) + Send + Sync>>,
    /// Callback registered with [`on_failover_event`](Self::on_failover_event).
    failover_event_callback: Option<Arc<dyn Fn(FailoverEvent) + Send + Sync>>,
    /// Telemetry set programmatically with [`telemetry`](Self::telemetry),
    /// [`telemetry_otlp`](Self::telemetry_otlp), or
    /// [`telemetry_from_globals`](Self::telemetry_from_globals).
    ///
    /// Present, this replaces `[telemetry]` from the config file
    /// **wholesale** — the same rule `budget` and `usage_tracking` follow.
    #[cfg(feature = "otel")]
    telemetry: Option<TelemetrySetup>,
    /// The `[telemetry]` section from a config file, used only when the
    /// builder sets no telemetry of its own. Resolved at launch rather than
    /// in [`apply_config`](Self::apply_config), so a builder call wins
    /// whether it comes before or after `.from_config()`.
    ///
    /// Unconditional: a build without the `otel` feature still has to notice
    /// this section and refuse the launch rather than ignore it.
    telemetry_file: Option<crate::config::TelemetryFileConfig>,
    /// Introspection set programmatically by
    /// [`introspection`](Self::introspection) or
    /// [`introspection_at`](Self::introspection_at).
    ///
    /// Present, this replaces `[introspection]` from the config file
    /// **wholesale** — the same rule `budget` and `telemetry` follow.
    introspection: Option<crate::introspection::IntrospectionConfig>,
    /// The `[introspection]` section from a config file, used only when the
    /// builder sets none of its own.
    ///
    /// Unconditional: a build without the `ipc` feature still has to notice
    /// this section at launch and refuse, rather than ignore it.
    introspection_file: Option<crate::config::IntrospectionFileConfig>,
    /// A policy set programmatically with [`tool_policy`](Self::tool_policy).
    ///
    /// Present, this replaces `[tool_policy]` from the config file
    /// **wholesale** — the rule budgets already follow, and for the same
    /// reason: a half-merged policy is a rule nobody wrote.
    tool_policy: Option<crate::policy::ToolPolicy>,
    /// What the application's system prompt says of tools.
    tool_prompt: Option<crate::conversation::ToolPrompt>,
    /// The `[tool_policy]` section, used only when the builder sets no policy
    /// of its own. Resolved at launch rather than in
    /// [`apply_config`](Self::apply_config), so `.tool_policy(..)` wins
    /// whether it is called before or after `.from_config()`.
    tool_policy_file: Option<crate::config::ToolPolicyFileConfig>,
    /// The approval hook, which has no TOML form and so is always the
    /// builder's. Attached to whichever policy resolves.
    tool_approval_hook: Option<Arc<dyn crate::policy::ApprovalHookFn>>,
    /// Who rules on a call under
    /// [`with_safe_defaults`](Self::with_safe_defaults). Kept until launch,
    /// because whether anyone is asked depends on the tool policy that
    /// wins, and a later builder call can still change which one does.
    pub(crate) safe_approval: Option<crate::safe_defaults::Approval>,
    /// The host's word that a person is asked about every shell command.
    shell_asked_each_time: bool,
    /// Folders no builtin may read or change.
    kept_out: Vec<PathBuf>,
    /// The same, for folders that never stop a launch.
    shielded: Vec<PathBuf>,
    /// Files and folders the file tools may read and not change.
    unwritable: Vec<PathBuf>,
    /// Folders the file tools read beside the workspace.
    also_read: Vec<PathBuf>,
    /// What [`safe_start`](Self::safe_start) leaves for launch.
    pub(crate) start: crate::safe_defaults::AtLaunch,
    /// Audit settings set programmatically with [`audit`](Self::audit).
    audit: Option<crate::audit::AuditConfig>,
    /// The `[audit]` section, used only when the builder sets none.
    audit_file: Option<crate::config::AuditFileConfig>,
    /// Checkpoint settings set programmatically with
    /// [`checkpoint`](Self::checkpoint).
    checkpoint: Option<crate::checkpoint::CheckpointConfig>,
    /// The `[checkpoint]` section, used only when the builder sets none.
    checkpoint_file: Option<crate::config::CheckpointFileConfig>,
    /// Which search service `web_search` asks. Builder beats TOML.
    web_search: Option<crate::config::WebSearchFileConfig>,
    /// The `[web_search]` section, used only when the builder sets none.
    web_search_file: Option<crate::config::WebSearchFileConfig>,
    /// Whether `SIGTERM` should start a drain.
    drain_on_sigterm: bool,
    /// The time source set with [`time_source`](Self::time_source). `None`
    /// is the wall clock.
    time_source: Option<crate::clock::TimeSource>,
    /// What the providers measure their limits and their breakers by.
    wait_clock: crate::clock::WaitClock,
    /// Where ticks are journaled, set with [`tick_journal`](Self::tick_journal).
    tick_journal: Option<PathBuf>,
    /// Callback registered with [`on_tick`](Self::on_tick).
    tick_callback: Option<Arc<dyn Fn(crate::clock::Ticked) + Send + Sync>>,
    /// Actors of the crate's own to start before the clock; see
    /// [`spawn_before_clock`](Self::spawn_before_clock).
    early_actors: Vec<EarlyActor>,
    /// What the configuration said, for the runtime's configuration
    /// keeper: without its credentials, and with the file it came from.
    pub(crate) config_kept: crate::config::keeper::Kept,
}

/// Another runtime's books, for one that spends on them.
struct SharedSpend {
    accountant: ActorHandle,
    budget: Option<BudgetConfig>,
    /// Whether that runtime asks before every request, so that this one
    /// does too.
    asks_before_requests: bool,
    /// The prices that were set in code, when this runtime goes by the
    /// settings of the other, and the caps and the other prices follow them
    /// there.
    own_prices: Option<PricingTable>,
    /// What that runtime works for, and so this one.
    allowances: Arc<[AllowanceId]>,
}

impl SharedSpend {
    /// The books of `other`. `None` when it tracks no usage.
    fn of(other: &ActonAI) -> Option<Self> {
        Some(Self {
            accountant: other.inner.accountant.clone()?,
            budget: other.inner.budget.clone(),
            asks_before_requests: other.inner.asks_before_requests,
            allowances: Arc::clone(&other.inner.allowances),
            own_prices: None,
        })
    }
}

/// How a runtime's telemetry providers come to exist.
///
/// Two genuinely different situations rather than one with a flag: either
/// this crate installs the providers, or the surrounding application already
/// installed its own and this crate should emit into them.
#[cfg(feature = "otel")]
#[derive(Debug)]
enum TelemetrySetup {
    /// Install providers of our own, exporting over OTLP.
    Otlp(Box<crate::telemetry::Telemetry>),
    /// Take ownership of providers the caller already assembled through
    /// [`install_with_exporters`](crate::telemetry::install_with_exporters).
    Guard(Box<crate::telemetry::TelemetryGuard>),
    /// Emit into whatever providers are already installed as the process
    /// globals. Installs nothing and holds no guard.
    Globals,
}

/// Starts one actor during launch.
type EarlyActor = Box<
    dyn for<'a> FnOnce(&'a mut ActorRuntime) -> futures::future::BoxFuture<'a, ()> + Send + Sync,
>;

impl ActonAIBuilder {
    /// Sets the application name for logging and identification.
    ///
    /// This name is used in log files and for identifying the application.
    #[must_use]
    pub fn app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = Some(name.into());
        self
    }

    // =========================================================================
    // Multi-Provider API (new)
    // =========================================================================

    /// Registers a named provider configuration.
    ///
    /// This allows multiple providers to be configured, each with a unique name.
    /// Use [`default_provider`](Self::default_provider) to set which provider is
    /// used when none is specified.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .provider_named("claude", ProviderConfig::anthropic("sk-..."))
    ///     .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
    ///     .default_provider("local")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn provider_named(mut self, name: impl Into<String>, config: ProviderConfig) -> Self {
        let name = name.into();
        // The latest registration of a name wins whole: a configuration that
        // replaces a supplied client does not inherit that client.
        self.provider_clients.remove(&name);
        self.providers.insert(name, config);
        self
    }

    /// Registers a provider that sends its requests through a client of your
    /// own.
    ///
    /// Implement [`LLMClient`] for anything that
    /// can answer a request (a vendor this crate has no client for, a
    /// gateway with its own protocol, a recorded transcript, a scripted model
    /// for tests) and register it here. From then on it is a provider like
    /// any other: prompts, conversations, tools, structured output, failover,
    /// the rate limit and its queue, retries, the circuit breaker, budgets,
    /// usage reports and telemetry all work as they do for the built-in
    /// clients.
    ///
    /// `config` carries the settings around the client. Start from
    /// [`ProviderConfig::custom`], which names the model that usage reports
    /// and run records will show. The client's own
    /// [`provider_name`](crate::llm::LLMClient::provider_name) is the vendor
    /// label in logs and telemetry.
    ///
    /// # How the client is called
    ///
    /// The provider actor owns the client. It calls
    /// [`send_streaming_request`](crate::llm::LLMClient::send_streaming_request)
    /// (or `send_request`, when the configuration turns streaming off) from a
    /// task it tracks, never from inside a message handler, so a slow client
    /// does not hold up the actor. When a request is cancelled or the runtime
    /// shuts down, the client's future is dropped; write the client so that
    /// dropping it at any `.await` is safe.
    ///
    /// The provider enforces the configuration's
    /// [`timeout`](ProviderConfig::with_timeout) for the whole request and
    /// turns a panic in the client into a failed request. The
    /// configuration's `max_tokens`, `api_key`, `base_url` and provider-level
    /// `extra_body` are settings of the built-in HTTP clients and are not
    /// passed to yours. A `base_url` still says where your client sends a
    /// conversation, for [`ProviderInfo::location`](crate::providers::ProviderInfo::location):
    /// `http://localhost` for a model that runs in this process.
    ///
    /// # Errors at launch
    ///
    /// [`launch`](Self::launch) refuses a supplied client whose configuration
    /// sets a [`fallback_model`](ProviderConfig::with_fallback_model): the
    /// runtime cannot build a second client for another model. Use
    /// [`with_failover`](ProviderConfig::with_failover) to a second provider
    /// instead. It also refuses a [`ProviderType::Custom`](crate::llm::ProviderType::Custom)
    /// configuration registered without a client.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::*;
    /// use std::sync::Arc;
    ///
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .provider_client("mine", ProviderConfig::custom("my-model"), Arc::new(MyClient::new()))
    ///     .launch()
    ///     .await?;
    ///
    /// let answer = runtime.prompt("Hello").collect().await?;
    /// ```
    #[must_use]
    pub fn provider_client(
        mut self,
        name: impl Into<String>,
        config: ProviderConfig,
        client: Arc<dyn LLMClient>,
    ) -> Self {
        let name = name.into();
        self.provider_clients.insert(name.clone(), client);
        self.providers.insert(name, config);
        self
    }

    /// Names the app that signs in with ChatGPT, and where it keeps that
    /// sign-in, for providers configured with
    /// [`ProviderConfig::chatgpt_plan`] or `type = "chatgpt"`.
    ///
    /// Launching does not need anyone to be signed in. Until someone is,
    /// requests to such a provider fail with
    /// [`LLMErrorKind::SignInRequired`](crate::llm::LLMErrorKind::SignInRequired),
    /// and [`ActonAI::chatgpt`] gives the service to sign in with.
    ///
    /// Read the [`chatgpt`](crate::chatgpt) module's documentation first:
    /// OpenAI allows this for open-source apps that run on the person's own
    /// machine.
    ///
    /// # Errors at launch
    ///
    /// [`launch`](Self::launch) refuses a ChatGPT provider when this was not
    /// called, when its `base_url` is neither OpenAI's own over https nor
    /// this machine (the person's token would be sent there), when it sets a
    /// sampling parameter that route does not accept, and when it names a
    /// `fallback_model`.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    #[must_use]
    pub fn chatgpt(mut self, app: crate::chatgpt::ChatGptApp) -> Self {
        self.chatgpt = Some(app);
        self
    }

    /// Uses a sign-in service that is already running, in place of
    /// [`chatgpt`](Self::chatgpt), which starts one.
    ///
    /// For an app that keeps one sign-in for its whole life while it stops
    /// and starts runtimes: start the service once with
    /// [`ChatGpt::start`](crate::chatgpt::ChatGpt::start) on a runtime of its
    /// own, and hand a clone to each builder. Stopping this runtime leaves
    /// the sign-in alone. [`ActonAI::chatgpt`] returns the same service.
    ///
    /// The service broadcasts
    /// [`SessionEnded`](crate::chatgpt::SessionEnded) on the broker of the
    /// runtime it was started on, not on this one.
    ///
    /// Launching fails for the same reasons as with [`chatgpt`](Self::chatgpt).
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    #[must_use]
    pub fn chatgpt_service(mut self, service: crate::chatgpt::ChatGpt) -> Self {
        self.chatgpt_service = Some(service);
        self
    }

    /// Sets the name of the default provider.
    ///
    /// The default provider is used when no provider is specified on a prompt.
    /// If not set and only one provider exists, that provider becomes the default.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"))
    ///     .provider_named("cloud", ProviderConfig::anthropic("sk-..."))
    ///     .default_provider("local")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn default_provider(mut self, name: impl Into<String>) -> Self {
        self.default_provider_name = Some(name.into());
        self
    }

    /// Sets the framework-wide default cap on agentic tool-call rounds.
    ///
    /// Takes precedence over a `[defaults] max_tool_rounds` value loaded from
    /// a config file. Per-prompt
    /// [`PromptBuilder::max_tool_rounds`](crate::prompt::PromptBuilder::max_tool_rounds)
    /// calls override this on a per-request basis.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .max_tool_rounds(25)  // raise cap for this application
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn max_tool_rounds(mut self, max: usize) -> Self {
        self.default_max_tool_rounds = Some(max);
        self.tool_rounds_from_file = false;
        self
    }

    /// Sets the same cap for when nobody named one: neither
    /// [`max_tool_rounds`](Self::max_tool_rounds) nor the configuration.
    ///
    /// Without this it is
    /// [`DEFAULT_MAX_TOOL_ROUNDS`](crate::prompt::DEFAULT_MAX_TOOL_ROUNDS),
    /// which is few for an agent that works on files. An application with
    /// chats gives
    /// [`CHAT_MAX_TOOL_ROUNDS`](crate::prompt::CHAT_MAX_TOOL_ROUNDS) here, so
    /// that the person's own setting still counts, also when they take it
    /// away while the application runs.
    #[must_use]
    pub fn tool_rounds_unless_set(mut self, max: usize) -> Self {
        self.tool_rounds_unless_set = Some(max);
        self
    }

    /// Sets how many rounds in a row a turn may repeat itself before it is
    /// stopped. Zero turns the check off.
    ///
    /// Takes precedence over `max_repeated_rounds` under `[defaults]` in a
    /// config file, and
    /// [`PromptBuilder::max_repeated_rounds`](crate::prompt::PromptBuilder::max_repeated_rounds)
    /// overrides it for one prompt. That method says what counts as a
    /// repeat. The default is
    /// [`DEFAULT_MAX_REPEATED_ROUNDS`](crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS).
    #[must_use]
    pub fn max_repeated_rounds(mut self, max: usize) -> Self {
        self.default_max_repeated_rounds = Some(max);
        self.repeated_rounds_from_file = false;
        self
    }

    /// Sets which search service the `web_search` built-in tool asks.
    ///
    /// Without this, and without a `[web_search]` section in a config file,
    /// the tool asks DuckDuckGo, which needs no key. Whichever service is
    /// used, the model's queries are sent to it. A service that needs a key
    /// reads it from the environment when the runtime launches, and the
    /// launch fails with the variable's name when it is not there.
    ///
    /// Takes precedence over the config file. Has no effect on a runtime
    /// that does not offer `web_search`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::config::WebSearchFileConfig;
    ///
    /// let runtime = ActonAI::builder()
    ///     .app_name("researcher")
    ///     .from_config()?
    ///     .with_builtins()
    ///     .web_search(WebSearchFileConfig {
    ///         provider: Some("brave".to_string()),
    ///         ..WebSearchFileConfig::default()
    ///     })
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn web_search(mut self, config: crate::config::WebSearchFileConfig) -> Self {
        self.web_search = Some(config);
        self
    }

    /// Sets whether every prompt's system message ends with today's date.
    ///
    /// Off unless set, so a prompt is sent as its caller wrote it. Turn it
    /// on for an agent that talks to people or reads the news: a model
    /// otherwise takes the end of its training data for the present.
    ///
    /// Takes precedence over `date_in_prompt` under `[defaults]` in a config
    /// file, and
    /// [`PromptBuilder::date_in_prompt`](crate::prompt::PromptBuilder::date_in_prompt)
    /// overrides it for one prompt. That method says what the line is and
    /// where the day comes from.
    #[must_use]
    pub fn date_in_prompt(mut self, enabled: bool) -> Self {
        self.default_date_in_prompt = Some(enabled);
        self
    }

    /// Limits how long each tool call may run. **No limit by default.**
    ///
    /// A tool that runs out of time is stopped, and the model is told so it
    /// can try something else. Its effects up to that point stand. Waiting for
    /// an approval hook does not count toward the limit.
    ///
    /// Takes precedence over `tool_timeout_secs` under `[defaults]` in a
    /// config file.
    /// [`PromptBuilder::tool_timeout`](crate::prompt::PromptBuilder::tool_timeout)
    /// overrides it for one prompt.
    #[must_use]
    pub fn tool_timeout(mut self, limit: Duration) -> Self {
        self.default_tool_timeout = Some(limit);
        self
    }

    /// Enables or disables token-usage tracking. **Enabled by default.**
    ///
    /// When enabled the runtime spawns a cost accountant that tallies the
    /// usage every provider broadcasts, readable through
    /// [`ActonAI::usage`]. When disabled that actor is simply not spawned —
    /// providers still broadcast, since with no subscriber a broadcast costs
    /// nothing — and `usage()` returns a configuration error.
    ///
    /// Takes precedence over `usage_tracking` under `[defaults]` in a config
    /// file.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .ollama("qwen2.5:7b")
    ///     .usage_tracking(false)  // opt out
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn usage_tracking(mut self, enabled: bool) -> Self {
        self.usage_tracking = Some(enabled);
        self
    }

    /// Installs pricing for one configured provider.
    ///
    /// The programmatic twin of `[providers.<name>.pricing]`, and what makes
    /// a budget possible without a config file: caps compare priced spend, so
    /// a provider with no rates has no spend to compare.
    ///
    /// Repeatable, and last write wins — the same rule
    /// [`apply_config`](Self::apply_config) already follows for providers, so
    /// a call placed after `from_config()` overrides the file's rates and one
    /// placed before is overridden by them.
    ///
    /// For an Anthropic provider, a cache rate that is still the input rate
    /// is filled in at launch: see
    /// [`ModelPricing::or_anthropic_cache_rates`](crate::accounting::ModelPricing::or_anthropic_cache_rates).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::ModelPricing;
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .pricing(DEFAULT_PROVIDER_NAME, ModelPricing::from_dollars_per_mtok(3.0, 15.0))
    ///     .budget_usd(5.00)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn pricing(
        mut self,
        provider: impl Into<String>,
        pricing: crate::accounting::ModelPricing,
    ) -> Self {
        self.pricing.insert(provider, pricing);
        self
    }

    /// Caps process-wide spending at `dollars`, refusing requests past it.
    ///
    /// The one-liner form of [`budget`](Self::budget): a process-wide cap,
    /// warning at [`DEFAULT_WARN_AT_PERCENT`](crate::accounting::DEFAULT_WARN_AT_PERCENT),
    /// refusing at the cap. Reach for the full form when you need
    /// per-provider caps, a different warning threshold, or unpriced
    /// providers.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .budget_usd(5.00)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn budget_usd(self, dollars: f64) -> Self {
        self.budget(Budget::usd(dollars))
    }

    /// Installs spending caps enforced before every provider dispatch.
    ///
    /// Replaces any `[budget]` section from a config file wholesale, whether
    /// this is called before or after `from_config()`.
    ///
    /// Two things fail the launch rather than quietly weakening the cap: a
    /// budget alongside `usage_tracking(false)` (there would be nothing
    /// counting), and a budget alongside a configured provider that has no
    /// pricing (the cap could never be reached). [`Budget::allow_unpriced`]
    /// opts out of the second.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::Budget;
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .budget(
    ///         Budget::usd(5.00)
    ///             .provider("claude", 2.00)
    ///             .warn_at_percent(50),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn budget(mut self, budget: Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Counts this runtime's spend on `other`'s books, against `other`'s
    /// budget.
    ///
    /// For a runtime that does part of another's work, such as one run of
    /// several made side by side: one accountant sees every request, so a
    /// cap holds across all of them and what was spent is one figure. This
    /// runtime's own `[budget]` and usage tracking settings are set aside.
    /// Both runtimes must name their providers alike, since a request is
    /// priced by its provider's name. Does nothing when `other` tracks no
    /// usage.
    ///
    /// `other` must outlive this runtime's requests. Shutting this runtime
    /// down leaves `other`'s books open.
    #[must_use]
    pub fn spend_on(mut self, other: &ActonAI) -> Self {
        self.shared_spend = SharedSpend::of(other);
        self
    }

    /// Counts this runtime's requests with `other`'s, where both ask the same
    /// provider under the same `requests_per_minute`: the limit is the
    /// provider's and not a runtime's. `other` must outlive this runtime.
    pub(crate) fn paced_with(mut self, other: &ActonAI) -> Self {
        self.shared_limits = Some(other.inner.registry.clone());
        self
    }

    /// Has one circuit breaker for each provider together with the other
    /// runtimes that share these: once a provider is left alone, all of them
    /// leave it alone. They must be launched from the same configuration,
    /// and the one that began must outlive the others.
    pub(crate) fn sharing_outages(mut self, share: ShareOutages) -> Self {
        self.share_outages = Some(share);
        self
    }

    /// Takes the prices in force in `other`, so that a record made on this
    /// runtime says what its run was counted at there.
    pub(crate) fn with_prices_of(mut self, other: &ActonAI) -> Self {
        let prices = other.pricing();
        for name in other.provider_names() {
            if let Some(price) = prices.get(&name) {
                self = self.pricing(name, *price);
            }
        }
        self
    }

    /// Starts this runtime's caps from what earlier runtimes used.
    ///
    /// For an application that starts a runtime for each piece of work, one
    /// after another, and wants one cap to hold across all of them without
    /// a ledger file. Take the count from the runtime that stopped with
    /// [`UsageSnapshot::to_carry`] and give it to the next:
    ///
    /// ```rust,ignore
    /// let last = first.shutdown_with_usage(Duration::from_secs(10)).await;
    /// if let Err(error) = &last.stopped {
    ///     tracing::warn!(%error, "the runtime did not stop cleanly");
    /// }
    /// let carried = last.usage.map(|usage| usage.to_carry()).unwrap_or_default();
    /// let second = ActonAI::builder()
    ///     .from_config()?
    ///     .spend_carried(carried)
    ///     .launch()
    ///     .await?;
    /// ```
    ///
    /// Every cap goes on from there: the total and each provider's in
    /// dollars, and each provider's in tokens. The tokens carried are
    /// priced with this runtime's rates, so both runtimes must name their
    /// providers alike. What was carried shows in
    /// [`UsageSnapshot::carried`] and in the budget's figures, and is no
    /// part of this runtime's own totals.
    ///
    /// The count is carried in memory and is only as good as the hand-over:
    /// the runtimes must run one after another, and a request still running
    /// when the snapshot is taken is not in it. For runtimes side by side
    /// use [`spend_on`](Self::spend_on).
    ///
    /// **With a ledger file, the ledger wins.** When the budget keeps a
    /// ledger (`ledger = "..."` under `[budget]`), the file already holds
    /// what earlier runtimes spent, so what is given here is left out and
    /// a warning is logged. The same holds with `spend_on`, where another
    /// runtime keeps the books. Nothing is ever counted twice.
    #[must_use]
    pub fn spend_carried(mut self, carried: crate::accounting::SpendCarried) -> Self {
        self.spend_carried = carried;
        self
    }

    /// Runs `callback` for every [`BudgetEvent`] the accountant broadcasts.
    ///
    /// The callback runs inside a small subscriber actor's message loop, so
    /// it must be cheap and must not block — log, increment a counter, send
    /// on a channel. Anything slower belongs in an actor of your own
    /// subscribed to [`BudgetEvent`] directly.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .budget_usd(5.00)
    ///     .on_budget_event(|event| eprintln!("budget: {event}"))
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_budget_event(
        mut self,
        callback: impl Fn(BudgetEvent) + Send + Sync + 'static,
    ) -> Self {
        self.budget_event_callback = Some(Arc::new(callback));
        self
    }

    /// Runs `callback` for every [`FailoverEvent`] broadcast on the broker.
    ///
    /// This is how an operator finds out that a provider tripped open, that a
    /// round was served by a fallback, or that a rate-limited provider
    /// quietly switched to a cheaper model. Same discipline as
    /// [`on_budget_event`](Self::on_budget_event): the callback runs inside a
    /// small subscriber actor's message loop, so it must be cheap and must
    /// not block.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .on_failover_event(|event| eprintln!("failover: {event}"))
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_failover_event(
        mut self,
        callback: impl Fn(FailoverEvent) + Send + Sync + 'static,
    ) -> Self {
        self.failover_event_callback = Some(Arc::new(callback));
        self
    }

    // =========================================================================
    // Telemetry
    // =========================================================================

    /// Exports traces and metrics over OTLP to `endpoint`.
    ///
    /// The one-liner form of [`telemetry`](Self::telemetry). `endpoint` is
    /// the collector's base HTTP address; the exporter appends `/v1/traces`
    /// and `/v1/metrics`.
    ///
    /// Replaces any `[telemetry]` section from a config file wholesale.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .telemetry_otlp("http://localhost:4318")
    ///     .launch()
    ///     .await?;
    /// ```
    #[cfg(feature = "otel")]
    #[must_use]
    pub fn telemetry_otlp(self, endpoint: impl Into<String>) -> Self {
        self.telemetry(crate::telemetry::Telemetry::otlp(endpoint))
    }

    /// Exports traces and metrics using the supplied [`Telemetry`] settings.
    ///
    /// Replaces any `[telemetry]` section from a config file wholesale,
    /// whether `.from_config()` was called before or after this — a
    /// half-merged telemetry config points at an endpoint nobody wrote.
    ///
    /// The endpoint and interval are validated at launch, so this stays
    /// infallible and every configuration error surfaces from one place.
    ///
    /// [`Telemetry`]: crate::telemetry::Telemetry
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::telemetry::Telemetry;
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .telemetry(
    ///         Telemetry::otlp("https://collector.example:4318")
    ///             .service_name("my-agent")
    ///             .metrics_interval_secs(15)
    ///             .header("authorization", "Bearer ..."),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[cfg(feature = "otel")]
    #[must_use]
    pub fn telemetry(mut self, telemetry: crate::telemetry::Telemetry) -> Self {
        self.telemetry = Some(TelemetrySetup::Otlp(Box::new(telemetry)));
        self
    }

    /// Emits into the OpenTelemetry providers already installed in this
    /// process instead of installing any.
    ///
    /// For applications that have already configured OpenTelemetry for
    /// themselves — an HTTP server, a job runner — and want this crate's
    /// spans and metrics to land in the same pipeline rather than in a
    /// second, competing one. Nothing is installed and no exporter is built,
    /// so the endpoint, service name, and interval all come from whatever the
    /// application set up.
    ///
    /// If no providers are installed, OpenTelemetry's globals are no-ops and
    /// this is simply telemetry that goes nowhere.
    ///
    /// # Lifecycle
    ///
    /// The application owns those providers, so
    /// [`shutdown`](ActonAI::shutdown) deliberately neither flushes nor shuts
    /// them down — doing either to a provider the rest of the application is
    /// still using would be worse than the batch it saved. Flush them
    /// yourself before exiting, or use
    /// [`telemetry_guard`](Self::telemetry_guard) to hand this runtime the
    /// lifecycle instead.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // The application installed its own providers earlier in main().
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .telemetry_from_globals()
    ///     .launch()
    ///     .await?;
    /// ```
    #[cfg(feature = "otel")]
    #[must_use]
    pub fn telemetry_from_globals(mut self) -> Self {
        self.telemetry = Some(TelemetrySetup::Globals);
        self
    }

    /// Emits into providers assembled with
    /// [`install_with_exporters`](crate::telemetry::install_with_exporters),
    /// and takes over their lifecycle.
    ///
    /// This is the escape hatch from OTLP: build the providers around any
    /// exporters you like — a different protocol, a file, an in-memory
    /// recorder — and hand the resulting guard over. Unlike
    /// [`telemetry_from_globals`](Self::telemetry_from_globals), this runtime
    /// now owns them, so [`shutdown`](ActonAI::shutdown) flushes and shuts
    /// them down after the actors stop, exactly as it does for OTLP.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::telemetry::{install_with_exporters, Telemetry};
    ///
    /// let config = Telemetry::otlp("http://unused:4318").to_config()?;
    /// let guard = install_with_exporters(&config, my_span_exporter, my_metric_exporter);
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .telemetry_guard(guard)
    ///     .launch()
    ///     .await?;
    /// ```
    #[cfg(feature = "otel")]
    #[must_use]
    pub fn telemetry_guard(mut self, guard: crate::telemetry::TelemetryGuard) -> Self {
        self.telemetry = Some(TelemetrySetup::Guard(Box::new(guard)));
        self
    }

    /// Listens for `acton-ai status`, `pause`, `resume`, and `drain` on a
    /// control socket.
    ///
    /// The socket goes at
    /// `$XDG_RUNTIME_DIR/acton-ai/<app-name>-<pid>.sock`, owner-only. The PID
    /// suffix keeps two processes for one user from colliding; use
    /// [`introspection_at`](Self::introspection_at) when something outside the
    /// process needs a predictable address, and
    /// [`ActonAI::introspection_socket`] to learn the resolved one from
    /// inside.
    ///
    /// Replaces any `[introspection]` section from a config file wholesale.
    ///
    /// ```rust,no_run
    /// # use acton_ai::prelude::*;
    /// # async fn run() -> Result<(), ActonAIError> {
    /// let ai = ActonAI::builder()
    ///     .app_name("my-agent")
    ///     .ollama("llama3.2")
    ///     .introspection()
    ///     .drain_on_sigterm()
    ///     .launch()
    ///     .await?;
    ///
    /// println!("status socket: {}", ai.introspection_socket().unwrap().display());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn introspection(mut self) -> Self {
        self.introspection = Some(crate::introspection::IntrospectionConfig::default());
        self
    }

    /// Installs the rules applied to every tool call before it runs.
    ///
    /// Covers built-ins, `#[tool]` functions and MCP tools uniformly, because
    /// the gate sits at the one point the prompt loop dispatches a call.
    /// Replaces any `[tool_policy]` section wholesale, whether this is called
    /// before or after `from_config()`.
    ///
    /// A refused call is not an error: the tool does not run, the reason goes
    /// back to the model as that call's result, and the turn continues.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::prelude::*;
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .tool_policy(
    ///         ToolPolicy::new()
    ///             .allow(["read_file", "mcp__fs__*"])
    ///             .deny(["bash"])
    ///             .cap_per_turn("mcp__fs__*", 5),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn tool_policy(mut self, policy: crate::policy::ToolPolicy) -> Self {
        self.tool_policy = Some(policy);
        self
    }

    /// Names what your system prompt says of tools, so that each request is
    /// sent only what is true of the tools it offers: a chat can run as an
    /// agent with a few of them.
    ///
    /// A system prompt that holds [`ToolPrompt::whole`] has that part fitted.
    /// Any other is sent as it is, but for
    /// [`DEFAULT_SYSTEM_PROMPT`](crate::conversation::DEFAULT_SYSTEM_PROMPT),
    /// which is fitted without this.
    ///
    /// [`ToolPrompt::whole`]: crate::conversation::ToolPrompt::whole
    #[must_use]
    pub fn tool_prompt(mut self, prompt: crate::conversation::ToolPrompt) -> Self {
        self.tool_prompt = Some(prompt);
        self
    }

    /// Runs `hook` before every tool call the rules already admitted.
    ///
    /// This is the human-in-the-loop seam: the hook may approve, approve a
    /// rewritten set of arguments, or refuse with a reason. It is awaited on
    /// the tool call's own task, so a hook that waits for a person holds the
    /// turn open — which is the point.
    ///
    /// A hook cannot be written in TOML, so this applies to whichever policy
    /// resolves, whether that came from the builder or a config file. Setting
    /// a hook with no other rules is a complete policy on its own.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .on_tool_approval(|invocation| async move {
    ///         if invocation.tool_name == "bash" {
    ///             ApprovalDecision::deny("shell access needs a human")
    ///         } else {
    ///             ApprovalDecision::Approve
    ///         }
    ///     })
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn on_tool_approval<H>(mut self, hook: H) -> Self
    where
        H: crate::policy::ApprovalHookFn + 'static,
    {
        self.tool_approval_hook = Some(Arc::new(hook));
        self
    }

    /// Keeps every built-in tool out of `folder`, wherever it lies and
    /// whether or not it exists yet: a credential store, say.
    ///
    /// The file tools refuse it by where a path really leads, so a link
    /// into it is refused too, and searches do not enter it. The sandboxed
    /// shell is given everything around it and not the folder itself; see
    /// [`shell_asked_each_time`](Self::shell_asked_each_time) for a system
    /// where the sandbox cannot do that.
    ///
    /// The folder of [`chatgpt`](Self::chatgpt) and of
    /// [`chatgpt_service`](Self::chatgpt_service) is kept out without
    /// asking, on every run, whichever provider the run uses. Tools that
    /// run outside the sandbox (an MCP server, a tool of your own) are not
    /// covered.
    ///
    /// This has a price where the workspace holds `folder`, such as a home
    /// folder: no tool can then create a file directly in the workspace.
    /// Use [`shield_from_tools`](Self::shield_from_tools) for a folder that
    /// is not worth that.
    #[must_use]
    pub fn keep_tools_out_of(mut self, folder: impl Into<PathBuf>) -> Self {
        self.kept_out.push(folder.into());
        self
    }

    /// Has the built-in file tools refuse `folder`, or a single file,
    /// wherever it lies and whether or not it exists yet. A shell command
    /// can still reach it.
    ///
    /// For what a tool should not change and costs little if it does, such
    /// as the folder of
    /// [`agreements::shared_file`](crate::agreements::shared_file). Choose
    /// [`keep_tools_out_of`](Self::keep_tools_out_of) for what a tool must
    /// not read, such as a credential.
    ///
    /// The two differ where the workspace is a folder that holds `folder`,
    /// such as a home folder:
    ///
    /// - `keep_tools_out_of` also closes `folder` to sandboxed commands, once
    ///   it exists. Then no command and no file tool can create, replace or
    ///   delete an entry directly in the workspace, or in the folders
    ///   between the two. Files that are there can still be changed. The
    ///   launch says so, and it fails where nothing can hold a command back.
    /// - `shield_from_tools` limits nothing else and never fails a launch. A
    ///   command the model runs there can write in `folder`, as it can in a
    ///   shell's start-up file.
    ///
    /// In a project's own folder the two are alike while the sandbox is on:
    /// it keeps commands inside the workspace. Tools that run outside the
    /// sandbox (an MCP server, a tool of your own) are not covered by
    /// either.
    #[must_use]
    pub fn shield_from_tools(mut self, folder: impl Into<PathBuf>) -> Self {
        self.shielded.push(folder.into());
        self
    }

    /// Has the built-in file tools leave `path` as it is, a file or a
    /// folder, whether or not it exists yet. They may read it, and a shell
    /// command can still change it where the sandbox lets it write.
    ///
    /// For what a person decides and a model may look at: a configuration.
    #[must_use]
    pub fn keep_tools_from_changing(mut self, path: impl Into<PathBuf>) -> Self {
        self.unwritable.push(path.into());
        self
    }

    /// Has the built-in tools read in `folder` too, and change nothing
    /// there: a second repository that the work in the
    /// [`workspace`](Self::workspace) depends on, say.
    ///
    /// `read_file`, `list_directory`, `glob` and `grep` take a whole path in
    /// it. `write_file` and `edit_file` refuse one, as they refuse every
    /// path outside the workspace. The sandbox lets a command read there and
    /// not write. Without the sandbox, or on a system where it can't hold a
    /// command back, only the question before each command keeps it from
    /// writing there.
    ///
    /// A folder inside the workspace is one the tools can change anyway.
    ///
    /// It opens nothing that is closed in the workspace: a file such as
    /// `.env`, a sign-in, the application's own files. The model isn't told
    /// of the folder, so say in the prompt where it is and what it holds.
    ///
    /// A folder that isn't there at the launch is left out.
    /// [`Safeguards::also_read`](crate::safe_defaults::Safeguards::also_read)
    /// names those that count.
    #[must_use]
    pub fn tools_also_read(mut self, folder: impl Into<PathBuf>) -> Self {
        self.also_read.push(folder.into());
        self
    }

    /// The host's word that a person is asked about every shell command,
    /// one at a time, with no way to approve the rest in advance.
    ///
    /// It matters in one case: a folder the tools are
    /// [kept out of](Self::keep_tools_out_of), such as a ChatGPT sign-in,
    /// lies inside the folder they work in, as in a session started in the
    /// home folder, and the sandbox is off or cannot confine a process on
    /// this system. A shell command can then read it, and a launch is
    /// refused unless this is set. A person reading each command is not a
    /// guarantee; the sandbox is. [`ActonAI::shell_needs_asking`] says
    /// whether the launch came to rely on it.
    #[must_use]
    pub const fn shell_asked_each_time(mut self, asked: bool) -> Self {
        self.shell_asked_each_time = asked;
        self
    }

    /// Records every tool invocation to a tamper-evident, hash-chained trail.
    ///
    /// Replaces any `[audit]` section wholesale. Off unless one of the two is
    /// present: no trail is written and no actor is spawned.
    ///
    /// Every invocation produces an entry, including refused and failed ones —
    /// a trail that recorded only successes would answer the wrong question.
    /// Arguments are redacted before they are written.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .audit(
    ///         AuditConfig::new("/var/log/acton-ai/audit.jsonl")
    ///             .with_user("acct:alice"),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn audit(mut self, config: crate::audit::AuditConfig) -> Self {
        self.audit = Some(config);
        self
    }

    /// Records every tool invocation to a trail at `path`, with the default
    /// redaction patterns.
    ///
    /// A one-liner for the common case; [`audit`](Self::audit) takes the full
    /// settings.
    #[must_use]
    pub fn audit_to(self, path: impl Into<std::path::PathBuf>) -> Self {
        self.audit(crate::audit::AuditConfig::new(path))
    }

    /// Checkpoints every turn into a database at the configured path, and
    /// applies the configured [`ResumePolicy`](crate::checkpoint::ResumePolicy)
    /// to interrupted turns found at launch.
    ///
    /// Replaces any `[checkpoint]` section wholesale, whether it is called
    /// before or after [`from_config`](Self::from_config).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::checkpoint::{CheckpointConfig, ResumePolicy};
    ///
    /// let ai = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .checkpoint(
    ///         CheckpointConfig::new("checkpoints.db").policy(ResumePolicy::ResumeOnRequest),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn checkpoint(mut self, config: crate::checkpoint::CheckpointConfig) -> Self {
        self.checkpoint = Some(config);
        self
    }

    /// Listens for control commands on a socket at `path`.
    ///
    /// As [`introspection`](Self::introspection), but at an address chosen by
    /// the caller — which is what a systemd unit or a deployment script needs,
    /// since neither can guess a PID.
    ///
    /// The path must be absolute; a relative one fails the launch, because a
    /// process that changes its working directory would otherwise leave its
    /// control socket somewhere no client can find it.
    #[must_use]
    pub fn introspection_at(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.introspection = Some(crate::introspection::IntrospectionConfig {
            socket_path: Some(path.into()),
            ..crate::introspection::IntrospectionConfig::default()
        });
        self
    }

    /// Starts a drain when the process receives `SIGTERM`.
    ///
    /// On the signal, the runtime stops admitting new turns and tells systemd
    /// it is `STOPPING=1`. Turns already running are not interrupted — that is
    /// the whole point, and it is what makes a rolling restart lose no work.
    ///
    /// This does **not** exit the process. Deciding when the process is done
    /// belongs to whoever owns `main`: they know what else is outstanding, and
    /// they are holding the turns this can only count. A typical `main` awaits
    /// its work and then calls [`ActonAI::shutdown`].
    ///
    /// A second `SIGTERM` does end it, at once and with exit code 143: whoever
    /// sends it does not want to wait for the turns. Listen for
    /// [`EndSignal::TerminateAgain`](crate::ending::EndSignal::TerminateAgain)
    /// to save something first and end the program yourself.
    ///
    /// Independent of [`introspection`](Self::introspection): a process can
    /// drain on `SIGTERM` without opening a socket, and vice versa. Unix only;
    /// elsewhere it is accepted and does nothing, because there is no
    /// `SIGTERM` to hear.
    #[must_use]
    pub fn drain_on_sigterm(mut self) -> Self {
        self.drain_on_sigterm = true;
        self
    }

    // =========================================================================
    // Time
    // =========================================================================

    /// Sets where the runtime reads the current time.
    ///
    /// The default is the wall clock. A
    /// [`TimeSource::driven`](crate::clock::TimeSource::driven) timeline stands
    /// still until it is moved — by
    /// [`replay_journal`](ActonAI::replay_journal), or by a test calling
    /// [`advance_to`](crate::clock::TimeSource::advance_to) — which is what
    /// lets a replay or a test decide what "now" is.
    ///
    /// Only calendar time is affected: timeouts, backoff, and circuit-breaker
    /// cooldowns measure durations on a monotonic clock regardless.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::clock::{EventTime, TimeSource};
    ///
    /// let time = TimeSource::driven(EventTime::parse_rfc3339("2026-01-01T00:00:00Z")?);
    /// let ai = ActonAI::builder()
    ///     .ollama("qwen2.5:7b")
    ///     .time_source(time.clone())
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn time_source(mut self, time: crate::clock::TimeSource) -> Self {
        self.time_source = Some(time);
        self
    }

    /// Has the providers measure their limits and their breakers by a clock
    /// that the test moves.
    #[cfg(test)]
    pub(crate) fn wait_clock(mut self, clock: &ManualClock) -> Self {
        self.wait_clock = crate::clock::WaitClock::by_hand(clock);
        self
    }

    /// Records every tick to an append-only journal at `path`.
    ///
    /// The file is created with owner-only permissions if absent. If it
    /// exists it is read and validated at launch, and the timeline continues
    /// from its last entry, so one journal holds one timeline across
    /// restarts. A journal that cannot be read fails the launch.
    ///
    /// A runtime that records a journal cannot also
    /// [replay](ActonAI::replay_journal) one.
    #[must_use]
    pub fn tick_journal(mut self, path: impl Into<PathBuf>) -> Self {
        self.tick_journal = Some(path.into());
        self
    }

    /// Runs `callback` for every tick the clock accepts, live or replayed.
    ///
    /// Ticks are delivered one at a time, in timeline order. The callback runs
    /// inside a small subscriber actor's message loop, so it must be cheap and
    /// must not block — send on a channel and do the work elsewhere.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let (sender, mut ticks) = tokio::sync::mpsc::unbounded_channel();
    /// let ai = ActonAI::builder()
    ///     .ollama("qwen2.5:7b")
    ///     .on_tick(move |tick| { let _ = sender.send(tick); })
    ///     .launch()
    ///     .await?;
    /// while let Some(tick) = ticks.recv().await {
    ///     // run whatever is due at tick.at
    /// }
    /// ```
    #[must_use]
    pub fn on_tick(
        mut self,
        callback: impl Fn(crate::clock::Ticked) + Send + Sync + 'static,
    ) -> Self {
        self.tick_callback = Some(Arc::new(callback));
        self
    }

    /// Starts an actor during launch, before the clock exists and before the
    /// introspection socket opens.
    ///
    /// An actor that subscribes to [`Ticked`](crate::clock::Ticked) here
    /// hears every tick the process ever records. One started after
    /// [`launch`](Self::launch) returns can miss a tick sent in between,
    /// because the socket is already answering by then.
    #[must_use]
    pub(crate) fn spawn_before_clock(
        mut self,
        spawn: impl for<'a> FnOnce(&'a mut ActorRuntime) -> futures::future::BoxFuture<'a, ()>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        self.early_actors.push(Box::new(spawn));
        self
    }

    /// Installs an explicit [`ContextWindow`].
    ///
    /// Wins over the per-provider and config-file cascade at
    /// [`launch`](Self::launch). Useful when the caller has a pre-built
    /// window with a custom [`TokenEstimator`](crate::memory::TokenEstimator).
    #[must_use]
    pub fn context_window(mut self, window: crate::memory::ContextWindow) -> Self {
        self.context_window_override = Some(window);
        self.context_window_disabled = false;
        self
    }

    /// Sets how long [`launch`](Self::launch) waits for a provider's server
    /// to say what its model takes. The default is 75 seconds, which is
    /// what a local server may need to load a large model the first time.
    ///
    /// A launch that stops waiting starts with the window it would have
    /// assumed for a model nothing is known about, and says so. A provider
    /// that names the window on each request, as Ollama does, is told that
    /// size, so the model is loaded with the window the history is trimmed
    /// to whatever its server settles afterwards. A wait is only spent on
    /// a provider whose window is not set; `context_window_tokens` skips it.
    #[must_use]
    pub fn model_wait(mut self, wait: Duration) -> Self {
        self.model_wait = Some(wait);
        self
    }

    /// Hands what the launch has to say to `reporter` in place of the log's
    /// warnings: that a provider's server is still loading the model, and
    /// anything about the context window the model ended up with.
    ///
    /// For an application that draws its own screen, such as a chat at a
    /// terminal, where a log line with a timestamp does not belong. The
    /// log keeps the same words at debug level. Without a reporter they
    /// are logged as warnings, which suits a batch run.
    ///
    /// The reporter is called from the task that runs
    /// [`launch`](Self::launch), so it should only print or hand the event
    /// on. See [`LaunchEvent`](crate::launch::LaunchEvent), and
    /// [`ActonAI::launch_notices`] to read the notices again later.
    ///
    /// ```rust,ignore
    /// let ai = ActonAI::builder()
    ///     .app_name("chat")
    ///     .from_config()?
    ///     .launch_reporter(|event| match event {
    ///         LaunchEvent::Waiting { text, .. }
    ///         | LaunchEvent::Notice { text, .. }
    ///         | LaunchEvent::McpNotice { text, .. } => eprintln!("{text}"),
    ///         _ => {}
    ///     })
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn launch_reporter(
        mut self,
        reporter: impl Fn(crate::launch::LaunchEvent) + Send + Sync + 'static,
    ) -> Self {
        self.launch_reporter = Some(Arc::new(reporter));
        self
    }

    /// Lets the launch go on without an MCP server or a skill path that
    /// fails, where it would otherwise end with the first error.
    ///
    /// For an application a person sits at: they are better off in a chat
    /// without one server's tools than in no chat. A batch run should fail
    /// instead, since its result would depend on what happened to be up.
    ///
    /// Left out are
    ///
    /// - an MCP server whose configuration is wrong, that can't connect or
    ///   list its tools, or that takes longer than 30 seconds. The servers
    ///   start side by side, so slow ones don't add up. A server left out is
    ///   not tried again until the next launch;
    /// - a skill path that is missing or can't be read.
    ///
    /// Tell the person: each comes to the
    /// [`launch_reporter`](Self::launch_reporter) as a
    /// [`LaunchEvent::McpServerFailed`](crate::launch::LaunchEvent::McpServerFailed)
    /// or [`LaunchEvent::SkillPathFailed`](crate::launch::LaunchEvent::SkillPathFailed),
    /// or to the log as a warning when there is none. Read them later from
    /// [`McpTools::failed`](crate::mcp::McpTools::failed) and
    /// [`SkillRegistry::skipped`](crate::skills::SkillRegistry::skipped).
    ///
    /// Everything else that goes wrong still fails the launch.
    #[must_use]
    pub fn start_without_what_failed(mut self) -> Self {
        self.without_what_failed = true;
        self
    }

    /// Disables automatic per-turn history truncation in
    /// [`Conversation`](crate::conversation::Conversation).
    ///
    /// Every turn will ship the full accumulated history — the pre-wiring
    /// behavior. Use for workloads where you've prepared the history yourself
    /// or are running against a provider with unbounded context.
    #[must_use]
    pub fn without_context_window(mut self) -> Self {
        self.context_window_disabled = true;
        self.context_window_override = None;
        self
    }

    /// Turns on auto-compaction inside the prompt loop.
    ///
    /// A turn that works through tools appends an assistant turn and every
    /// tool result on each round, and nothing else bounds that growth: the
    /// per-turn truncation a [`Conversation`](crate::conversation::Conversation)
    /// applies runs *between* turns, not inside one. With a policy in force,
    /// the loop sends the head of an over-budget history back to the same
    /// provider for summarization and splices the summary in where the elided
    /// messages were, instead of failing at the provider.
    ///
    /// With no call here and no `auto_compact` in TOML, compaction is on for
    /// each provider whose window size is known and large enough, and off
    /// for the rest; see [`ActonAI::compaction_for`]. This call turns it on for every provider
    /// with the policy given. Requires a context window — with
    /// [`without_context_window`](Self::without_context_window) there is no
    /// budget to compact against, and the policy is inert.
    ///
    /// ```rust,ignore
    /// use acton_ai::memory::CompactionConfig;
    ///
    /// let runtime = ActonAI::builder()
    ///     .ollama("qwen2.5:7b")
    ///     .compaction(CompactionConfig::default())
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn compaction(mut self, config: crate::memory::CompactionConfig) -> Self {
        self.compaction_override = Some(config);
        self.compaction_disabled = false;
        self
    }

    /// Whether the runtime's conversations keep each turn's tool calls and
    /// their results in their history. They do unless this, or
    /// `keep_tool_rounds = false` under `[context]`, says otherwise; one
    /// conversation can say for itself with
    /// [`ConversationBuilder::keep_tool_rounds`](crate::conversation::ConversationBuilder::keep_tool_rounds).
    #[must_use]
    pub fn keep_tool_rounds(mut self, keep: bool) -> Self {
        self.keep_tool_rounds = Some(keep);
        self
    }

    /// The most tokens the results of tool calls may take in a
    /// conversation's history. Unset, a quarter of the context window. See
    /// [`ConversationBuilder::tool_history_tokens`](crate::conversation::ConversationBuilder::tool_history_tokens).
    #[must_use]
    pub fn tool_history_tokens(mut self, tokens: usize) -> Self {
        self.tool_history_tokens = Some(tokens);
        self
    }

    /// Refuses auto-compaction: the default for providers whose window size
    /// is known, and an `auto_compact = true` under `[context]` in TOML.
    /// `auto_compact = false` does the same from the config file.
    #[must_use]
    pub fn without_compaction(mut self) -> Self {
        self.compaction_disabled = true;
        self.compaction_override = None;
        self
    }

    /// Loads provider configurations from a config file.
    ///
    /// This searches for configuration in the following order:
    /// 1. `./acton-ai.toml` (project-local)
    /// 2. `~/.config/acton-ai/config.toml` (XDG config)
    ///
    /// If no config file is found, this is a no-op (returns Ok).
    /// Providers loaded from config are merged with any already registered.
    ///
    /// # Errors
    ///
    /// Returns an error if a config file exists but cannot be parsed.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .from_config()?
    ///     .launch()
    ///     .await?;
    /// ```
    pub fn from_config(self) -> Result<Self, ActonAIError> {
        let config = config::load()?;
        self.apply_config(config)
    }

    /// Loads provider configurations from a specific file path.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or parsed.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .from_config_file("/etc/acton-ai/config.toml")?
    ///     .launch()
    ///     .await?;
    /// ```
    pub fn from_config_file(self, path: impl AsRef<Path>) -> Result<Self, ActonAIError> {
        let config = config::from_path(path.as_ref())?;
        Ok(self.apply_config(config)?.config_file(path.as_ref()))
    }

    /// Leaves each provider on the effort and temperature it was started
    /// with, whatever the configuration says later. For a program that
    /// lays its own over them.
    #[must_use]
    pub(crate) fn sampling_stays(mut self) -> Self {
        self.sampling_stays = true;
        self
    }

    /// Whether a hook or a desk of the application's rules on tool calls.
    pub(crate) fn rules_on_calls(&self) -> bool {
        self.tool_approval_hook.is_some() || self.safe_approval.is_some()
    }

    /// Has no other provider and no other model stand in for the one that is
    /// asked, whatever a configuration or an application says. For a program
    /// that told its person whom it asks.
    #[must_use]
    pub(crate) fn no_stand_ins(mut self) -> Self {
        self.no_stand_ins = true;
        self
    }

    /// Names the file the applied configuration was read from.
    ///
    /// For a program that loads the file itself and hands the result to
    /// [`apply_config`](Self::apply_config): the runtime's
    /// [`settings`](ActonAI::settings) then say which file is in use.
    /// [`from_config_file`](Self::from_config_file) does this by itself.
    #[must_use]
    pub fn config_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.config_kept.file = Some(path.into());
        self
    }

    /// Says that the file named with [`config_file`](Self::config_file) or
    /// [`from_config_file`](Self::from_config_file) belongs to somebody
    /// else, and is only read.
    ///
    /// For a program that starts on another program's configuration. The
    /// runtime lists its values as the file's, knows what the next start
    /// has, and [follows](Self::follow_config_file) its edits, but never
    /// writes to it: a setting can be changed for this run only, unless
    /// [`save_settings_to`](Self::save_settings_to) names another file.
    /// That other file is then the one the next start is taken to read.
    #[must_use]
    pub fn config_file_is_only_read(mut self) -> Self {
        self.config_kept.file_is_only_read = true;
        self
    }

    /// Names the file a saved change to a setting is written to, when that
    /// is not the file the configuration was read from.
    ///
    /// For a program that starts with no file and wants the first saved
    /// setting to create one. Without this, a saved change goes to the
    /// file named with [`config_file`](Self::config_file), and a runtime
    /// with neither can change settings for the run only.
    #[must_use]
    pub fn save_settings_to(mut self, path: impl Into<PathBuf>) -> Self {
        self.config_kept.save_to = Some(path.into());
        self
    }

    /// Keeps the locks and the agreements about configuration files in
    /// `folder`, made when it is first needed, instead of in the person's
    /// own data and configuration folders.
    ///
    /// A saved change to a setting takes a lock there, one small file for
    /// each configuration file ever changed, and notes that the person
    /// stands behind a file they changed themselves. The locks are not
    /// removed: another process may be waiting on one.
    ///
    /// Two programs that change the same configuration file must use the
    /// same folder. With two folders each holds a lock that the other never
    /// looks at, and one save can undo the other. So name one only when
    /// this program alone changes its file: in a test, or for an
    /// application with a configuration of its own.
    ///
    /// The model's file tools are kept out of `folder`, as
    /// [`shield_from_tools`](Self::shield_from_tools) does. The answers a
    /// person gave about instruction files are not kept here: whoever
    /// starts [`Agreements`](crate::agreements::Agreements) says where
    /// those go.
    #[must_use]
    pub fn config_records_in(mut self, folder: impl Into<PathBuf>) -> Self {
        let folder = folder.into();
        // The process can change its folder.
        let folder = std::path::absolute(&folder).unwrap_or(folder);
        self.config_kept.records = Some(crate::config::records::ConfigRecords::kept_in(&folder));
        self.shield_from_tools(folder)
    }

    /// Whether the runtime follows edits made to its configuration file
    /// while it runs. It does by default, for the file named with
    /// [`from_config_file`](Self::from_config_file),
    /// [`config_file`](Self::config_file) or
    /// [`save_settings_to`](Self::save_settings_to).
    ///
    /// The file is looked at every two seconds. Spend caps, prices,
    /// context windows, the summaries policy, round limits, reasoning
    /// effort, temperature and a stricter approval mode count within a few
    /// seconds of the edit. An edit that loosens something, such as a
    /// higher cap, is never taken this way. Everything else counts from the
    /// next start. [`ConfigReloaded`](crate::config::ConfigReloaded) and
    /// [`ConfigFileInvalid`](crate::config::ConfigFileInvalid) are
    /// broadcast about it.
    ///
    /// Pass `false` for a run that has to stay what it was started as, such
    /// as an evaluation. A runtime on a
    /// [driven time source](crate::clock::TimeSource::driven) follows its
    /// file only when this is `true`.
    #[must_use]
    pub fn follow_config_file(mut self, follow: bool) -> Self {
        self.follow_config_file = Some(follow);
        self
    }

    /// On a time source the program drives, nothing happens that it did not
    /// ask for.
    fn follows_config_file(&self) -> bool {
        let driven = self
            .time_source
            .as_ref()
            .is_some_and(crate::clock::TimeSource::is_driven);
        self.follow_config_file.unwrap_or(!driven)
    }

    /// Attempts to load from config file, ignoring errors if no config exists.
    ///
    /// This is useful when config files are optional. Parse errors are still
    /// returned as Err.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .try_from_config()?  // OK if no config file
    ///     .ollama("qwen2.5:7b")  // Fallback provider
    ///     .launch()
    ///     .await?;
    /// ```
    pub fn try_from_config(self) -> Result<Self, ActonAIError> {
        self.from_config()
    }

    /// Applies an [`ActonAIConfig`] to this builder.
    ///
    /// This is useful when you've already loaded the configuration and want
    /// to apply it to the builder without going through file loading again.
    pub fn apply_config(mut self, config: ActonAIConfig) -> Result<Self, ActonAIError> {
        // Kept for the runtime's configuration keeper before the sections
        // below take the configuration apart. The file's name, if one was
        // given, stays.
        let kept = std::mem::take(&mut self.config_kept);
        self.config_kept = crate::config::keeper::Kept {
            save_to: kept.save_to,
            file_is_only_read: kept.file_is_only_read,
            records: kept.records,
            ..crate::config::keeper::Kept::of(&config, kept.file)
        };
        // A further model of a provider is a provider of its own from here
        // on. Which entry it belongs to is kept beside it.
        config.check_models()?;
        for (name, effort) in config.efforts_left_out() {
            tracing::warn!(
                provider = %name,
                %effort,
                "the model does not take the reasoning effort of its provider, so none is sent"
            );
        }
        self.services.extend(config.services());
        let config = config.expanded();

        // Convert and add each provider
        for (name, provider_config) in config.providers {
            if let Some(tokens) = provider_config.context_window_tokens {
                self.context_window_per_provider
                    .insert(name.clone(), tokens);
            }
            // Dollars become integer micro-USD here, once, at the config
            // boundary — every figure computed downstream is integer.
            if let Some(ref pricing) = provider_config.pricing {
                self.pricing
                    .insert(name.clone(), pricing.to_model_pricing());
            }
            let runtime_config = provider_config.to_provider_config();
            self.providers.insert(name, runtime_config);
        }

        // Set default provider if specified and we don't have one
        if self.default_provider_name.is_none() {
            self.default_provider_name = config.default_provider;
        }

        // Apply sandbox configuration if present and no programmatic sandbox was set
        if let Some(sandbox_config) = config.sandbox {
            self = self.apply_sandbox_file_config(&sandbox_config);
        }

        // Apply [defaults] block — only if the builder hasn't been given an
        // explicit override already. Builder > config, constant is the floor.
        if let Some(defaults) = config.defaults {
            if self.default_max_tool_rounds.is_none() {
                self.default_max_tool_rounds = defaults.max_tool_rounds;
                self.tool_rounds_from_file = defaults.max_tool_rounds.is_some();
            }
            if self.default_max_repeated_rounds.is_none() {
                self.default_max_repeated_rounds = defaults.max_repeated_rounds;
                self.repeated_rounds_from_file = defaults.max_repeated_rounds.is_some();
            }
            if self.default_date_in_prompt.is_none() {
                self.default_date_in_prompt = defaults.date_in_prompt;
            }
            if self.usage_tracking.is_none() {
                self.usage_tracking = defaults.usage_tracking;
            }
            if self.default_tool_timeout.is_none() {
                self.default_tool_timeout = defaults.tool_timeout_secs.map(Duration::from_secs);
            }
        }

        // Merge `[skills] paths` onto whatever was staged programmatically so
        // CLI flags and config union (matching how providers are merged
        // above). Builder-stage paths come first; config-stage paths append.
        if let Some(skills_cfg) = config.skills {
            self.skill_paths.extend(skills_cfg.paths);
            self.no_skill_folders |= skills_cfg.folders == Some(false);
        }

        // Stash `[budget]` rather than converting it here: a `.budget(..)`
        // call may still be coming, and it replaces this section wholesale.
        if let Some(budget) = config.budget {
            self.budget_file = Some(budget);
        }

        // Same reasoning for `[telemetry]`, and additionally: stashing it
        // unconditionally is what lets a build without the `otel` feature
        // notice the section at launch and say so, rather than drop it.
        if let Some(telemetry) = config.telemetry {
            self.telemetry_file = Some(telemetry);
        }

        // And again for `[introspection]`: stashed unconditionally so a build
        // without the `ipc` feature notices the section at launch and says so.
        if let Some(introspection) = config.introspection {
            self.introspection_file = Some(introspection);
        }

        // `[tool_policy]` and `[audit]` follow the same rule: stashed, not
        // resolved. Resolution happens at launch so `.tool_policy(..)` wins
        // regardless of whether it was called before or after `from_config`.
        if let Some(tool_policy) = config.tool_policy {
            self.tool_policy_file = Some(tool_policy);
        }

        if let Some(audit) = config.audit {
            self.audit_file = Some(audit);
        }

        if let Some(checkpoint) = config.checkpoint {
            self.checkpoint_file = Some(checkpoint);
        }

        if let Some(web_search) = config.web_search {
            self.web_search_file = Some(web_search);
        }

        // Stash `[context]` settings — resolved at launch after the default
        // provider is known so per-provider overrides can win.
        if let Some(context_cfg) = config.context {
            self.context_config = Some(context_cfg);
        }

        // Merge `[mcp_servers.*]`. A builder entry with the same name wins:
        // an explicit `with_mcp_server` call is a deliberate override of what
        // the file says, not a duplicate of it.
        for (name, server) in config.mcp_servers {
            self.mcp_servers.entry(name).or_insert(server);
        }

        Ok(self)
    }

    /// Registers an external MCP server whose tools become available to every
    /// prompt.
    ///
    /// Repeatable; the name is the `{server}` segment in the tool names the
    /// LLM sees (`mcp__{server}__{tool}`). Calling this with a name that also
    /// appears in `[mcp_servers.*]` overrides the file entry.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_mcp_server(
    ///         "filesystem",
    ///         McpServerConfig::stdio("npx")
    ///             .with_args(["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]),
    ///     )
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_mcp_server(
        mut self,
        name: impl Into<String>,
        config: crate::config::McpServerConfig,
    ) -> Self {
        self.mcp_servers.insert(name.into(), config);
        self
    }

    /// Receive SEP-3415 events, replay gaps, and errors from all configured
    /// MCP subscriptions, including updates received during launch.
    ///
    /// The listener runs on an actor. Keep callbacks short and nonblocking.
    /// Treat occurrence data as untrusted input. Nothing is added to a prompt
    /// or executed automatically. Each call replaces the previous callback.
    #[must_use]
    pub fn on_mcp_event<F>(mut self, callback: F) -> Self
    where
        F: Fn(crate::mcp::McpEvent) + Send + Sync + 'static,
    {
        self.mcp_event_callback = Some(Arc::new(callback));
        self
    }

    /// Applies sandbox configuration from file to this builder.
    ///
    /// Only applies if no programmatic sandbox mode is already configured.
    fn apply_sandbox_file_config(mut self, config: &SandboxFileConfig) -> Self {
        // Only apply file config if no sandbox mode has been explicitly set,
        // and the section does not switch the sandbox off.
        if matches!(self.sandbox_mode, SandboxMode::None) && config.is_enabled() {
            self.sandbox_mode = SandboxMode::Process(Box::new(config.to_process_config()));
        }
        self
    }

    // =========================================================================
    // Single-Provider API (backwards compatible)
    // =========================================================================

    /// Configures for Ollama with the specified model.
    ///
    /// This registers the provider as "default". For multi-provider setups,
    /// use [`provider_named`](Self::provider_named) instead.
    ///
    /// Ollama runs locally and doesn't require an API key.
    ///
    /// The runtime speaks Ollama's own API, and loads the model with a
    /// context window an agent can work in: up to 16,384 tokens where the
    /// server would give 4,096. See
    /// [`ProviderConfig::ollama`](crate::llm::ProviderConfig::ollama).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("llama3.2")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn ollama(self, model: impl Into<String>) -> Self {
        self.provider_named(DEFAULT_PROVIDER_NAME, ProviderConfig::ollama(model))
    }

    /// Configures for Ollama with a custom URL and model.
    ///
    /// Use this when Ollama is running on a non-default address.
    /// Registers as "default" provider.
    ///
    /// The address is the server's, with no path. One that ends in `/v1`,
    /// as earlier releases wanted it, names the same server. For a server
    /// that is not Ollama, use
    /// [`ProviderConfig::openai_compatible`](crate::llm::ProviderConfig::openai_compatible).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama_at("http://192.168.1.100:11434", "llama3.2")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn ollama_at(self, base_url: impl Into<String>, model: impl Into<String>) -> Self {
        self.provider_named(
            DEFAULT_PROVIDER_NAME,
            ProviderConfig::ollama(model).with_base_url(base_url),
        )
    }

    /// Configures for Anthropic Claude with the specified API key.
    ///
    /// Uses the default Claude model. Registers as "default" provider.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .anthropic("sk-ant-...")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn anthropic(self, api_key: impl Into<String>) -> Self {
        self.provider_named(DEFAULT_PROVIDER_NAME, ProviderConfig::anthropic(api_key))
    }

    /// Configures for Anthropic Claude with a specific model.
    ///
    /// Registers as "default" provider.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .anthropic_model("sk-ant-...", "claude-3-haiku-20240307")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn anthropic_model(self, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        self.provider_named(
            DEFAULT_PROVIDER_NAME,
            ProviderConfig::anthropic(api_key).with_model(model),
        )
    }

    /// Configures for OpenAI with the specified API key.
    ///
    /// Uses the default GPT model. Registers as "default" provider.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .openai("sk-...")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn openai(self, api_key: impl Into<String>) -> Self {
        self.provider_named(DEFAULT_PROVIDER_NAME, ProviderConfig::openai(api_key))
    }

    /// Configures for OpenAI with a specific model.
    ///
    /// Registers as "default" provider.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .openai_model("sk-...", "gpt-4-turbo")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn openai_model(self, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        self.provider_named(
            DEFAULT_PROVIDER_NAME,
            ProviderConfig::openai(api_key).with_model(model),
        )
    }

    /// Sets a custom provider configuration.
    ///
    /// Use this for advanced configuration or custom OpenAI-compatible providers.
    /// Registers as "default" provider.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let config = ProviderConfig::openai_compatible("http://localhost:8080/v1", "my-model")
    ///     .with_timeout(Duration::from_secs(60));
    ///
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .provider(config)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn provider(self, config: ProviderConfig) -> Self {
        self.provider_named(DEFAULT_PROVIDER_NAME, config)
    }

    /// Enables all built-in tools with automatic enabling on each prompt.
    ///
    /// Built-in tools include:
    /// - `read_file`: Read file contents with line numbers
    /// - `write_file`: Write content to files
    /// - `edit_file`: Make targeted string replacements
    /// - `list_directory`: List directory contents
    /// - `glob`: Find files matching glob patterns
    /// - `grep`: Search file contents with regex
    /// - `bash`: Execute shell commands
    /// - `calculate`: Evaluate mathematical expressions
    /// - `web_fetch`: Fetch content from URLs
    /// - `web_search`: Search the web for titles, addresses and excerpts
    /// - `latest_release`: The latest release of a project on GitHub
    /// - `get_context_remaining`: Report the conversation's context-window budget
    ///
    /// When using this method, builtins are automatically enabled on every prompt
    /// created via [`prompt()`](ActonAI::prompt), [`continue_with()`](ActonAI::continue_with),
    /// or [`conversation()`](ActonAI::conversation). You don't need to call
    /// [`use_builtins()`](crate::prompt::PromptBuilder::use_builtins) on each prompt.
    ///
    /// Use [`manual_builtins()`](Self::manual_builtins) after this to opt out of
    /// auto-enabling while still having builtins available.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtins()
    ///     .launch()
    ///     .await?;
    ///
    /// // Builtins are automatically available - no need for .use_builtins()
    /// runtime
    ///     .prompt("List files in the current directory")
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_builtins(mut self) -> Self {
        self.builtins = BuiltinToolsConfig::All;
        self.auto_builtins = true;
        self
    }

    /// Disables auto-enabling of builtins on each prompt.
    ///
    /// When called after [`with_builtins()`](Self::with_builtins) or
    /// [`with_builtin_tools()`](Self::with_builtin_tools), this opts out of
    /// automatically adding builtins to each prompt. You'll need to manually
    /// call [`use_builtins()`](crate::prompt::PromptBuilder::use_builtins) on
    /// prompts where you want builtins available.
    ///
    /// This is useful when you only want builtins on specific prompts rather
    /// than all prompts.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtins()
    ///     .manual_builtins()  // Opt out of auto-enable
    ///     .launch()
    ///     .await?;
    ///
    /// // Must explicitly enable builtins
    /// runtime
    ///     .prompt("List files")
    ///     .use_builtins()  // Now required
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn manual_builtins(mut self) -> Self {
        self.auto_builtins = false;
        self
    }

    /// Enables specific built-in tools by name with automatic enabling on each prompt.
    ///
    /// See [`with_builtins`](Self::with_builtins) for the list of available tools.
    ///
    /// Like `with_builtins()`, this automatically enables the selected tools on every
    /// prompt. Use [`manual_builtins()`](Self::manual_builtins) to opt out.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtin_tools(&["read_file", "write_file", "glob"])
    ///     .launch()
    ///     .await?;
    ///
    /// // Selected tools are automatically available
    /// runtime
    ///     .prompt("Read the README")
    ///     .collect()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_builtin_tools(mut self, tools: &[&str]) -> Self {
        self.builtins =
            BuiltinToolsConfig::Select(tools.iter().map(|s| (*s).to_string()).collect());
        self.auto_builtins = true;
        self
    }

    /// Registers a custom tool once, for every prompt and conversation this
    /// runtime produces.
    ///
    /// This exists for embedders — an agent daemon installing something like
    /// an `apply_patch` tool — that need a tool available everywhere without
    /// re-registering it on each [`PromptBuilder`] via
    /// [`with_tool`](crate::prompt::PromptBuilder::with_tool). The tool is
    /// injected alongside the built-ins, skill tools, and MCP tools, and runs
    /// through the same policy gate and audit trail they do.
    ///
    /// Names are validated at [`launch`](Self::launch): a custom tool that
    /// collides with an enabled built-in, a skill tool, an MCP tool, a name
    /// the prompt loop reserves for itself
    /// ([`STRUCTURED_OUTPUT_TOOL`](crate::extract::STRUCTURED_OUTPUT_TOOL),
    /// [`EXIT_CONVERSATION_TOOL`](crate::conversation::EXIT_CONVERSATION_TOOL)),
    /// or another custom tool fails the launch rather than silently
    /// shadowing anything.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-daemon")
    ///     .anthropic_from_env()
    ///     .with_tool(apply_patch_definition(), |args| async move {
    ///         apply_patch(args).await
    ///     })
    ///     .launch()
    ///     .await?;
    ///
    /// // Available on every prompt, no per-call wiring:
    /// runtime.prompt("fix the failing test").collect().await?;
    /// ```
    #[must_use]
    pub fn with_tool<F, Fut>(mut self, definition: ToolDefinition, executor: F) -> Self
    where
        F: Fn(serde_json::Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<serde_json::Value, crate::tools::ToolError>>
            + Send
            + 'static,
    {
        self.custom_tools
            .push(crate::prompt::SharedToolSpec::from_closure(
                definition, executor,
            ));
        self
    }

    /// Registers a custom tool backed by a
    /// [`ToolExecutorTrait`](crate::tools::ToolExecutorTrait) executor, for
    /// every prompt and conversation this runtime produces.
    ///
    /// This is [`with_tool`](Self::with_tool) for callers whose tool is an
    /// executor *object* rather than a closure — the shape a reusable tool
    /// library exports. The executor's
    /// [`validate_args`](crate::tools::ToolExecutorTrait::validate_args) runs
    /// before every execution, and the same launch-time name validation and
    /// policy/audit coverage as [`with_tool`](Self::with_tool) apply.
    #[must_use]
    pub fn with_tool_executor<E>(mut self, definition: ToolDefinition, executor: E) -> Self
    where
        E: crate::tools::ToolExecutorTrait + 'static,
    {
        self.custom_tools
            .push(crate::prompt::SharedToolSpec::from_executor(
                definition,
                Arc::new(Box::new(executor) as crate::tools::BoxedToolExecutor),
            ));
        self
    }

    /// Registers a value implementing the [`Tool`](crate::tools::Tool) trait
    /// — typically generated by the `#[tool]` attribute macro — for every
    /// prompt and conversation this runtime produces.
    ///
    /// This is the runtime-wide counterpart of
    /// [`PromptBuilder::add_tool`](crate::prompt::PromptBuilder::add_tool),
    /// for embedders that define tools with `#[tool]` and want them installed
    /// once at build time. The same launch-time name validation and
    /// policy/audit coverage as [`with_tool`](Self::with_tool) apply.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// /// Adds two numbers.
    /// #[tool]
    /// async fn add(a: i64, b: i64) -> Result<serde_json::Value, ToolError> {
    ///     Ok(serde_json::json!({ "sum": a + b }))
    /// }
    ///
    /// let runtime = ActonAI::builder()
    ///     .anthropic_from_env()
    ///     .add_tool(Add)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn add_tool<T>(mut self, tool: T) -> Self
    where
        T: crate::tools::Tool,
    {
        self.custom_tools
            .push(crate::prompt::SharedToolSpec::from_tool_impl(tool));
        self
    }

    /// Stages skill paths to be loaded into a shared
    /// [`SkillRegistry`](crate::skills::SkillRegistry) at launch.
    ///
    /// Each path may be a directory (scanned recursively for `.md` files) or
    /// a single skill file. Calling this replaces any previously-staged
    /// paths; use [`with_skill_path`](Self::with_skill_path) to append one at
    /// a time.
    ///
    /// Once loaded, the registry is shared across every prompt produced by
    /// [`prompt()`](ActonAI::prompt), [`continue_with()`](ActonAI::continue_with),
    /// and [`conversation()`](ActonAI::conversation): each call auto-registers
    /// `list_skills` and `activate_skill` tools without per-call wiring.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use std::path::PathBuf;
    ///
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_skill_paths(&[PathBuf::from("./skills")])
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_skill_paths(mut self, paths: &[PathBuf]) -> Self {
        self.skill_paths = paths.to_vec();
        self
    }

    /// Reads skills from the folders where a person and a project keep them
    /// by custom, besides the staged paths. Off unless called: what a run
    /// does should not depend on whose machine it is on. A person's
    /// `[skills] folders = false` wins over this.
    ///
    /// A project's skills wait for the person's word. See
    /// [`SkillFolders`](crate::skills::SkillFolders).
    ///
    /// The built-in file tools may read the person's own skills and not
    /// change them, because every later chat reads them: see
    /// [`keep_tools_from_changing`](Self::keep_tools_from_changing). In a
    /// workspace inside the folder of one skill they may change that one.
    #[must_use]
    pub fn skill_folders(mut self, folders: crate::skills::SkillFolders) -> Self {
        self.skill_folders = Some(folders);
        self
    }

    /// Appends a single skill path to the set staged by
    /// [`with_skill_paths`](Self::with_skill_paths).
    #[must_use]
    pub fn with_skill_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.skill_paths.push(path.into());
        self
    }

    /// Enables the portable [`ProcessSandbox`](crate::tools::sandbox::ProcessSandbox)
    /// for sandboxed tool execution.
    ///
    /// Each sandboxed tool call re-execs the current binary as a child
    /// process, applies rlimits, and on Linux kernels supporting landlock +
    /// seccomp (5.13+) installs best-effort filesystem and syscall filters
    /// before running the tool. The parent enforces a wall-clock timeout
    /// and kills the child's process group on overrun.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_process_sandbox()
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_process_sandbox(mut self) -> Self {
        self.sandbox_mode = SandboxMode::Process(Box::default());
        self
    }

    /// Whether a sandbox has been set on this builder.
    #[must_use]
    pub(crate) fn has_sandbox(&self) -> bool {
        !matches!(self.sandbox_mode, SandboxMode::None)
    }

    /// Enables the [`ProcessSandbox`](crate::tools::sandbox::ProcessSandbox)
    /// with a custom configuration.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use acton_ai::tools::sandbox::{HardeningMode, ProcessSandboxConfig};
    /// use std::time::Duration;
    ///
    /// let cfg = ProcessSandboxConfig::new()
    ///     .with_timeout(Duration::from_secs(60))
    ///     .with_hardening(HardeningMode::Enforce);
    ///
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_process_sandbox_config(cfg)
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn with_process_sandbox_config(mut self, config: ProcessSandboxConfig) -> Self {
        self.sandbox_mode = SandboxMode::Process(Box::new(config));
        self
    }

    /// Confines every filesystem built-in to one directory.
    ///
    /// With a workspace set, `read_file`, `write_file`, `edit_file`,
    /// `list_directory`, `glob`, `grep` and `bash` may touch that directory
    /// and nothing else: not the process working directory, not the system
    /// temp directory. Shell commands start there, and when a process
    /// sandbox is configured the sandbox child runs there too, so files a
    /// command creates land in the workspace instead of a throwaway
    /// directory, and on Linux the kernel refuses writes outside it.
    ///
    /// This is the single-workspace form of
    /// [`PromptBuilder::use_builtins_in`](crate::prompt::PromptBuilder::use_builtins_in).
    /// A host serving several workspaces from one runtime keeps scoping each
    /// prompt instead.
    ///
    /// The path is resolved when the runtime launches, which fails if it is
    /// not an existing directory.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("qwen2.5:7b")
    ///     .with_builtins()
    ///     .with_process_sandbox()
    ///     .workspace("/srv/checkouts/project")
    ///     .launch()
    ///     .await?;
    /// ```
    #[must_use]
    pub fn workspace(mut self, root: impl Into<PathBuf>) -> Self {
        self.workspace = Some(root.into());
        self
    }

    /// Launches the ActonAI runtime with the configured settings.
    ///
    /// This spawns the actor runtime and LLM providers.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - No provider is configured
    /// - Default provider is specified but doesn't exist
    /// - Multiple providers exist but no default is specified
    /// - The runtime fails to launch
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let runtime = ActonAI::builder()
    ///     .app_name("my-app")
    ///     .ollama("llama3.2")
    ///     .launch()
    ///     .await?;
    /// ```
    pub async fn launch(self) -> Result<ActonAI, ActonAIError> {
        crate::heap::on_heap(|| self.launching()).await
    }

    async fn launching(mut self) -> Result<ActonAI, ActonAIError> {
        if self.no_stand_ins {
            for provider in self.providers.values_mut() {
                provider.failover.clear();
                provider.fallback_model = None;
            }
        }
        let mut starting = None;
        let result = self.launch_inner(&mut starting).await;
        // A later failure (for example a tool name collision) must also
        // unsubscribe already running webhooks and stop stdio children.
        if result.is_err() {
            if let Some((_host, mut runtime)) = starting {
                let _ = runtime.shutdown_all().await;
            }
        }
        result
    }

    async fn launch_inner(
        mut self,
        starting: &mut Option<(ActorHost, ActorRuntime)>,
    ) -> Result<ActonAI, ActonAIError> {
        // Validate we have at least one provider
        if self.providers.is_empty() {
            return Err(ActonAIError::configuration_with(
                crate::remedy::NO_PROVIDER,
                "no LLM provider configured",
                Advice {
                    in_file: Some(
                        "Add a [providers.NAME] section to the configuration file".to_string(),
                    ),
                    in_code: Some(
                        "Use ollama(), anthropic(), openai(), provider(), provider_named(), or \
 from_config()"
                            .to_string(),
                    ),
                },
            ));
        }

        // Requests to Anthropic write to its cache, and a write costs more
        // than plain input. Rates given without one would show less than
        // was spent, and let a cap be passed.
        for (name, config) in &self.providers {
            if matches!(config.provider_type, crate::llm::ProviderType::Anthropic) {
                if let Some(rates) = self.pricing.get(name).copied() {
                    self.pricing
                        .insert(name.clone(), rates.or_anthropic_cache_rates());
                }
            }
        }

        // Before anything below is settled from this runtime's own sections.
        let taken = match self.beside.take() {
            Some(other) => self.take_from(&other).await?,
            None => beside::Taken::default(),
        };

        // Determine the default provider name.
        let default_provider_name = self.resolve_default_provider_name()?;
        // What is known about each provider's window before its server is
        // asked, captured for the same reason.
        let window_seeds: HashMap<String, WindowSeed> = self
            .providers
            .iter()
            .map(|(name, config)| (name.clone(), WindowSeed::of(config)))
            .collect();

        // Budgets are settled before anything is spawned. Every failure here
        // is a cap that would not have held, and discovering that after the
        // first request is discovering it too late.
        let shared_spend = self.shared_spend.take();
        let (budget, budget_ledger) = match &shared_spend {
            // The books are another runtime's, and so is the cap.
            Some(shared) => (shared.budget.clone(), None),
            None => (self.resolve_budget()?, self.resolve_budget_ledger()),
        };
        // The caps follow the configuration while the runtime runs, a
        // first one too: the accountant replaces them when the keeper
        // holds another `[budget]`. Caps the program set on the builder
        // are not the configuration's. Those of another runtime are where
        // this one goes by its settings.
        let shared_prices = (shared_spend.as_ref()).and_then(|shared| shared.own_prices.clone());
        let caps_follow_config = match &shared_spend {
            Some(_) => shared_prices.is_some(),
            None => self.budget.is_none() && self.usage_tracking.unwrap_or(true),
        };
        self.config_kept.caps_live = caps_follow_config;
        // A price in the configuration that goes down makes the same use
        // count for less against a cap of the program's too, if not in
        // this run then from the next start.
        if let Some(caps) = budget.as_ref().filter(|_| !caps_follow_config) {
            self.config_kept.capped_by_program = self
                .providers
                .keys()
                .filter(|name| {
                    caps.total_microusd().is_some() || caps.dollar_caps_on(name).next().is_some()
                })
                .cloned()
                .collect();
        }
        // The prices follow it where the caps do, except the ones the
        // program gave.
        let own_prices = shared_prices.unwrap_or_else(|| {
            crate::accounting::prices::of_program(
                &self.pricing,
                &self.config_kept.shown.clone().expanded(),
                self.providers.keys(),
            )
        });
        // A cap in dollars that is set later is refused over a provider
        // that neither the program nor the configuration has a price for.
        self.config_kept.providers = self
            .providers
            .keys()
            .map(|name| (name.clone(), own_prices.get(name).is_some()))
            .collect();
        self.config_kept.on_sign_in = self.on_sign_in();
        let own_prices = caps_follow_config.then_some(own_prices);
        let asks_before_requests = budget.is_some()
            || caps_follow_config
            || shared_spend
                .as_ref()
                .is_some_and(|shared| shared.asks_before_requests || !shared.allowances.is_empty());
        // What code fixed on the builder, a setting does not move: a window
        // handed over or refused, a summaries policy, a round limit.
        let limits_follow = limits::Follows {
            windows: self.context_window_override.is_none() && !self.context_window_disabled,
            summaries: self.compaction_override.is_none() && !self.compaction_disabled,
            sampling: !self.sampling_stays,
            tool_rounds: self.default_max_tool_rounds.is_none() || self.tool_rounds_from_file,
            repeated_rounds: self.default_max_repeated_rounds.is_none()
                || self.repeated_rounds_from_file,
            tool_rounds_unless_set: self.tool_rounds_unless_set,
        };
        self.config_kept.limits_live = limits_follow;
        self.config_kept.look_every = self
            .follows_config_file()
            .then_some(crate::config::LOOK_EVERY);
        // The most output each provider may be asked for. The accountant
        // sets a request's worst case aside before it is sent, and this is
        // the output half of that worst case.
        let output_limits: HashMap<String, u64> = self
            .providers
            .iter()
            .map(|(name, config)| (name.clone(), u64::from(config.max_tokens)))
            .collect();
        // A shared budget was checked when its own runtime launched.
        if let (Some(budget), None) = (&budget, &shared_spend) {
            if !self.usage_tracking.unwrap_or(true) {
                return Err(ActonAIError::configuration_with(
                    "budget",
                    "a budget needs the cost accountant, but usage tracking is off",
                    Advice {
                        in_file: Some(
                            "Take out `usage_tracking = false` under [defaults], or the [budget] \
 section"
                                .to_string(),
                        ),
                        in_code: Some(
                            "Leave out ActonAIBuilder::usage_tracking(false), or the budget"
                                .to_string(),
                        ),
                    },
                ));
            }
            validate_budget_coverage(budget, &self.providers, &self.pricing)?;
        }

        // Routing is settled before anything is spawned, for the same reason
        // budgets are: a chain that names a provider nobody configured would
        // otherwise surface as an unexplained failure on the day the primary
        // dies, which is the worst possible day to discover it.
        validate_failover(&self.providers)?;
        validate_supplied_clients(&self.providers, &self.provider_clients)?;
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        let signs_in = self.chatgpt.is_some() || self.chatgpt_service.is_some();
        #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
        let signs_in = false;
        validate_chatgpt_providers(&self.providers, &self.provider_clients, signs_in)?;

        // Telemetry is resolved and installed before anything is spawned, so
        // spans and metrics from the launch itself have somewhere to land.
        // Resolution can fail (bad endpoint, missing feature), and a failure
        // here must stop the launch rather than produce a runtime that
        // silently exports nothing.
        let telemetry = self.resolve_telemetry()?;

        // Settled before anything is spawned, for the same reason budgets and
        // routing are: a socket path that cannot be bound, or a section this
        // build cannot honour, must stop the launch rather than produce a
        // process an operator believes they can talk to.
        let introspection_config = self.resolve_introspection()?;

        // The tool policy and the audit trail are settled here for the same
        // reason: both are refusals waiting to happen, and a rule that turns
        // out to be malformed on the first tool call is a rule that was not
        // enforcing anything in the meantime. `resolve_audit` also creates the
        // trail's directory, so an unwritable path fails the launch rather
        // than silently dropping every entry.
        let (tool_policy, approval_in_force, approvals) =
            self.resolve_tool_policy(taken.refuses)?;
        // The desk's mode is a setting like any other: the configuration's
        // keeper holds the one in force, so that a change is judged and
        // announced against it.
        let approval_mode = approvals
            .as_ref()
            .and_then(|approvals| approvals.named_under(&self.config_kept.shown));
        if let Some(mode) = approval_mode {
            self.config_kept.approval_is(mode);
        }
        self.config_kept.desk_mode = approvals
            .as_ref()
            .map(|approvals| approvals.starts_under(approval_mode));
        self.config_kept.refuses_by_default = approvals
            .as_ref()
            .is_some_and(crate::approval::desk::Approvals::refuses_by_default);
        let listed_tools = tool_policy
            .as_ref()
            .and_then(|policy| policy.allowlist())
            .map(<[String]>::to_vec);
        // A trail and a store have one owner each: what the runtime beside
        // this one has is not opened again.
        let (shared_audit, audit_config) = match taken.audit {
            Some((log, config)) => (Some(log), Some(config)),
            None => (None, self.resolve_audit()?),
        };
        let shared_checkpoint = taken.checkpoint;
        let checkpoint_config = match shared_checkpoint {
            Some(_) => None,
            None => self.resolve_checkpoint(),
        };

        // Idempotent, and here for embedders who never run this crate's
        // `main`: a FIPS build must have its provider installed before the
        // first provider actor can reach an API, and this is the last point
        // that is still true.
        crate::fips::install_crypto_provider()?;

        let app_name = self
            .app_name
            .take()
            .unwrap_or_else(|| "acton-ai".to_string());

        // Launch the actor runtime
        let (host, mut runtime) = ActorHost::launch().await?;
        *starting = Some((host, runtime.clone()));

        // Install journald logging if no other subscriber has claimed the
        // global slot yet. Non-Linux hosts and environments without a
        // journald socket silently fall through — the caller is expected to
        // install their own subscriber (e.g. the CLI's stderr layer).
        let logging_config = LoggingConfig::default().with_app_name(&app_name);
        match init_and_store_logging(&logging_config) {
            Ok(true) => {
                tracing::info!(app_name = %logging_config.app_name, "Journald logging initialized");
            }
            Ok(false) => {
                // Disabled, already installed, or journald unavailable — nothing to do.
            }
            Err(e) => {
                // Never printed: a library has no business writing to its
                // host's stderr, which may be a terminal the host is
                // drawing on. Whatever subscriber there is hears of it.
                tracing::debug!(error = %e, "journald logging was not installed");
            }
        }

        // Spawn all LLM providers
        let mut providers = HashMap::new();
        // Captured here because the config map is consumed by this loop, and
        // the prompt loop needs the model name to label round spans and
        // latency metrics — the provider actor knows it, but by then the
        // telemetry has already been recorded.
        let mut provider_models = HashMap::new();
        let mut provider_facts = HashMap::new();
        let mut provider_sampling = HashMap::new();
        let mut effort_notices: Vec<(String, Vec<String>)> = Vec::new();
        // Only providers that actually configured a chain go in here: the
        // prompt loop treats absence as "dispatch exactly as before".
        let mut provider_failover = HashMap::new();
        let mut withheld_env = variables_holding(
            self.providers
                .values()
                .map(|provider| provider.api_key.as_str()),
            std::env::vars_os(),
        );
        // One sign-in serves every ChatGPT provider. Its client is built
        // here, where a base URL the token may not be sent to stops the
        // launch, and is then owned by its provider like a supplied one.
        // The folder is kept from the tools whether or not a provider uses
        // the sign-in on this run.
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        let sign_in_folder: Option<PathBuf> = self
            .chatgpt_service
            .as_ref()
            .map(|service| service.credential_dir().to_path_buf())
            .or_else(|| {
                self.chatgpt
                    .as_ref()
                    .map(|app| app.credential_dir().to_path_buf())
            });
        #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
        let sign_in_folder: Option<PathBuf> = None;
        // This runtime can sign someone in while it runs, and the tokens
        // then land in that folder. What keeps the tools out of it is
        // decided once, below, from the folders that exist. So the folder
        // is made now, empty: the decision then covers a sign-in that
        // happens later, as it covers one that is already there.
        if let Some(folder) = sign_in_folder.as_deref().filter(|folder| !folder.is_dir()) {
            if let Err(error) = make_private_folder(folder) {
                tracing::debug!(%error, "the sign-in folder could not be made ahead of a sign-in");
            }
        }
        // Before the clients of the ChatGPT sign-in join them.
        let supplied: std::collections::HashSet<String> =
            self.provider_clients.keys().cloned().collect();
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        let chatgpt = {
            let service = match (self.chatgpt_service.take(), self.chatgpt.take()) {
                (Some(running), _) => Some(running),
                (None, Some(app)) if needs_chatgpt(&self.providers, &self.provider_clients) => {
                    Some(
                        crate::chatgpt::ChatGpt::start(&mut runtime, app)
                            .await
                            .map_err(|error| {
                                ActonAIError::configuration("chatgpt", error.to_string())
                            })?,
                    )
                }
                (None, _) => None,
            };
            if let Some(service) = &service {
                for (name, config) in &self.providers {
                    if !config.provider_type.is_chatgpt_plan()
                        || self.provider_clients.contains_key(name)
                    {
                        continue;
                    }
                    let client = service.client(config).map_err(|error| {
                        let (field, reason) = match error.kind {
                            crate::llm::LLMErrorKind::InvalidConfig { field, reason } => {
                                (format!("providers.{name}.{field}"), reason)
                            }
                            _ => (format!("providers.{name}"), error.to_string()),
                        };
                        ActonAIError::configuration(field, reason)
                    })?;
                    self.provider_clients.insert(name.clone(), Arc::new(client));
                }
            }
            service
        };
        // Before the providers are handed on, keys and all.
        let keys = crate::secrets::Secrets::at_launch(
            self.providers.values(),
            self.web_search.as_ref().or(self.web_search_file.as_ref()),
        );
        // What a further model of each would be started with.
        let entries: HashMap<String, ProviderConfig> = self
            .providers
            .iter()
            .filter(|(name, _)| !supplied.contains(*name))
            .map(|(name, config)| (name.clone(), config.clone()))
            .collect();
        // The limits this runtime shares with the one it works beside.
        let mut lent = match self.shared_limits.take() {
            Some(registry) => match registry.ask(registry::LendLimits).await {
                Ok(said) => said.limits,
                Err(error) => {
                    tracing::debug!(%error, "a runtime lent no rate limits");
                    HashMap::new()
                }
            },
            None => HashMap::new(),
        };
        // A provider that can have several models shares its rate limit among
        // them. One with a single model counts its own until there is another
        // or a runtime beside this one.
        let mut pacers = HashMap::new();
        let mut shared = std::collections::BTreeSet::new();
        for (name, config) in &self.providers {
            let per_minute = config.rate_limit.requests_per_minute;
            if self.services.get(name).is_some_and(|entry| entry != name) || per_minute == 0 {
                continue;
            }
            if let Some(lent) = lent.remove(name).filter(|lent| lent.is_for(config)) {
                pacers.insert(name.clone(), lent);
                shared.insert(name.clone());
                continue;
            }
            let clock = self.wait_clock.shared();
            let pacer = RequestPacer::spawn(&mut runtime, per_minute, clock).await;
            let own = registry::Lent {
                service: config.provider_type.clone(),
                per_minute,
                pacer,
            };
            pacers.insert(name.clone(), own);
            if self
                .services
                .iter()
                .any(|(one, entry)| entry == name && one != name)
            {
                shared.insert(name.clone());
            }
        }
        let outages = match self.share_outages.take() {
            Some(ShareOutages::With(outages)) => Some(outages),
            Some(ShareOutages::Begin) => {
                Some(Outages::start(&mut runtime, self.wait_clock.clone()).await)
            }
            None => None,
        };
        for (name, config) in std::mem::take(&mut self.providers) {
            provider_models.insert(name.clone(), config.model.clone());
            let mut facts = crate::providers::ProviderFacts::of(&config);
            // A supplied client decides for itself what it sends.
            if self.provider_clients.contains_key(&name) {
                if !config.provider_type.is_chatgpt_plan() {
                    facts.api = None;
                    facts.rules = acton_llm::SettingRules::default();
                }
            } else {
                config.check_settings().map_err(|error| {
                    let (field, reason) = setting_refused(error);
                    ActonAIError::configuration(format!("providers.{name}.{field}"), reason)
                })?;
                let checked = CheckedEffort::of(&name, &config)?;
                facts.leaves_effort_out = checked.left_out;
                effort_notices.push((name.clone(), checked.notices));
            }
            provider_facts.insert(name.clone(), facts);
            if !config.sampling.is_empty() {
                provider_sampling.insert(name.clone(), config.sampling.clone());
            }
            if !config.failover.is_empty() {
                provider_failover.insert(name.clone(), config.failover.clone());
            }
            // The provider is told its configured name so the usage reports
            // it broadcasts are keyed by it rather than by vendor.
            // A supplied client moves into its actor here; the builder keeps
            // nothing, so the actor is the client's only owner on this side.
            let mut init = crate::llm::InitLLMProvider::new(name.clone(), config)
                .with_clock(self.wait_clock.clone());
            let entry = self.services.get(&name).unwrap_or(&name);
            if let (Some(lent), true) = (pacers.get(entry), shared.contains(entry)) {
                init = init.with_pacer(lent.pacer.clone());
            }
            if let Some(service) = self.services.get(&name) {
                init = init.with_service(service);
            }
            if let Some(client) = self.provider_clients.remove(&name) {
                init = init.with_client(client);
            }
            if let Some(outages) = &outages {
                init = init.with_outages(outages.clone());
            }
            let handle = LLMProvider::spawn_as(&mut runtime, init).await;
            providers.insert(name, handle);
        }

        let roster_of = |facts: &HashMap<String, crate::providers::ProviderFacts>| {
            providers
                .iter()
                .filter_map(|(name, handle)| {
                    let one = roster::Running {
                        handle: ActorHandle::clone(handle),
                        model: provider_models.get(name).cloned()?,
                        service: self.services.get(name).unwrap_or(name).clone(),
                        facts: facts.get(name).cloned()?,
                        failover: provider_failover.get(name).cloned().unwrap_or_default(),
                    };
                    Some((name.clone(), one))
                })
                .collect::<roster::Roster>()
        };
        let (publish_roster, roster) =
            tokio::sync::watch::channel(Arc::new(roster_of(&provider_facts)));
        let roster = roster::RosterView::new(roster);

        // Resolve the workspace once. A relative path would otherwise mean a
        // different directory after the process changed its own, and the
        // sandbox child compares canonical paths.
        let workspace = match self.workspace.take() {
            None => None,
            Some(root) => {
                let resolved = root.canonicalize().map_err(|err| {
                    ActonAIError::configuration(
                        "workspace",
                        format!("cannot use '{}' as the workspace: {err}", root.display()),
                    )
                })?;
                if !resolved.is_dir() {
                    return Err(ActonAIError::configuration(
                        "workspace",
                        format!("workspace '{}' is not a directory", resolved.display()),
                    ));
                }
                Some(resolved)
            }
        };
        let own_folder = approvals.as_ref().and_then(|it| it.own_folder());
        if let Some(own_folder) = own_folder {
            let resolved = own_folder.canonicalize().ok();
            if resolved.is_none() || resolved != workspace {
                return Err(ActonAIError::configuration(
                    "approval",
                    format!(
                        "the agent's own folder '{}' is not the workspace of this runtime",
                        own_folder.display()
                    ),
                ));
            }
        }

        // Resolved once, as the workspace is.
        let mut also_read: Vec<PathBuf> = std::mem::take(&mut self.also_read)
            .iter()
            .filter_map(|folder| folder.canonicalize().ok())
            .filter(|folder| folder.is_dir())
            .collect();
        also_read.sort();
        also_read.dedup();

        // No tool may read the folder a sign-in is kept in. The file tools
        // refuse it by name, and the sandbox grants its child everything
        // around it. Whether that holds here is checked below, once there
        // is a sandbox to ask.
        let mut kept_out = std::mem::take(&mut self.kept_out);
        kept_out.extend(sign_in_folder);
        kept_out.sort();
        kept_out.dedup();
        let within_reach = {
            let mut reach = tool_reach(workspace.as_deref());
            reach.extend(also_read.iter().cloned());
            // One that does not exist holds nothing a command could read.
            kept_out
                .iter()
                .filter(|folder| folder.is_dir())
                .find_map(|folder| reaches(&reach, folder).map(|root| (folder.clone(), root)))
        };
        let sign_in_exists = kept_out.iter().any(|folder| folder.is_dir());
        let start = std::mem::take(&mut self.start);
        let (own_files, left_open) = start.own_files_for(workspace.as_deref());
        let mut shielded = std::mem::take(&mut self.shielded);
        shielded.extend(own_files);
        let mut unwritable = std::mem::take(&mut self.unwritable);
        let skills_read = self.skill_folders.as_ref().and_then(|read| read.own());
        unwritable.extend(start.skills_for(workspace.as_deref(), skills_read));
        // Under a safe start the rules say whether a shell command can run
        // with nobody asked, and they are settled only here.
        let shell_asked = self.shell_asked_each_time
            || (start.asked
                && !tool_policy
                    .as_ref()
                    .is_some_and(|policy| policy.allowlist().is_some()));
        if let SandboxMode::Process(cfg) = &mut self.sandbox_mode {
            cfg.kept_out_paths.extend(kept_out.iter().cloned());
            cfg.shielded_paths.extend(shielded.iter().cloned());
            cfg.unwritable_paths.extend(unwritable.iter().cloned());
            cfg.read_exec_paths.extend(also_read.iter().cloned());
        }

        // Initialize sandbox if configured.
        //
        // Ownership note: the produced factory is retained on
        // `ActonAIInner::sandbox_factory` so `.use_builtins()` can wrap
        // sandboxed tool executors at prompt construction time. Prior to
        // this refactor the factory was constructed and dropped, which
        // silently bypassed sandboxing for all facade callers.
        let sandbox_config = match self.sandbox_mode {
            SandboxMode::None => None,
            SandboxMode::Process(ref cfg) => Some(cfg.as_ref().clone()),
        };
        let sandbox_factory: Option<Arc<dyn SandboxFactory>> = match self.sandbox_mode {
            SandboxMode::None => None,
            SandboxMode::Process(cfg) => {
                let factory = ProcessSandboxFactory::new(*cfg).map_err(|err| {
                    ActonAIError::configuration(
                        "sandbox",
                        format!("failed to initialize process sandbox: {err}"),
                    )
                })?;
                if factory.lacks_child_guard() {
                    return Err(ActonAIError::configuration(
                        "sandbox",
                        crate::tools::sandbox::process::runner::GUARD_MISSING.to_string(),
                    ));
                }
                tracing::info!(
                    exe = %factory.exe().display(),
                    "process sandbox factory initialized"
                );
                Some(Arc::new(factory) as Arc<dyn SandboxFactory>)
            }
        };

        // Load built-in tools if configured
        let builtins = match self.builtins {
            BuiltinToolsConfig::None => None,
            BuiltinToolsConfig::All => Some(BuiltinTools::all()),
            BuiltinToolsConfig::Select(ref tools) => {
                let tool_refs: Vec<&str> = tools.iter().map(String::as_str).collect();
                Some(
                    BuiltinTools::select(&tool_refs)
                        .map_err(|e| ActonAIError::configuration("builtins", e.to_string()))?,
                )
            }
        };

        // Such a folder inside what the shell is given: the sandbox has to keep
        // the shell out of it, and here it is asked whether it does. Where
        // it does not, only a person reading each command is left.
        let announcer = Announcer::new(self.launch_reporter.take());
        let mut safeguard_notices: Vec<String> = Vec::new();
        let mut safeguard = |text: String| {
            announcer.safeguard(&text);
            safeguard_notices.push(text);
        };
        for folder in &left_open {
            safeguard(format!(
                "The tools work inside '{}', which this application keeps its own files in, so \
                 the file tools can change those too.",
                folder.display()
            ));
        }
        let confinement = crate::safe_defaults::Confinement::in_force(
            sandbox_config.as_ref().map(|sandbox| sandbox.hardening),
            acton_sandbox::hardening::system_confines(),
        );
        let has_shell = builtins
            .as_ref()
            .is_some_and(|builtins| builtins.get_config("bash").is_some());
        let shell_needs_asking = match &within_reach {
            Some((folder, root)) if has_shell => {
                let held = match &sandbox_factory {
                    Some(factory) => shell_is_kept_out(factory, workspace.as_deref(), folder).await,
                    None => false,
                };
                if !held && !shell_asked {
                    return Err(ActonAIError::configuration(
                        "sandbox",
                        format!(
                            "no tool may read '{}', where a sign-in or something as private is \
                             kept. It is inside '{}', and nothing here \
                             keeps a shell command out of it: the sandbox is off or cannot \
                             confine a process on this system, and commands run without \
                             being asked about. Turn the sandbox on, ask before each command, \
                             or start in a project's own folder",
                            folder.display(),
                            root.display()
                        ),
                    ));
                }
                if held {
                    safeguard(format!(
                        "No tool may read '{}', which is inside this folder, so commands \
                         cannot create or list entries directly in '{}' or the folders \
                         between the two. Start in a project folder to work without that \
                         limit.",
                        folder.display(),
                        root.display()
                    ));
                } else {
                    safeguard(format!(
                        "No tool may read '{}', which is inside this folder, and the sandbox \
                         does not keep commands out of it here, so every shell command will be \
                         asked about.",
                        folder.display()
                    ));
                }
                !held
            }
            _ => {
                // Outside the workspace the sandbox keeps commands away
                // from it. Without one, nothing does, anywhere.
                if has_shell && sign_in_exists && sandbox_factory.is_none() {
                    // A host that asks about each command is told too: the
                    // question is the only guard, and "always" ends it.
                    let text = if shell_asked {
                        "The sandbox is off: a shell command you allow can read any file you \
                         can, a saved sign-in included, and one allowed always is not asked \
                         about again."
                    } else {
                        "The sandbox is off and commands run without being asked about: a \
                         shell command can read any file you can, a saved sign-in included."
                    };
                    safeguard(text.to_string());
                }
                false
            }
        };
        // A sign-in that somebody makes while the chat is open lands in a
        // folder that is not there yet. An "always" given before that would
        // outlive it, so the answer is the one it will have then.
        let to_come = (start.attended
            && shell_asked
            && has_shell
            && !shell_needs_asking
            && confinement != crate::safe_defaults::Confinement::System)
            .then(|| {
                let reach = tool_reach(workspace.as_deref());
                kept_out.iter().find(|folder| {
                    !folder.is_dir() && reaches(&reach, &acton_sandbox::resolved(folder)).is_some()
                })
            })
            .flatten();
        if let Some(folder) = to_come {
            safeguard(format!(
                "A sign-in would be kept in '{}', which is inside this folder, and nothing here \
                 keeps commands out of it, so every shell command will be asked about.",
                folder.display()
            ));
        }
        let shell_needs_asking = shell_needs_asking || to_come.is_some();

        // Point the search tool at the service the builder or the config
        // names. Resolved only when the tool is offered, so a missing key
        // stops the launch of a runtime that would search and is no concern
        // of one that would not.
        let mut builtins = builtins;
        // With no section at all the tool still looks for a key in the
        // environment, which is what an empty section does.
        let unnamed = crate::config::WebSearchFileConfig::default();
        let web_search = self
            .web_search
            .as_ref()
            .or(self.web_search_file.as_ref())
            .unwrap_or(&unnamed);
        if let Some(builtins) = builtins.as_mut() {
            use crate::tools::builtins::LATEST_RELEASE_TOOL;
            // The release tool makes a request of its own, to GitHub. It
            // is left out where `[web_search]` turns it off and where the
            // policy denies `web_fetch`: someone who lets the model fetch
            // nothing does not expect it to ask GitHub either. An allow
            // list that leaves `web_fetch` out denies nothing: it decides
            // on this tool by this tool's own name.
            let fetch_refused = tool_policy
                .as_ref()
                .is_some_and(|policy| policy.denies_name("web_fetch"));
            if web_search.latest_release == Some(false) || fetch_refused {
                builtins.remove(LATEST_RELEASE_TOOL);
            }
            let release_tool = builtins.get_config(LATEST_RELEASE_TOOL).is_some()
                && tool_policy
                    .as_ref()
                    .is_none_or(|policy| policy.permits_name(LATEST_RELEASE_TOOL));
            if release_tool {
                builtins.set_latest_release(
                    crate::tools::builtins::LatestReleaseTool::new()
                        .with_time_source(self.time_source.clone().unwrap_or_default()),
                );
            }
            if builtins
                .get_config(crate::tools::builtins::WEB_SEARCH_TOOL)
                .is_some()
            {
                let tool = crate::tools::builtins::WebSearchTool::from_config(web_search).map_err(
                    |error| ActonAIError::configuration("web_search", error.to_string()),
                )?;
                // Results are aged against the runtime's clock, like the
                // date line in the prompt.
                let tool = tool
                    .with_time_source(self.time_source.clone().unwrap_or_default())
                    .with_release_tool(release_tool);
                tracing::info!(provider = tool.provider().name(), "web search configured");
                // The search key is a secret like a provider's: a shell
                // command the model runs is not given the variable.
                withheld_env.extend(variables_holding(
                    tool.provider().api_key().into_iter(),
                    std::env::vars_os(),
                ));
                withheld_env.sort();
                withheld_env.dedup();
                builtins.set_web_search(tool);
            }
        }

        let default_max_tool_rounds = self
            .default_max_tool_rounds
            .unwrap_or_else(|| limits_follow.rounds_unless_set());
        let default_max_repeated_rounds = self
            .default_max_repeated_rounds
            .unwrap_or(crate::prompt::DEFAULT_MAX_REPEATED_ROUNDS);

        // Load the skill registry if any skill paths were staged. The paths
        // were pre-validated at the CLI boundary in most cases, but a stray
        // missing path still surfaces cleanly here as a Configuration error.
        let skills = if self.skill_paths.is_empty() {
            None
        } else {
            let path_refs: Vec<&Path> = self.skill_paths.iter().map(PathBuf::as_path).collect();
            let registry = if self.without_what_failed {
                let registry = crate::skills::SkillRegistry::from_readable_paths(&path_refs).await;
                // A single file that is no skill never failed a launch, and
                // is no news to a person who keeps notes beside their skills.
                for skipped in registry.skipped() {
                    if self.skill_paths.contains(&skipped.path) {
                        announcer.skill_path_failed(&skipped.path, skipped.error.to_string());
                    }
                }
                registry
            } else {
                crate::skills::SkillRegistry::from_paths(&path_refs)
                    .await
                    .map_err(|e| ActonAIError::configuration("skills", e.to_string()))?
            };
            tracing::info!(count = registry.len(), "skill registry loaded");
            Some(registry)
        };
        let skill_paths_given = skills.is_some();
        let folders = self.skill_folders.take();
        let skills = match folders.filter(|_| !self.no_skill_folders) {
            Some(folders) => {
                let given = skills.unwrap_or_default();
                Some(crate::skills::Skills::start(folders, given, &mut runtime).await)
            }
            None => skills.map(crate::skills::Skills::fixed),
        };

        let budget_launch_notices: Vec<String> = budget
            .as_ref()
            .and_then(sign_in_cap_notice)
            .into_iter()
            .collect();
        for notice in &budget_launch_notices {
            announcer.budget_notice(notice);
        }

        // Bring MCP servers up under supervision before handing the runtime
        // out. A server that cannot connect is a launch failure naming it:
        // silently starting without the tools the caller configured would
        // surface later as an unexplained "no such tool".
        //
        // A server we start is a program like one the model runs in a
        // shell: it is not given the variables that hold our keys, unless
        // its configuration asks for one with `inherit_env`. The names go
        // into its configuration, which its connector keeps, so a server
        // the supervisor restarts loses the same ones.
        let mut mcp_launch_notices: HashMap<String, Vec<String>> = HashMap::new();
        let mut mcp_names: Vec<String> = self.mcp_servers.keys().cloned().collect();
        mcp_names.sort();
        for name in mcp_names {
            let Some(server) = self.mcp_servers.get_mut(&name) else {
                continue;
            };
            server.withheld_env.extend(withheld_env.iter().cloned());
            if let Some(notice) = server.withheld_env_hint(&name) {
                announcer.mcp_notice(&name, &notice);
                mcp_launch_notices.entry(name).or_default().push(notice);
            }
        }
        let mcp = if self.mcp_servers.is_empty() {
            None
        } else {
            let without_what_failed = self.without_what_failed;
            let mut specs = Vec::with_capacity(self.mcp_servers.len());
            let mut malformed = Vec::new();
            for (name, spec) in crate::mcp::launch::specs_by_name(&self.mcp_servers) {
                match spec {
                    Ok(spec) => specs.push(spec),
                    Err(error) if without_what_failed => malformed.push((name, error)),
                    Err(error) => return Err(error.into()),
                }
            }
            if let Some(callback) = self.mcp_event_callback.take() {
                crate::mcp::actor::McpEventListener::spawn(&mut runtime, callback).await;
            }
            let mut tools = if without_what_failed {
                crate::mcp::launch::launch_mcp_servers_that_start(&mut runtime, &specs).await
            } else {
                crate::mcp::launch::launch_mcp_servers(&mut runtime, &specs).await
            }
            .map_err(ActonAIError::from)?;
            for (name, error) in malformed {
                tools.add_failed(name, error);
            }
            for (server, error) in tools.failed() {
                announcer.mcp_server_failed(server, error.to_string());
            }
            tracing::info!(
                servers = tools.servers().count(),
                failed = tools.failed().count(),
                tools = tools.len(),
                "MCP servers connected"
            );
            Some(tools)
        };

        // Custom tool names are validated here, once everything they could
        // collide with — built-ins, skill tools, MCP tools — is resolved. A
        // collision is a launch failure: two tools with one name would either
        // shadow silently or send the provider a duplicate definition, and
        // neither is something to discover mid-conversation.
        validate_custom_tool_names(
            &self.custom_tools,
            builtins.as_ref(),
            skills.is_some(),
            mcp.as_ref(),
        )?;

        // Tracking is on unless something explicitly turned it off. The
        // accountant is a plain top-level actor: no IO, no connection, so
        // nothing for supervision to repair — and a restart would zero the
        // very totals it exists to keep.
        let pricing = self.pricing.clone();
        let mut spend_journal = None;
        let spend_carried = std::mem::take(&mut self.spend_carried);
        if !spend_carried.is_empty() && (shared_spend.is_some() || budget_ledger.is_some()) {
            tracing::warn!(
                "spend_carried is left out: the budget's ledger file or the runtime named \
                 with spend_on already keeps the count, and counting it here as well would \
                 count it twice"
            );
        }
        let mut spend_relay = None;
        let mut allowances = Arc::default();
        let accountant = if let Some(shared) = shared_spend {
            let accountant = shared.accountant;
            allowances = shared.allowances;
            let relay = crate::accounting::SpendRelay::spawn(
                &mut runtime,
                accountant.clone(),
                Arc::clone(&allowances),
            );
            spend_relay = Some(relay.await);
            Some(accountant)
        } else if self.usage_tracking.unwrap_or(true) {
            // A budget that keeps a ledger file reads it back here, before
            // the accountant exists, so the first budget check already
            // counts what earlier processes spent. A file that cannot be
            // opened or read fails the launch.
            let mut services = self.services.clone();
            let ledger = match budget_ledger {
                Some(path) => {
                    let mut journal = crate::accounting::SpendJournal::open(&path).await?;
                    // What a model spent goes on counting under a cap on
                    // its provider when it is no longer in the
                    // configuration, so the file remembers whose it was. A
                    // provider that is in the configuration is where that
                    // says it is.
                    journal.remember(&self.services).await?;
                    for (name, service) in &journal.services {
                        if !self.providers.contains_key(name) {
                            services.insert(name.clone(), service.clone());
                        }
                    }
                    let records = std::mem::take(&mut journal.records);
                    let writer =
                        crate::accounting::SpendJournal::spawn(&mut runtime, journal).await;
                    spend_journal = Some(writer.clone());
                    let ledger = crate::accounting::DurableLedger::rebuild(
                        &records,
                        &self.pricing,
                        writer,
                        path,
                    )?;
                    Some(ledger)
                }
                None => None,
            };
            let handle = crate::accounting::CostAccountant::spawn_as(
                &mut runtime,
                self.pricing,
                budget
                    .clone()
                    .map(|caps| caps.with_services(services.clone())),
                ledger,
                spend_carried,
                output_limits.clone(),
                own_prices
                    .clone()
                    .map(|own_prices| crate::accounting::Follows {
                        own_prices,
                        on_sign_in: self.config_kept.on_sign_in.clone(),
                        services,
                    }),
            )
            .await;
            tracing::debug!(budget = budget.is_some(), "usage tracking enabled");
            Some(handle)
        } else {
            tracing::debug!("usage tracking disabled; ActonAI::usage() will report as much");
            None
        };

        // The one writer of the trail. Spawned before any prompt can run, and
        // only when a trail was configured: with no `[audit]` section and no
        // `.audit(..)` call there is no actor and nothing is written.
        let time = self.time_source.take().unwrap_or_default();

        let audit = match (shared_audit, &audit_config) {
            (Some(shared), _) => Some(shared),
            (None, Some(config)) => Some(
                crate::audit::AuditLog::spawn_with_time_source(&mut runtime, config, time.clone())
                    .await?,
            ),
            (None, None) => None,
        };

        // The checkpoint store, resolved builder-first like audit. Brought up
        // before any prompt can run, so the turns a dead process left behind
        // are settled under the configured policy ahead of new work — and so
        // a runtime with no `[checkpoint]` section opens nothing at all.
        // One that is shared was settled by the runtime that opened it.
        let settles_turns = shared_checkpoint.is_none();
        let checkpoint = match (shared_checkpoint, checkpoint_config) {
            (Some(shared), _) => Some(shared),
            (None, Some(config)) => {
                Some(launch_checkpoints(&mut runtime, &config, time.clone()).await?)
            }
            (None, None) => None,
        };

        // Spawned after the accountant so the subscription is in place before
        // anything can broadcast. Only when a callback was actually
        // registered — an actor whose closure is `None` is pure overhead.
        if let Some(callback) = self.budget_event_callback.take() {
            crate::accounting::BudgetEventListener::spawn(&mut runtime, callback).await;
        }

        // Same shape, different broadcast. Only when a callback was
        // registered — an actor whose closure is `None` is pure overhead.
        if let Some(callback) = self.failover_event_callback.take() {
            crate::llm::failover::FailoverEventListener::spawn(&mut runtime, callback).await;
        }

        // The listener goes first so its subscription is in place before the
        // clock can broadcast anything. The clock itself goes before
        // introspection, which forwards socket ticks to it.
        if let Some(callback) = self.tick_callback.take() {
            crate::clock::TickListener::spawn(&mut runtime, callback).await;
        }
        for spawn in std::mem::take(&mut self.early_actors) {
            spawn(&mut runtime).await;
        }
        // Before everything the configuration shapes, so that whatever
        // comes to depend on a setting finds its keeper running.
        let kept = std::mem::take(&mut self.config_kept);
        let (config_keeper, joins_with) = match taken.settings {
            Some(keeper) => (keeper, Some(kept)),
            None => {
                let keeper = crate::config::keeper::ConfigKeeper::spawn(&mut runtime, kept);
                (keeper.await, None)
            }
        };
        // Open before anything can call a tool, and listening before
        // anything can change a setting.
        if let Some(approvals) = &approvals {
            let secrets = crate::secrets::SecretSource::from(keys.clone());
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            let secrets = match &chatgpt {
                Some(chatgpt) => secrets.with_sign_in(chatgpt.clone()),
                None => secrets,
            };
            approvals
                .open(&mut runtime, approval_mode, listed_tools, secrets)
                .await;
            if shell_needs_asking {
                approvals.ask_each_time("bash").await;
            }
        }
        let clock = crate::clock::ClockActor::spawn(
            &mut runtime,
            time.clone(),
            self.tick_journal.as_deref(),
        )
        .await
        .map_err(|error| ActonAIError::configuration("tick_journal", error.to_string()))?;

        // Only when telemetry is configured: with no providers installed the
        // actor would subscribe to three broadcasts and record every one of
        // them into a no-op instrument.
        #[cfg(feature = "otel")]
        if telemetry.is_some() {
            crate::telemetry::TelemetryActor::spawn(&mut runtime).await;
            tracing::debug!("telemetry enabled");
        }

        // The gate exists whether or not anything can drive it from outside:
        // the prompt loop reads it unconditionally, and an embedder gets
        // pause/resume/drain with no socket at all.
        let admission = crate::introspection::AdmissionGate::new();

        // Installed before the socket opens and before readiness is
        // announced. A supervisor that sees either may send SIGTERM at once,
        // and without a handler the default disposition kills the process
        // mid-launch instead of draining it.
        if self.drain_on_sigterm {
            spawn_sigterm_drain(admission.clone());
        }

        // Last of the actors, deliberately. Everything a status report reads —
        // providers, MCP supervision, the accountant — is up by now, so the
        // first `acton-ai status` to arrive describes a complete runtime
        // rather than a half-built one.
        let introspection = match introspection_config {
            Some(config) => Some(
                start_introspection(
                    &mut runtime,
                    &config,
                    &app_name,
                    admission.clone(),
                    IntrospectionCollaborators {
                        roster: &roster,
                        accountant: accountant.as_ref(),
                        mcp: mcp.as_ref(),
                        clock: &clock,
                    },
                )
                .await?,
            ),
            None => None,
        };

        let model_wait = self
            .model_wait
            .unwrap_or(acton_llm::limits::MODEL_LIMITS_TIMEOUT);
        let context_windows = resolve_context_windows(
            WindowSettings {
                override_window: self.context_window_override.take(),
                disabled: self.context_window_disabled,
                context_config: self.context_config.as_ref(),
                per_provider_tokens: &self.context_window_per_provider,
                wait: model_wait,
            },
            window_seeds,
            &providers,
            effort_notices,
            &announcer,
        )
        .await?;
        let ResolvedWindows {
            windows: context_windows,
            notices: launch_notices,
            seeds: window_seeds,
            asked: windows_asked,
        } = context_windows;
        // A server that names its model's levels knows better than any list.
        for (name, asked) in &windows_asked {
            if let (Some(facts), Some(answer)) = (provider_facts.get_mut(name), &asked.answer) {
                facts.learn(answer.reasoning_efforts.clone(), answer.thinking.clone());
            }
        }
        publish_roster.send_replace(Arc::new(roster_of(&provider_facts)));

        let compaction = resolve_compaction(
            self.compaction_override.take(),
            self.compaction_disabled,
            self.context_config.as_ref(),
        )?;
        let (limits_keeper, limits) = limits::LimitsKeeper::spawn(
            &mut runtime,
            limits::Founding {
                limits: limits::Limits {
                    revision: 0,
                    windows: context_windows,
                    compaction,
                    max_tool_rounds: default_max_tool_rounds,
                    max_repeated_rounds: default_max_repeated_rounds,
                    sampling: provider_sampling,
                    pricing,
                },
                follows: limits_follow,
                own_prices: own_prices.clone(),
                seeds: window_seeds,
                asked: windows_asked,
                providers: providers.clone(),
                context: self.context_config.clone(),
                per_provider: self.context_window_per_provider.clone(),
                wait: model_wait,
            },
        )
        .await;

        let registry = registry::ProviderRegistry::spawn(
            &mut runtime,
            registry::Founding {
                publish: publish_roster,
                entries,
                pacers,
                shared,
                #[cfg(any(feature = "tls-ring", feature = "fips"))]
                chatgpt: chatgpt.clone(),
                limits_keeper,
                limits: limits.clone(),
                config_keeper: config_keeper.clone(),
                accountant: accountant.clone(),
                time: time.clone(),
                wait_clock: self.wait_clock.clone(),
                outages: outages.clone(),
            },
        )
        .await;

        let keep_tool_rounds = self
            .keep_tool_rounds
            .or_else(|| self.context_config.as_ref()?.keep_tool_rounds)
            .unwrap_or(true);
        let tool_history_tokens = self
            .tool_history_tokens
            .or_else(|| self.context_config.as_ref()?.tool_history_tokens);

        // Subscribe once before any caller or resumed turn can dispatch.
        let stream_collector =
            crate::prompt::start_stream_collector(&mut runtime, &self.wait_clock).await;
        let (turns, turns_stopped) = crate::prompt::start_turns(&mut runtime).await;
        let host = starting.take().map(|(host, _)| host);
        let ai = ActonAI {
            inner: Arc::new(ActonAIInner {
                _host: host,
                #[cfg(any(feature = "tls-ring", feature = "fips"))]
                chatgpt,
                runtime,
                stream_collector,
                turns,
                turns_stopped,
                roster,
                registry,
                model_wait,
                default_provider: default_provider_name,
                builtins,
                auto_builtins: self.auto_builtins,
                skills,
                skill_paths_given,
                sandbox_factory,
                sandbox_config,
                workspace,
                withheld_env,
                kept_out,
                shielded,
                unwritable,
                also_read,
                left_open,
                confinement,
                safeguard_notices,
                shell_needs_asking,
                default_date_in_prompt: self.default_date_in_prompt.unwrap_or(false),
                default_tool_timeout: self.default_tool_timeout.filter(|limit| !limit.is_zero()),
                limits,
                limits_follow,
                launch_notices,
                mcp_launch_notices,
                budget_launch_notices,
                keep_tool_rounds,
                tool_history_tokens,
                accountant,
                spend_relay,
                spend_journal,
                budget,
                asks_before_requests,
                allowances,
                caps_follow_config,
                own_prices,
                settings_are_shared: joins_with.is_some(),
                mcp,
                custom_tools: self.custom_tools,
                telemetry,
                admission,
                time,
                wait_clock: self.wait_clock,
                outages,
                clock,
                config_keeper,
                keys,
                introspection,
                tool_policy,
                tool_prompt: self.tool_prompt.take(),
                approval_in_force,
                approvals,
                audit,
                audit_config,
                checkpoint,
                is_shutdown: AtomicBool::new(false),
            }),
        };

        // Every actor that owns a setting runs, and nothing was sent yet.
        if let Some(kept) = joins_with {
            let broker = ai.inner.runtime.broker();
            if let Err(error) = beside::go_by(ai.config_keeper(), broker, kept).await {
                if let Err(stop) = ai.shutdown().await {
                    tracing::warn!(error = %stop, "a runtime that failed to launch did not stop cleanly");
                }
                return Err(error);
            }
        }

        // Under `ResumeAuto`, the interrupted turns pick themselves back up
        // in the background — launch itself stays fast and infallible on
        // their account, and each turn that fails to resume is logged and
        // marked failed rather than wedging the runtime.
        if ai.inner.checkpoint.as_ref().is_some_and(|checkpoint| {
            settles_turns && checkpoint.policy == crate::checkpoint::ResumePolicy::ResumeAuto
        }) {
            let handle = ai.clone();
            tokio::spawn(async move {
                match handle.resume_interrupted().await {
                    Ok(resumed) if !resumed.is_empty() => {
                        tracing::info!(count = resumed.len(), "resumed interrupted turns");
                    }
                    Ok(_) => {}
                    Err(error) => {
                        tracing::warn!(%error, "could not resume interrupted turns");
                    }
                }
            });
        }

        Ok(ai)
    }

    /// Resolves the effective introspection: builder first, then
    /// `[introspection]` TOML.
    ///
    /// Wholesale, never field-by-field — the same precedence `budget` and
    /// `telemetry` follow. `None` means nothing listens, which is what a
    /// runtime that configured neither gets.
    ///
    /// Without the `ipc` feature this is where a configured `[introspection]`
    /// section becomes a launch failure. Ignoring it would leave an operator
    /// debugging a socket that was never going to exist.
    fn resolve_introspection(
        &mut self,
    ) -> Result<Option<crate::introspection::IntrospectionConfig>, ActonAIError> {
        let resolved = match self.introspection.take() {
            // The builder path is already a validated config in shape only —
            // `introspection_at` takes any path — so it goes through the same
            // resolution the TOML path does rather than a second dialect of
            // "valid".
            Some(config) => Some(crate::introspection::IntrospectionConfig::resolve(
                config.socket_path,
                Some(config.socket_mode),
            )?),
            None => match self.introspection_file.take() {
                // `enabled = false` is a deployment switching the socket off
                // without deleting the settings it will want back, so it is
                // not an error and not a launch failure in a build without the
                // feature either: nothing was going to listen anyway.
                Some(file) if !file.is_enabled() => None,
                Some(file) => Some(file.to_introspection()?),
                None => None,
            },
        };

        #[cfg(not(all(feature = "ipc", unix)))]
        if resolved.is_some() {
            return Err(crate::introspection::unsupported_error());
        }

        Ok(resolved)
    }

    /// Resolves the effective telemetry: builder first, then `[telemetry]`
    /// TOML, and installs the providers.
    ///
    /// Wholesale, never field-by-field — the same precedence `budget` and
    /// `usage_tracking` follow.
    ///
    /// Without the `otel` feature this is where a configured `[telemetry]`
    /// section becomes a launch failure. Ignoring it would leave an operator
    /// debugging a collector that was never going to receive anything.
    fn resolve_telemetry(&mut self) -> Result<Option<TelemetryRuntime>, ActonAIError> {
        #[cfg(feature = "otel")]
        {
            if let Some(setup) = self.telemetry.take() {
                let config = match setup {
                    TelemetrySetup::Otlp(telemetry) => telemetry.to_config()?,
                    // Already installed by the caller; we only take over the
                    // flushing and shutting down.
                    TelemetrySetup::Guard(guard) => {
                        return Ok(Some(TelemetryRuntime {
                            guard: std::sync::Mutex::new(Some(*guard)),
                        }))
                    }
                    // Nothing to build and nothing to own: the application
                    // installed the providers and owns their lifecycle.
                    TelemetrySetup::Globals => {
                        return Ok(Some(TelemetryRuntime {
                            guard: std::sync::Mutex::new(None),
                        }))
                    }
                };
                let guard = crate::telemetry::init_telemetry(&config)?;
                return Ok(Some(TelemetryRuntime {
                    guard: std::sync::Mutex::new(Some(guard)),
                }));
            }

            match self.telemetry_file.take() {
                Some(file) => {
                    let config = file.to_telemetry()?;
                    let guard = crate::telemetry::init_telemetry(&config)?;
                    Ok(Some(TelemetryRuntime {
                        guard: std::sync::Mutex::new(Some(guard)),
                    }))
                }
                None => Ok(None),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            if self.telemetry_file.is_some() {
                return Err(crate::telemetry::unsupported_error());
            }
            Ok(None)
        }
    }

    /// Resolves the effective budget: builder first, then `[budget]` TOML.
    ///
    /// Wholesale, never field-by-field — the same precedence
    /// `usage_tracking` follows.
    fn resolve_budget(&self) -> Result<Option<BudgetConfig>, ActonAIError> {
        let budget = match (&self.budget, &self.budget_file) {
            (Some(budget), _) => budget.to_config()?,
            (None, Some(section)) => section.to_budget()?,
            (None, None) => return Ok(None),
        };
        // The providers are known here and not where the cap was written.
        Ok(Some(
            budget
                .shared_by(CHATGPT_SIGN_IN, self.on_sign_in())
                .with_services(self.services.clone()),
        ))
    }

    /// The providers that use the ChatGPT sign-in, by name.
    fn on_sign_in(&self) -> std::collections::BTreeSet<String> {
        self.providers
            .iter()
            .filter(|(_, config)| config.provider_type.is_chatgpt_plan())
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Resolves where the budget keeps its ledger, from the same source the
    /// budget itself came from.
    fn resolve_budget_ledger(&self) -> Option<std::path::PathBuf> {
        match self.budget {
            Some(ref budget) => budget.ledger_path().map(std::path::Path::to_path_buf),
            None => self
                .budget_file
                .as_ref()
                .and_then(|file| file.ledger.clone()),
        }
    }

    /// Resolves the effective tool policy: builder first, then
    /// `[tool_policy]` TOML, then the approval hook folded into whichever
    /// won.
    ///
    /// Wholesale, never field-by-field — the same precedence `budget` and
    /// `telemetry` follow. The hook is the one exception, and deliberately
    /// so: a callback cannot be written in TOML, so a config file that sets
    /// rules and a builder that sets a hook are describing two halves of one
    /// policy rather than competing for the same slot. A hook with no rules
    /// at all is still a policy — every call goes to the callback.
    ///
    /// `refuses` says that the settings of the runtime this one is launched
    /// beside name the approval mode `deny`. No other mode is stricter.
    fn resolve_tool_policy(
        &mut self,
        refuses: bool,
    ) -> Result<
        (
            Option<crate::policy::ToolPolicy>,
            crate::safe_defaults::ApprovalInForce,
            Option<crate::approval::desk::Approvals>,
        ),
        ActonAIError,
    > {
        use crate::safe_defaults::{Approval, ApprovalInForce};

        let rules = match self.tool_policy.take() {
            Some(policy) => Some(policy),
            None => self
                .tool_policy_file
                .as_ref()
                .map(crate::config::ToolPolicyFileConfig::to_tool_policy)
                .transpose()?,
        };

        // Decided here, from the rules that won. An allowlist is approval
        // in writing only if it is the one in force: a list in the file
        // that a builder policy replaced approves nothing.
        let has_allowlist = rules
            .as_ref()
            .is_some_and(|policy| policy.allowlist().is_some());
        let mut desk = None;
        let (hook, in_force) = match (self.tool_approval_hook.take(), self.safe_approval.take()) {
            (Some(hook), _) => (Some(hook), ApprovalInForce::Asked),
            // Everything is the program's own word, given knowing the
            // mode. For the others a mode that refuses comes before the
            // list. The desk below knows that by itself.
            (None, Some(Approval::Everything)) if has_allowlist => {
                (None, ApprovalInForce::Allowlist)
            }
            (None, Some(Approval::Ask(_) | Approval::Refuse)) if has_allowlist => {
                let named = self.config_kept.shown.cli.as_ref();
                let named = named.and_then(|cli| cli.approval);
                if refuses || named == Some(crate::config::ApprovalMode::Deny) {
                    (
                        Some(Arc::new(crate::safe_defaults::refused_by_mode)
                            as Arc<dyn crate::policy::ApprovalHookFn>),
                        ApprovalInForce::ChangesRefused,
                    )
                } else {
                    (None, ApprovalInForce::Allowlist)
                }
            }
            (None, Some(Approval::Ask(hook))) => (Some(hook), ApprovalInForce::Asked),
            (None, Some(Approval::Desk(approvals))) => {
                let named = approvals.named_under(&self.config_kept.shown);
                let refuses = refuses || named == Some(crate::config::ApprovalMode::Deny);
                desk = Some(approvals.clone());
                let hook = move |invocation| {
                    let approvals = approvals.clone();
                    async move { approvals.decide(invocation).await }
                };
                (
                    Some(Arc::new(hook) as Arc<dyn crate::policy::ApprovalHookFn>),
                    match (refuses, has_allowlist) {
                        (true, true) => ApprovalInForce::ChangesRefused,
                        (false, true) => ApprovalInForce::Allowlist,
                        (_, false) => ApprovalInForce::Asked,
                    },
                )
            }
            (None, Some(Approval::Refuse)) => (
                Some(Arc::new(crate::safe_defaults::refuse_changes)
                    as Arc<dyn crate::policy::ApprovalHookFn>),
                ApprovalInForce::ChangesRefused,
            ),
            (None, Some(Approval::Everything) | None) => (None, ApprovalInForce::NotAsked),
        };

        let policy = match (rules, hook) {
            (Some(mut policy), Some(hook)) => {
                policy.set_hook(hook);
                Some(policy)
            }
            (Some(policy), None) => Some(policy),
            (None, Some(hook)) => {
                let mut policy = crate::policy::ToolPolicy::new();
                policy.set_hook(hook);
                Some(policy)
            }
            (None, None) => None,
        };
        Ok((policy, in_force, desk))
    }

    /// Resolves the effective audit settings: builder first, then `[audit]`
    /// TOML.
    ///
    /// The parent directory is created here rather than on first append, so a
    /// path nobody can write fails the launch instead of dropping entries
    /// into the void for the rest of the process's life.
    fn resolve_audit(&mut self) -> Result<Option<crate::audit::AuditConfig>, ActonAIError> {
        let resolved = match self.audit.take() {
            Some(config) => Some(config),
            None => match self.audit_file.as_ref() {
                // `enabled = false` is a deployment switching the trail off
                // without deleting the settings it will want back.
                Some(file) if !file.is_enabled() => None,
                Some(file) => Some(file.to_audit()?),
                None => None,
            },
        };

        if let Some(ref config) = resolved {
            // Creates the trail as well as its directory: an armed trail that
            // has recorded nothing must be an empty file, or `audit verify`
            // reports a missing trail while `audit_head()` reports genesis.
            config.ensure_trail_exists()?;
        }

        Ok(resolved)
    }

    /// Resolves the effective checkpoint settings: builder first, then
    /// `[checkpoint]` TOML. `None` means the feature is off and nothing —
    /// not even the store — comes to exist.
    fn resolve_checkpoint(&mut self) -> Option<crate::checkpoint::CheckpointConfig> {
        self.checkpoint.take().or_else(|| {
            self.checkpoint_file
                .as_ref()
                .map(crate::config::CheckpointFileConfig::to_checkpoint)
        })
    }

    /// Resolves the default provider name from configuration.
    fn resolve_default_provider_name(&self) -> Result<String, ActonAIError> {
        // If explicitly set, validate it exists
        if let Some(ref name) = self.default_provider_name {
            if self.providers.contains_key(name) {
                return Ok(name.clone());
            }
            return Err(ActonAIError::configuration(
                "default_provider",
                format!(
                    "default provider '{}' not found; available providers: {}",
                    name,
                    self.providers
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }

        // If only one provider, use it as default. Its further models are
        // no other provider.
        let mut entries = self
            .providers
            .keys()
            .filter(|name| !self.services.contains_key(*name));
        if let (Some(only), None) = (entries.next(), entries.next()) {
            return Ok(only.clone());
        }

        // Check if "default" provider exists (from single-provider API)
        if self.providers.contains_key(DEFAULT_PROVIDER_NAME) {
            return Ok(DEFAULT_PROVIDER_NAME.to_string());
        }

        // Multiple providers but no default specified
        let mut names: Vec<&str> = self.providers.keys().map(String::as_str).collect();
        names.sort_unstable();
        Err(ActonAIError::configuration_with(
            "default_provider",
            format!(
                "multiple providers configured but no default specified; available: {}",
                names.join(", ")
            ),
            Advice {
                in_file: Some(
                    "Name one with `default_provider` at the top of the configuration file"
                        .to_string(),
                ),
                in_code: Some("Name one with ActonAIBuilder::default_provider(name)".to_string()),
            },
        ))
    }

    /// Returns whether auto-builtins is currently enabled.
    ///
    /// This is useful for testing or debugging.
    #[must_use]
    pub fn is_auto_builtins(&self) -> bool {
        self.auto_builtins
    }
}

/// Rejects budgets that could not be enforced against the providers as
/// configured.
///
/// Two ways a cap silently stops being a cap, both caught here:
///
/// - it names a provider that was never configured, so nothing is ever
///   measured against it;
/// - a configured provider has no pricing, so part of the spend is invisible
///   and the ceiling can never be reached. [`Budget::allow_unpriced`] is the
///   deliberate opt-out, which counts that usage as `$0`.
///
/// Pure: everything it inspects is an argument.
/// Brings the checkpoint store up and settles the turns a previous process
/// left behind, according to the configured policy.
///
/// The listing doubles as the readiness barrier: the store's mailbox is FIFO,
/// so an answered list proves the initialization ahead of it completed too.
async fn launch_checkpoints(
    runtime: &mut ActorRuntime,
    config: &crate::checkpoint::CheckpointConfig,
    time: crate::clock::TimeSource,
) -> Result<CheckpointRuntime, ActonAIError> {
    use crate::checkpoint::ResumePolicy;

    let store = crate::memory::MemoryStore::spawn_with_time_source(runtime, time).await;
    store
        .send(crate::memory::InitMemoryStore {
            config: crate::memory::PersistenceConfig::new(&config.db_path),
        })
        .await;

    // Initialization is two-phase: the handler opens the database in an
    // attached future and mails the connection back to the actor. This first
    // ask is only a barrier — its reply proves the handler ran to completion,
    // which is what puts the connection message ahead of everything sent
    // after this point. Its own answer may predate the connection, so it is
    // deliberately not read; the listings below are the ones that must land.
    let _barrier: crate::memory::CheckpointList = store
        .ask(crate::memory::ListCheckpoints { status: None })
        .await
        .map_err(|e| {
            ActonAIError::checkpoint_without_id(format!(
                "the checkpoint store did not come up: {e}"
            ))
        })?;

    let mut interrupted =
        list_checkpoints_with_status(&store, crate::checkpoint::CheckpointStatus::InProgress)
            .await?;
    interrupted.extend(
        list_checkpoints_with_status(&store, crate::checkpoint::CheckpointStatus::Failed).await?,
    );

    match config.policy {
        // The default: close the books. Every interrupted turn is marked
        // abandoned — a recorded outcome an operator can list later — and
        // nothing runs, which is what makes enabling checkpoints safe by
        // default.
        ResumePolicy::Abandon => {
            for record in interrupted {
                let id = record.id.clone();
                let saved: crate::memory::CheckpointSaved = store
                    .ask(crate::memory::SaveCheckpoint {
                        record: crate::checkpoint::abandon(record),
                    })
                    .await
                    .map_err(|e| {
                        ActonAIError::checkpoint(
                            id.clone(),
                            format!("the store did not answer the abandon write: {e}"),
                        )
                    })?;
                saved.result.map_err(|e| {
                    ActonAIError::checkpoint(
                        id.clone(),
                        format!("could not record the abandoned outcome: {e}"),
                    )
                })?;
                tracing::info!(checkpoint = %id, "abandoned an interrupted turn by policy");
            }
        }
        ResumePolicy::ResumeOnRequest => {
            if !interrupted.is_empty() {
                tracing::info!(
                    count = interrupted.len(),
                    "interrupted turns are waiting; list them with interrupted_turns() and \
                     resume the ones worth finishing"
                );
            }
        }
        // The turns themselves are picked up after launch returns, from a
        // background task holding the finished `ActonAI` handle — resuming
        // needs the providers and tools, which do not exist yet here.
        ResumePolicy::ResumeAuto => {
            if !interrupted.is_empty() {
                tracing::info!(
                    count = interrupted.len(),
                    "interrupted turns found; resuming them in the background"
                );
            }
        }
    }

    Ok(CheckpointRuntime {
        store,
        policy: config.policy,
        max_resume_attempts: config.max_resume_attempts,
    })
}

/// Lists the checkpoints in one status, through the store actor.
async fn list_checkpoints_with_status(
    store: &ActorHandle,
    status: crate::checkpoint::CheckpointStatus,
) -> Result<Vec<crate::checkpoint::CheckpointRecord>, ActonAIError> {
    let listed: crate::memory::CheckpointList = store
        .ask(crate::memory::ListCheckpoints {
            status: Some(status),
        })
        .await
        .map_err(|e| {
            ActonAIError::checkpoint_without_id(format!(
                "the store did not answer the checkpoint listing: {e}"
            ))
        })?;

    listed.result.map_err(|e| {
        ActonAIError::checkpoint_without_id(format!("could not list checkpoints: {e}"))
    })
}

/// The names of the environment variables whose value is one of `keys`.
///
/// Found by value, not by name, so it holds for a key read from a variable
/// with any name, and for the same key exported under two names. An empty
/// key, as a local provider has, matches nothing.
fn variables_holding<'a>(
    keys: impl Iterator<Item = &'a str>,
    variables: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> Vec<String> {
    let keys: Vec<&str> = keys.filter(|key| !key.is_empty()).collect();
    if keys.is_empty() {
        return Vec::new();
    }
    let mut names: Vec<String> = variables
        .filter(|(_, value)| value.to_str().is_some_and(|value| keys.contains(&value)))
        .filter_map(|(name, _)| name.into_string().ok())
        .collect();
    names.sort();
    names
}

/// What to say of a cap on the ChatGPT sign-in that no provider uses.
///
/// It is no mistake: the person may sign in later, and the cap is there
/// from the first launch with a provider on the sign-in.
fn sign_in_cap_notice(budget: &BudgetConfig) -> Option<String> {
    let (_, cap) = budget
        .shared_token_caps()
        .find(|(_, cap)| cap.providers().next().is_none())?;
    Some(format!(
        "The cap of {} tokens on your ChatGPT sign-in has nothing to count yet, because no \
         provider uses the sign-in.",
        crate::config::list::grouped(cap.limit_tokens()),
    ))
}

fn validate_budget_coverage(
    budget: &BudgetConfig,
    providers: &HashMap<String, ProviderConfig>,
    pricing: &PricingTable,
) -> Result<(), ActonAIError> {
    let unknown: Vec<&str> = budget
        .capped_providers()
        .filter(|name| !providers.contains_key(*name))
        .collect();
    if !unknown.is_empty() {
        let mut configured: Vec<&str> = providers.keys().map(String::as_str).collect();
        configured.sort_unstable();
        return Err(ActonAIError::configuration(
            "budget.providers",
            format!(
                "capped provider(s) {} are not configured, so those caps would never apply; \
                 configured providers: {}",
                quoted(&unknown),
                quoted(&configured),
            ),
        ));
    }

    let unknown: Vec<&str> = budget
        .token_capped_providers()
        .filter(|name| !providers.contains_key(*name))
        .collect();
    if !unknown.is_empty() {
        let mut configured: Vec<&str> = providers.keys().map(String::as_str).collect();
        configured.sort_unstable();
        return Err(ActonAIError::configuration(
            "budget.provider_tokens",
            format!(
                "token-capped provider(s) {} are not configured, so those caps would never \
                 apply; configured providers: {}",
                quoted(&unknown),
                quoted(&configured),
            ),
        ));
    }

    // Only a dollar cap can be blind to a provider with no price, and a
    // provider that a token cap counts is bounded by that instead.
    if budget.allow_unpriced() || !budget.has_dollar_cap() {
        return Ok(());
    }

    let mut unpriced: Vec<WithoutPrice> = Vec::new();
    // A plan has no price to configure, so it gets its own advice.
    let mut on_plan: Vec<WithoutPrice> = Vec::new();
    for (name, config) in providers {
        if pricing.get(name).is_some() || budget.is_token_capped(name) {
            continue;
        }
        let model = WithoutPrice {
            provider: name.clone(),
            service: budget.service_of(name).to_string(),
            model: config.model.clone(),
        };
        if config.provider_type.is_chatgpt_plan() {
            on_plan.push(model);
        } else {
            unpriced.push(model);
        }
    }
    if unpriced.is_empty() && on_plan.is_empty() {
        return Ok(());
    }
    for models in [&mut unpriced, &mut on_plan] {
        models.sort_unstable_by(|one, other| one.provider.cmp(&other.provider));
    }
    Err(ActonAIError::new(ActonAIErrorKind::PricesMissing {
        unpriced,
        on_plan,
    }))
}

/// What the launch probe prints when the sandbox refused the listing.
const PROBE_REFUSED: &str = "acton-ai-probe:refused";

/// Asks the sandbox whether a shell command started in `workspace` can list
/// `folder`.
///
/// Only proof counts: the command has to have run and reported the refusal
/// itself. A probe that timed out, could not start or answered anything
/// else proves nothing, so the folder is treated as within the shell's reach.
async fn shell_is_kept_out(
    factory: &Arc<dyn SandboxFactory>,
    workspace: Option<&Path>,
    folder: &Path,
) -> bool {
    let quoted = folder.to_string_lossy().replace('\'', "'\\''");
    let command = format!(
        "if ls -A -- '{quoted}' >/dev/null 2>&1; then echo acton-ai-probe:listed; \
         else echo {PROBE_REFUSED}; fi"
    );
    let answer = crate::tools::sandbox::SandboxedExecution::new(Arc::clone(factory))
        .execute_in(
            workspace,
            "bash",
            serde_json::json!({ "command": command, "timeout": 10 }),
        )
        .await;
    answer.is_ok_and(|response| probe_reports_refusal(&response))
}

/// Whether a probe's answer shows that the command ran to its end and that
/// the listing was refused.
fn probe_reports_refusal(response: &serde_json::Value) -> bool {
    response.get("success").and_then(serde_json::Value::as_bool) == Some(true)
        && response
            .get("stdout")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|out| out.lines().any(|line| line.trim() == PROBE_REFUSED))
}

/// The folders the built-in tools may reach: the workspace, or without one
/// the working directory and the system's temporary folder.
fn tool_reach(workspace: Option<&Path>) -> Vec<PathBuf> {
    workspace.map_or_else(
        || {
            std::env::current_dir()
                .into_iter()
                .chain([std::env::temp_dir()])
                .collect()
        },
        |workspace| vec![workspace.to_path_buf()],
    )
}

/// Makes `folder` and what is above it, for its owner alone where the
/// system has such a thing.
fn make_private_folder(folder: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(folder)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// The first of `roots` that `folder` is inside of, or is. Links are
/// followed on both sides, since a tool follows them too.
fn reaches(roots: &[PathBuf], folder: &Path) -> Option<PathBuf> {
    let resolved = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let folder = resolved(folder);
    roots
        .iter()
        .find(|root| folder.starts_with(resolved(root)))
        .cloned()
}

/// Whether any provider needs the ChatGPT sign-in to build its client.
#[cfg(any(feature = "tls-ring", feature = "fips"))]
fn needs_chatgpt(
    providers: &HashMap<String, ProviderConfig>,
    clients: &HashMap<String, Arc<dyn LLMClient>>,
) -> bool {
    providers
        .iter()
        .any(|(name, config)| config.provider_type.is_chatgpt_plan() && !clients.contains_key(name))
}

/// Checks that every ChatGPT provider can get a client: that the app named
/// itself for the sign-in, and that no second client would be needed.
///
/// Pure, and in name order, as [`validate_supplied_clients`] is.
fn validate_chatgpt_providers(
    providers: &HashMap<String, ProviderConfig>,
    clients: &HashMap<String, Arc<dyn LLMClient>>,
    signs_in: bool,
) -> Result<(), ActonAIError> {
    let mut names: Vec<&String> = providers.keys().collect();
    names.sort();
    for name in names {
        let config = &providers[name];
        if !config.provider_type.is_chatgpt_plan() || clients.contains_key(name) {
            continue;
        }
        if !signs_in {
            return Err(ActonAIError::configuration_with(
                format!("providers.{name}"),
                format!(
                    "provider '{name}' uses a ChatGPT plan, which needs a sign-in that this \
                     program does not offer"
                ),
                Advice {
                    in_file: None,
                    in_code: Some(
                        "Name the app and its credential folder with \
                         ActonAIBuilder::chatgpt(ChatGptApp::new(name, folder)), in a build with \
                         TLS"
                        .to_string(),
                    ),
                },
            ));
        }
        if let Some(model) = &config.fallback_model {
            return Err(ActonAIError::configuration(
                format!("providers.{name}.fallback_model"),
                format!(
                    "provider '{name}' uses a ChatGPT plan, and a fallback model '{model}' is \
                     not supported there; register that model as its own provider and name it \
                     in `failover` instead"
                ),
            ));
        }
    }
    Ok(())
}

/// Checks that every supplied client can be used as configured, and that
/// every custom configuration has a client.
///
/// Pure: takes the builder's two maps and returns a verdict. Names are
/// visited in order so the same mistake always reports the same provider.
fn validate_supplied_clients(
    providers: &HashMap<String, ProviderConfig>,
    clients: &HashMap<String, Arc<dyn LLMClient>>,
) -> Result<(), ActonAIError> {
    let mut names: Vec<&String> = providers.keys().collect();
    names.sort();
    for name in names {
        let config = &providers[name];
        let supplied = clients.contains_key(name);
        if supplied {
            if let Some(model) = &config.fallback_model {
                return Err(ActonAIError::configuration(
                    format!("providers.{name}.fallback_model"),
                    format!(
                        "provider '{name}' uses a client you supplied, and the runtime cannot \
                         build a second one for the fallback model '{model}'; register that \
                         model as its own provider and name it in with_failover() instead"
                    ),
                ));
            }
        } else if config.provider_type == crate::llm::ProviderType::Custom {
            return Err(ActonAIError::configuration(
                format!("providers.{name}"),
                format!(
                    "provider '{name}' has a custom configuration but no client; register it \
                     with provider_client(name, config, client)"
                ),
            ));
        }
    }
    Ok(())
}

/// Rejects failover and circuit-breaker settings that could not do what they
/// claim, before a single actor is spawned.
///
/// Every rule here catches a misconfiguration whose only other symptom is
/// silence on the day the primary provider dies — a chain pointing at a
/// provider nobody configured, a breaker that can never trip, a fallback model
/// identical to the one that just failed. Fail-closed at launch, exactly as
/// [`validate_budget_coverage`] does.
///
/// Pure: takes the configured providers and returns a verdict.
fn validate_failover(providers: &HashMap<String, ProviderConfig>) -> Result<(), ActonAIError> {
    // Deterministic order: a HashMap walk would report a different offender
    // each run for a config with several problems.
    let mut names: Vec<&str> = providers.keys().map(String::as_str).collect();
    names.sort_unstable();

    for name in names {
        let config = &providers[name];
        let field = format!("providers.{name}");

        let breaker = &config.circuit_breaker;
        if breaker.enabled && breaker.failure_threshold == 0 {
            return Err(ActonAIError::configuration(
                format!("{field}.circuit_breaker.failure_threshold"),
                "a threshold of 0 would open the circuit before any request had failed; \
                 use at least 1, or set `enabled = false` to switch the breaker off"
                    .to_string(),
            ));
        }
        if breaker.enabled && breaker.cooldown.is_zero() {
            return Err(ActonAIError::configuration(
                format!("{field}.circuit_breaker.cooldown_secs"),
                "a cooldown of 0 would reopen the circuit for probing immediately, which is \
                 the same as having no breaker at all; use at least 1 second, or set \
                 `enabled = false`"
                    .to_string(),
            ));
        }

        if config.fallback_model.as_deref() == Some(config.model.as_str()) {
            let fallback = &config.model;
            return Err(ActonAIError::configuration(
                format!("{field}.fallback_model"),
                format!(
                    "`{fallback}` is already this provider's model, so degrading to it on a \
                     rate limit would retry the model that was just throttled; name a \
                     different, cheaper model or drop the setting"
                ),
            ));
        }

        let mut seen: Vec<&str> = Vec::new();
        for target in &config.failover {
            if target == name {
                return Err(ActonAIError::configuration(
                    format!("{field}.failover"),
                    format!(
                        "the chain names `{name}` itself, which would re-dispatch to the \
                         provider that just failed; list only other providers"
                    ),
                ));
            }
            if seen.contains(&target.as_str()) {
                return Err(ActonAIError::configuration(
                    format!("{field}.failover"),
                    format!(
                        "`{target}` appears twice in the chain; a second attempt on the same \
                         provider would meet the same open circuit, so remove the duplicate"
                    ),
                ));
            }
            if !providers.contains_key(target.as_str()) {
                let mut configured: Vec<&str> = providers.keys().map(String::as_str).collect();
                configured.sort_unstable();
                return Err(ActonAIError::configuration(
                    format!("{field}.failover"),
                    format!(
                        "`{target}` is not a configured provider, so failing over to it would \
                         be impossible; configured providers: {}",
                        quoted(&configured),
                    ),
                ));
            }
            seen.push(target.as_str());
        }
    }

    Ok(())
}

/// Renders names as a comma-separated, backtick-quoted list.
fn quoted(names: &[&str]) -> String {
    names
        .iter()
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The actors a status report reads from.
///
/// Borrowed as a group rather than passed one by one, because they are all the
/// same thing — "everything already spawned that a status describes" — and a
/// nine-argument function is a place for two of them to be swapped by mistake.
struct IntrospectionCollaborators<'a> {
    roster: &'a roster::RosterView,
    accountant: Option<&'a ActorHandle>,
    mcp: Option<&'a crate::mcp::McpTools>,
    clock: &'a ActorHandle,
}

/// Spawns the introspection actor and binds its control socket.
///
/// The socket path is resolved here rather than at config time because the
/// default scheme needs the app name and the PID, neither of which the config
/// layer knows.
async fn start_introspection(
    runtime: &mut ActorRuntime,
    config: &crate::introspection::IntrospectionConfig,
    app_name: &str,
    admission: crate::introspection::AdmissionGate,
    collaborators: IntrospectionCollaborators<'_>,
) -> Result<IntrospectionRuntime, ActonAIError> {
    let IntrospectionCollaborators {
        roster,
        accountant,
        mcp,
        clock,
    } = collaborators;

    let socket_path = crate::introspection::resolve_socket_path(config, app_name);
    crate::introspection::server::ensure_socket_dir(&socket_path)?;

    #[cfg(all(feature = "ipc", unix))]
    {
        let sources = crate::introspection::actor::StatusSources {
            roster: Some(roster.clone()),
            accountant: accountant.cloned(),
            mcp: mcp
                .map(|mcp| {
                    mcp.servers()
                        .map(|(name, child)| (name.clone(), child.clone()))
                        .collect()
                })
                .unwrap_or_default(),
            clock: Some(clock.clone()),
            app_name: app_name.to_string(),
        };

        let handle =
            crate::introspection::IntrospectionActor::spawn(runtime, admission, sources).await;

        let listener = crate::introspection::server::start_listener(
            runtime,
            handle,
            &socket_path,
            config.socket_mode,
        )
        .await?;

        Ok(IntrospectionRuntime {
            socket_path,
            listener: std::sync::Mutex::new(Some(listener)),
        })
    }

    // Unreachable in practice: `resolve_introspection` refuses a configured
    // section without the feature, so no config ever reaches here. Written out
    // rather than `unreachable!()` so a future caller cannot turn a wiring
    // mistake into a panic in someone's production process.
    #[cfg(not(all(feature = "ipc", unix)))]
    {
        let _ = (runtime, admission, roster, accountant, mcp, clock);
        Ok(IntrospectionRuntime { socket_path })
    }
}

/// Refuses a launch whose custom tool names collide with anything.
///
/// Pure: reads the resolved built-ins, the skill-tool names, and the MCP
/// tools, and reports the first custom tool whose name is already taken —
/// by one of those, or by an earlier custom tool. Built-ins count even under
/// `manual_builtins()`, because `PromptBuilder::use_builtins()` can put them
/// on any prompt later; a name that *might* be injected is not a name a
/// custom tool can safely hold.
///
/// The prompt loop's own tool names are reserved on the same reasoning:
/// `extract()` appends [`crate::extract::STRUCTURED_OUTPUT_TOOL`] to any
/// prompt, and a conversation with the exit tool enabled appends
/// [`crate::conversation::EXIT_CONVERSATION_TOOL`]. A custom tool holding
/// either name would launch fine and then either fail every extraction at
/// call time or silently swallow the model's exit call — exactly the
/// mid-conversation discovery this check exists to prevent.
fn validate_custom_tool_names(
    custom_tools: &[crate::prompt::SharedToolSpec],
    builtins: Option<&BuiltinTools>,
    skills_configured: bool,
    mcp: Option<&crate::mcp::McpTools>,
) -> Result<(), ActonAIError> {
    let mut taken: HashMap<String, &'static str> = HashMap::new();
    taken.insert(
        crate::extract::STRUCTURED_OUTPUT_TOOL.to_string(),
        "the reserved structured-output extraction tool",
    );
    taken.insert(
        crate::conversation::EXIT_CONVERSATION_TOOL.to_string(),
        "the reserved conversation-exit tool",
    );
    if let Some(builtins) = builtins {
        for (_, config) in builtins.configs() {
            taken.insert(config.definition.name.clone(), "a built-in tool");
        }
    }
    if skills_configured {
        use crate::tools::builtins::{ActivateSkillTool, ListSkillsTool};
        taken.insert(ListSkillsTool::config().definition.name, "a skill tool");
        taken.insert(ActivateSkillTool::config().definition.name, "a skill tool");
    }
    if let Some(mcp) = mcp {
        for (_, config) in mcp.configs() {
            taken.insert(config.definition.name.clone(), "an MCP tool");
        }
    }

    for spec in custom_tools {
        let name = spec.name();
        if let Some(owner) = taken.get(name) {
            return Err(ActonAIError::configuration(
                "tools",
                format!(
                    "custom tool '{name}' collides with {owner} of the same name; \
                     rename the custom tool or drop the conflicting registration"
                ),
            ));
        }
        taken.insert(name.to_string(), "another custom tool");
    }

    Ok(())
}

/// Flips the gate to draining when `SIGTERM` arrives, and has the program end
/// when it arrives again.
///
/// Holds only the gate, never the runtime: a task holding an `ActonAI` would
/// keep the `Arc` alive for the life of the process and quietly defeat every
/// `shutdown()` the owner performed.
fn spawn_sigterm_drain(admission: crate::introspection::AdmissionGate) {
    #[cfg(unix)]
    {
        // Registered here, not inside the task: the handler has to be in
        // place when this returns, and a spawned task has not run yet.
        let mut term = match tokio::signal::unix::signal(
            tokio::signal::unix::SignalKind::terminate(),
        ) {
            Ok(stream) => stream,
            Err(error) => {
                tracing::warn!(%error, "could not install the SIGTERM handler; drain_on_sigterm is inactive");
                return;
            }
        };

        tokio::spawn(async move {
            if term.recv().await.is_none() {
                return;
            }
            let state = admission.drain();
            crate::introspection::sd_notify::notify_stopping();
            tracing::info!(%state, "SIGTERM received; no longer admitting new turns");

            // Tokio keeps the handler for as long as the program runs, so a
            // second SIGTERM would be swallowed if nobody listened for it.
            // Each runtime of the process hears it, and one of them passes it
            // on, so that it is not taken for a third.
            static PASSES_IT_ON: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
            let _passes_it_on = PASSES_IT_ON.lock().await;
            while term.recv().await.is_some() {
                crate::ending::asked_again();
            }
        });
    }

    #[cfg(not(unix))]
    let _ = admission;
}

/// What is known about a provider's context window before its server is
/// asked.
#[derive(Debug, Clone)]
struct WindowSeed {
    /// The model, which the token estimator is chosen for.
    model: String,
    /// The most the provider asks the model to write, which the window has
    /// to leave room for.
    completion_tokens: usize,
    /// What the built-in table says the model takes at this endpoint.
    catalog: Option<ModelLimits>,
    /// The same for the fallback model: `None` with no fallback model,
    /// `Some(None)` with one the table does not know.
    fallback_catalog: Option<Option<ModelLimits>>,
    /// Whether the provider's server takes the window on each request, as
    /// Ollama's own API does. Such a provider is always asked: it is how
    /// the model comes to be loaded with the window the runtime trims to.
    sized_per_request: bool,
    /// The fallback model.
    fallback_model: Option<String>,
    /// The reasoning effort the provider is configured with, which the
    /// server may say the model lacks.
    effort: Option<crate::llm::ReasoningEffort>,
}

/// The setting a client refused, and why.
fn setting_refused(error: crate::llm::LLMError) -> (String, String) {
    match error.kind {
        crate::llm::LLMErrorKind::InvalidConfig { field, reason } => (field, reason),
        _ => ("settings".to_string(), error.to_string()),
    }
}

/// What becomes of the reasoning effort a provider is configured with.
#[derive(Default)]
struct CheckedEffort {
    /// What the person is told, where it is not sent as it is.
    notices: Vec<String>,
    /// Whether the model takes none, so that it is not sent at all.
    left_out: bool,
}

impl CheckedEffort {
    /// Checks the effort of `config` against the levels its service is
    /// known to hold a model to.
    fn of(provider: &str, config: &ProviderConfig) -> Result<Self, ActonAIError> {
        let Some(effort) = config.sampling.reasoning_effort else {
            return Ok(Self::default());
        };
        let known = |model| (model, config.certain_efforts(model, None));
        let fallback = config.fallback_model.as_deref().map(known);
        Self::against(provider, effort, known(&config.model), fallback)
    }

    fn against(
        provider: &str,
        effort: crate::llm::ReasoningEffort,
        model: acton_llm::ModelEfforts<'_>,
        fallback: Option<acton_llm::ModelEfforts<'_>>,
    ) -> Result<Self, ActonAIError> {
        let notices =
            acton_llm::check_configured_effort(effort, model, fallback).map_err(|error| {
                ActonAIError::configuration(
                    format!("providers.{provider}.reasoning_effort"),
                    crate::providers::effort_reason(&error),
                )
            })?;
        Ok(Self {
            notices,
            left_out: model.1.is_some_and(acton_llm::takes_no_effort),
        })
    }
}

impl WindowSeed {
    fn of(config: &ProviderConfig) -> Self {
        Self {
            model: config.model.clone(),
            completion_tokens: config.max_tokens as usize,
            catalog: config.catalog_limits(&config.model),
            fallback_catalog: config
                .fallback_model
                .as_deref()
                .map(|model| config.catalog_limits(model)),
            sized_per_request: matches!(
                config.provider_type,
                acton_llm::ProviderType::Ollama { .. }
            ),
            fallback_model: config.fallback_model.clone(),
            effort: config.sampling.reasoning_effort,
        }
    }

    /// Checks the configured reasoning effort against the levels the server
    /// said its models take.
    fn check_effort(
        &self,
        provider: &str,
        described: &ModelDescription,
    ) -> Result<CheckedEffort, ActonAIError> {
        let Some(effort) = self.effort else {
            return Ok(CheckedEffort::default());
        };
        let fallback = self.fallback_model.as_deref();
        CheckedEffort::against(
            provider,
            effort,
            (&self.model, described.reasoning_efforts.as_deref()),
            fallback.map(|model| (model, described.fallback_reasoning_efforts.as_deref())),
        )
    }

    /// Whether only the server can say how much this provider takes.
    const fn needs_asking(&self) -> bool {
        self.catalog.is_none() || matches!(self.fallback_catalog, Some(None))
    }

    /// The limits to size the window by, and where they came from.
    ///
    /// The table is believed before the server only because it is free:
    /// both describe the same model at the same endpoint. A provider with a
    /// fallback model sends the same history to either, so its window is the
    /// narrower of the two when both are known.
    fn limits(
        &self,
        described: Option<&ModelDescription>,
    ) -> Option<(ModelLimits, ContextWindowSource)> {
        let (limits, source) = self
            .catalog
            .map(|limits| (limits, ContextWindowSource::Catalog))
            .or_else(|| {
                described
                    .and_then(|described| described.limits)
                    .map(|limits| (limits, ContextWindowSource::Server))
            })?;
        let fallback = self.fallback_catalog.and_then(|catalog| {
            catalog.or_else(|| described.and_then(|described| described.fallback_limits))
        });
        Some((
            fallback.map_or(limits, |fallback| limits.narrowest(fallback)),
            source,
        ))
    }
}

/// What the builder and the configuration file say about context windows.
struct WindowSettings<'a> {
    /// A window handed to the builder, which every provider then uses.
    override_window: Option<ContextWindow>,
    /// Whether the builder opted out of windows altogether.
    disabled: bool,
    /// The `[context]` section.
    context_config: Option<&'a crate::config::ContextFileConfig>,
    /// `context_window_tokens`, by provider.
    per_provider_tokens: &'a HashMap<String, usize>,
    /// How long a provider's server may take to describe its model.
    wait: Duration,
}

impl WindowSettings<'_> {
    /// Whether a setting already fixes the size of `provider`'s window.
    fn settles(&self, provider: &str) -> bool {
        self.override_window.is_some()
            || self.disabled
            || self.per_provider_tokens.contains_key(provider)
            || self
                .context_config
                .is_some_and(|context| context.max_tokens.is_some())
    }

    /// The size the user set for `provider`'s window, by whichever setting
    /// wins. `None` when they set none, and when windows are off.
    fn wanted(&self, provider: &str) -> Option<usize> {
        if self.disabled && self.override_window.is_none() {
            return None;
        }
        self.override_window
            .as_ref()
            .map(|window| window.config().max_tokens)
            .or_else(|| self.per_provider_tokens.get(provider).copied())
            .or_else(|| self.context_config.and_then(|context| context.max_tokens))
    }

    /// Whether `provider` is asked about its model before the runtime
    /// starts.
    fn asks(&self, provider: &str, seed: &WindowSeed) -> bool {
        if seed.sized_per_request {
            // With windows off nothing is trimmed, so there is nothing for
            // the server's window to agree with.
            self.override_window.is_some() || !self.disabled
        } else {
            !self.settles(provider) && seed.needs_asking()
        }
    }
}

/// Resolves every provider's [`ContextWindow`] at [`ActonAIBuilder::launch`]
/// time.
///
/// A provider whose window no setting fixes and whose model the built-in
/// table does not know is asked what its server says, all such providers at
/// once. This is the one place launch waits on a model server: without the
/// answer the first request cannot be sized. A server that does not answer
/// in time is one that does not say.
///
/// A provider whose server takes the window on each request is asked
/// whatever is set, with the window the user set if they set one: asking is
/// what loads the model with it.
///
/// # Errors
///
/// Returns [`ActonAIError::configuration`] naming the provider when its
/// model cannot have the window the user set, or when its server is not the
/// kind the provider is configured for. Starting anyway would send prompts
/// the server cuts without saying so.
async fn resolve_context_windows(
    settings: WindowSettings<'_>,
    seeds: HashMap<String, WindowSeed>,
    providers: &HashMap<String, ActorHandle>,
    earlier: Vec<(String, Vec<String>)>,
    announcer: &Announcer,
) -> Result<ResolvedWindows, ActonAIError> {
    let asked = seeds
        .iter()
        .filter(|(name, seed)| settings.asks(name, seed))
        .filter_map(|(name, seed)| Some((name.clone(), seed, providers.get(name)?.clone())))
        .map(|(name, seed, provider)| {
            let wanted = settings.wanted(&name);
            let wait = settings.wait;
            async move {
                let described =
                    describe_model(&provider, &name, seed, wanted, wait, announcer).await;
                (name, (wanted, described))
            }
        });
    let answers: HashMap<String, (Option<usize>, Option<ModelDescription>)> =
        futures::future::join_all(asked).await.into_iter().collect();
    let described: HashMap<String, Option<ModelDescription>> = answers
        .iter()
        .map(|(name, (_, answer))| (name.clone(), answer.clone()))
        .collect();
    let asked: HashMap<String, limits::Asked> = answers
        .into_iter()
        .map(|(name, (wanted, answer))| (name, limits::Asked { wanted, answer }))
        .collect();
    let mut notices: HashMap<String, Vec<String>> = HashMap::new();
    for (name, earlier) in earlier {
        for notice in &earlier {
            announcer.notice(&name, notice);
        }
        notices.entry(name).or_default().extend(earlier);
    }

    for (name, described) in &described {
        let Some(described) = described else {
            continue;
        };
        if let Some(refusal) = &described.refusal {
            return Err(ActonAIError::configuration(
                format!("providers.{name}"),
                refusal.clone(),
            ));
        }
        let effort = match seeds.get(name) {
            Some(seed) => seed.check_effort(name, described)?.notices,
            None => Vec::new(),
        };
        for notice in effort.iter().chain(&described.notices) {
            announcer.notice(name, notice);
            notices
                .entry(name.clone())
                .or_default()
                .push(notice.clone());
        }
    }

    // A provider that names the window on each request and did not answer
    // in time may still settle a size of its own. It is told the size the
    // runtime starts with, so the two cannot differ.
    let unanswered: Vec<String> = described
        .iter()
        .filter(|(name, described)| {
            described.is_none() && seeds.get(*name).is_some_and(|seed| seed.sized_per_request)
        })
        .map(|(name, _)| name.clone())
        .collect();

    let mut small: Vec<(String, String)> = Vec::new();
    let windows: HashMap<String, (ContextWindow, ContextWindowSource)> = seeds
        .iter()
        .filter_map(|(name, seed)| {
            let name = name.clone();
            let discovered = seed.limits(described.get(&name).and_then(Option::as_ref));
            let (window, source) = resolve_context_window(
                settings.override_window.clone(),
                settings.disabled,
                settings.context_config,
                settings.per_provider_tokens.get(&name).copied(),
                seed,
                discovered,
            )?;
            let config = window.config();
            if let Some(notice) =
                crate::memory::small_window_notice(&name, &seed.model, &window, source)
            {
                small.push((name.clone(), notice));
            }
            tracing::info!(
                provider = %name,
                model = %seed.model,
                max_tokens = config.max_tokens,
                reserved_for_response = config.reserved_for_response,
                available_tokens = window.available_tokens(),
                source = %source,
                strategy = ?config.truncation_strategy,
                estimator = window.estimator_name(),
                "context window resolved",
            );
            Some((name, (window, source)))
        })
        .collect();

    for name in unanswered {
        let (Some(provider), Some((window, _))) = (providers.get(&name), windows.get(&name)) else {
            continue;
        };
        let tokens = window.config().max_tokens;
        let notice = format!(
            "The provider's server did not settle a context window in time, so the model is \
             asked for the {tokens} tokens this session starts with. Set \
             `context_window_tokens` on the provider to choose the size."
        );
        announcer.notice(&name, &notice);
        notices.entry(name.clone()).or_default().push(notice);
        provider.send(HoldWindow { tokens }).await;
    }
    for (name, notice) in small {
        announcer.notice(&name, &notice);
        notices.entry(name).or_default().push(notice);
    }
    Ok(ResolvedWindows {
        windows,
        notices,
        seeds,
        asked,
    })
}

/// What [`resolve_context_windows`] settles for a launch.
struct ResolvedWindows {
    /// Each provider's window and where its size came from.
    windows: HashMap<String, (ContextWindow, ContextWindowSource)>,
    /// What was announced about each provider's window on the way.
    notices: HashMap<String, Vec<String>>,
    /// What was known about each provider before its server was asked.
    seeds: HashMap<String, WindowSeed>,
    /// What each server that was asked said.
    asked: HashMap<String, limits::Asked>,
}

/// How long a provider may take to describe its model before the wait is
/// announced.
const SLOW_DESCRIPTION: Duration = Duration::from_secs(2);

/// Asks a provider what its model takes, and says so when the answer is slow.
///
/// A local server can take a minute: Ollama loads the model before it can
/// say what the model is loaded with. A launch that sits silent that long
/// looks hung, so the wait is logged where the user will see it.
async fn describe_model(
    provider: &ActorHandle,
    name: &str,
    seed: &WindowSeed,
    wanted: Option<usize>,
    wait: Duration,
    announcer: &Announcer,
) -> Option<ModelDescription> {
    let ask = provider.ask_with_timeout(DescribeModel::wanting(wanted), wait);
    tokio::pin!(ask);
    if let Ok(answer) = tokio::time::timeout(SLOW_DESCRIPTION, &mut ask).await {
        return answer.ok();
    }
    announcer.waiting(
        name,
        &seed.model,
        &waiting_text(&seed.model, seed.sized_per_request),
    );
    ask.await.ok()
}

/// What a launch says while it waits for a provider's server.
fn waiting_text(model: &str, sized_per_request: bool) -> String {
    if sized_per_request {
        format!(
            "Waiting for the provider's server to load {model} with its context window, which \
             can take a minute the first time."
        )
    } else {
        format!(
            "Waiting for the provider's server to say how much context {model} has. A local \
             server may be loading the model first, which can take a minute. Set \
             `context_window_tokens` on the provider to skip this."
        )
    }
}

/// Resolves one provider's [`ContextWindow`].
///
/// Precedence (highest to lowest):
/// 1. `builder.context_window_override` (explicit API call).
/// 2. `builder.context_window_disabled` (explicit opt-out) → `None`.
/// 3. Per-provider `context_window_tokens`.
/// 4. `[context] max_tokens` from TOML.
/// 5. What is known about the model: the built-in table for a hosted
///    model, else what the provider's server said.
/// 6. [`ContextWindowConfig::default`] (8192), for a model nothing is known
///    about. Small on purpose: assuming too large a window gets requests
///    refused, or cut silently by a local server.
///
/// Whatever the user set wins over anything discovered.
///
/// The estimator is selected from the model name via
/// [`TiktokenEstimator::for_model`], which falls back to `cl100k_base` for
/// unknown models.
fn resolve_context_window(
    override_window: Option<ContextWindow>,
    disabled: bool,
    context_config: Option<&crate::config::ContextFileConfig>,
    per_provider_tokens: Option<usize>,
    seed: &WindowSeed,
    discovered: Option<(ModelLimits, ContextWindowSource)>,
) -> Option<(ContextWindow, ContextWindowSource)> {
    use crate::memory::{ContextWindowConfig, TiktokenEstimator, TokenEstimator};

    if let Some(window) = override_window {
        return Some((window, ContextWindowSource::Builder));
    }
    if disabled {
        return None;
    }

    let default_cfg = ContextWindowConfig::default();

    let configured = per_provider_tokens
        .map(|tokens| (tokens, ContextWindowSource::ProviderSetting))
        .or_else(|| {
            context_config
                .and_then(|context| context.max_tokens)
                .map(|tokens| (tokens, ContextWindowSource::ContextSetting))
        });
    // A cap on the prompt alone belongs to the discovered limits. A window
    // the user sized is theirs to size completely.
    let (max_tokens, source, prompt_cap) = match (configured, discovered) {
        (Some((tokens, source)), _) => (tokens, source, None),
        (None, Some((limits, source))) => (limits.context_tokens, source, limits.input_tokens),
        (None, None) => (default_cfg.max_tokens, ContextWindowSource::Default, None),
    };

    // The providers enforce `prompt + completion <= window`. A window with
    // room to spare reserves the full completion the provider is configured
    // for. A small one reserves a share, so that a completion cap that
    // rivals it cannot starve the prompt, and each request then asks for no
    // more than its prompt leaves: see `ContextWindow::reply_room`.
    let reserved_for_response = context_config
        .and_then(|c| c.reserved_for_response)
        .unwrap_or_else(|| crate::memory::reply_reserve(seed.completion_tokens, max_tokens));

    let strategy = context_config
        .and_then(|c| c.strategy.as_deref())
        .and_then(crate::config::parse_truncation_strategy)
        .unwrap_or(default_cfg.truncation_strategy);

    let config = ContextWindowConfig {
        max_tokens,
        truncation_strategy: strategy,
        reserved_for_response,
        tokens_per_char: default_cfg.tokens_per_char,
    };

    let estimator: Arc<dyn TokenEstimator> = Arc::new(TiktokenEstimator::for_model(&seed.model));

    let window = ContextWindow::new(config).with_estimator(estimator);
    let window = match prompt_cap {
        Some(cap) => window.with_prompt_cap(cap),
        None => window,
    };
    Some((window, source))
}

/// Resolves the runtime compaction policy at [`ActonAIBuilder::launch`] time.
///
/// Precedence (highest to lowest):
/// 1. [`ActonAIBuilder::compaction`] (explicit API call) → on.
/// 2. [`ActonAIBuilder::without_compaction`] (explicit opt-out) → off.
/// 3. `auto_compact` under `[context]` in TOML → on or off as written.
/// 4. Nothing said → on where the window's size is known and large enough,
///    with whatever threshold and turn count the TOML sets.
///
/// # Errors
///
/// Returns [`ActonAIError::configuration`] naming the offending key when a
/// TOML value is out of range. Launch fails rather than silently falling back
/// to a default: an operator who wrote `compact_threshold = 80` meant
/// something, and quietly compacting at 0.8 instead would hide the mistake.
fn resolve_compaction(
    override_config: Option<crate::memory::CompactionConfig>,
    disabled: bool,
    context_config: Option<&crate::config::ContextFileConfig>,
) -> Result<CompactionPolicy, ActonAIError> {
    if let Some(config) = override_config {
        return Ok(CompactionPolicy::On(config));
    }
    let asked = context_config.and_then(|section| section.auto_compact);
    if disabled || asked == Some(false) {
        return Ok(CompactionPolicy::Off);
    }

    let config = context_config
        .map(crate::config::ContextFileConfig::compaction_settings)
        .transpose()
        .map_err(|error| ActonAIError::configuration("context", error.to_string()))?
        .unwrap_or_default();
    let policy = if asked == Some(true) {
        CompactionPolicy::On(config)
    } else {
        CompactionPolicy::WhereWindowAllows(config)
    };
    tracing::info!(
        threshold = %config.threshold,
        keep_recent_turns = %config.keep_recent_turns,
        everywhere = asked == Some(true),
        "auto-compaction enabled",
    );
    Ok(policy)
}

/// Whether the prompt loop summarizes a history that nears its window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CompactionPolicy {
    /// Refused, in code or with `auto_compact = false`.
    Off,
    /// Asked for: applies wherever there is a window.
    On(crate::memory::CompactionConfig),
    /// Nothing was said: applies where the window's size is known and large
    /// enough for a summary to pay for itself. Against a small window, the
    /// default for an unknown model included, it would summarize every few
    /// rounds, and each summary is a paid request.
    WhereWindowAllows(crate::memory::CompactionConfig),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sandbox that never comes up, as on a system that cannot start one.
    #[derive(Debug)]
    struct NoSandbox;

    impl SandboxFactory for NoSandbox {
        fn create(&self) -> crate::tools::sandbox::SandboxFactoryFuture {
            Box::pin(async {
                Err(crate::tools::ToolError::sandbox_error(
                    "the probe timed out",
                ))
            })
        }
    }

    #[tokio::test]
    async fn a_probe_that_fails_or_proves_nothing_does_not_count_as_held() {
        let folder = Path::new("/nowhere/sign-in");

        let failing: Arc<dyn SandboxFactory> = Arc::new(NoSandbox);
        assert!(
            !shell_is_kept_out(&failing, None, folder).await,
            "a probe that errored or timed out proves nothing"
        );

        // Answers without confining anything, and without the marker.
        let unconfined: Arc<dyn SandboxFactory> =
            Arc::new(crate::tools::sandbox::StubSandboxFactory::new());
        assert!(
            !shell_is_kept_out(&unconfined, None, folder).await,
            "an answer without the refusal marker proves nothing"
        );
    }

    #[test]
    fn only_a_command_that_ran_and_was_refused_shows_the_folder_is_held() {
        let refused = serde_json::json!({ "success": true, "stdout": "acton-ai-probe:refused\n" });
        assert!(probe_reports_refusal(&refused));

        for unproven in [
            serde_json::json!({ "success": true, "stdout": "acton-ai-probe:listed\n" }),
            serde_json::json!({ "success": false, "stdout": "acton-ai-probe:refused\n" }),
            serde_json::json!({ "success": false, "stdout": "", "stderr": "timed out" }),
            serde_json::json!({ "success": true, "stdout": "" }),
            serde_json::json!({ "status": "stub" }),
        ] {
            assert!(!probe_reports_refusal(&unproven), "{unproven}");
        }
    }

    #[test]
    fn a_sign_in_inside_what_the_tools_reach_is_found() {
        let home = tempfile::tempdir().expect("a temporary folder");
        let project = home.path().join("project");
        let credentials = home.path().join(".config/acton-ai/chatgpt");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&credentials).unwrap();

        assert_eq!(reaches(std::slice::from_ref(&project), &credentials), None);
        assert_eq!(
            reaches(&[project.clone(), home.path().to_path_buf()], &credentials),
            Some(home.path().to_path_buf())
        );
        assert_eq!(
            reaches(std::slice::from_ref(&credentials), &credentials),
            Some(credentials.clone()),
            "the folder itself counts"
        );
        // A name that only starts the same is another folder.
        assert_eq!(reaches(&[home.path().join(".conf")], &credentials), None);
        assert_eq!(tool_reach(Some(&project)), vec![project]);
        assert!(tool_reach(None).contains(&std::env::temp_dir()));
    }

    /// The system prompt says how the agent must behave, so history that
    /// outgrows the window must not push it out unless the user chose that.
    #[test]
    fn an_unset_strategy_keeps_the_system_prompt() {
        use crate::memory::TruncationStrategy;

        let seed = WindowSeed::of(&ProviderConfig::custom("test-model"));
        let strategy = |config: Option<&crate::config::ContextFileConfig>| {
            resolve_context_window(None, false, config, None, &seed, None)
                .map(|(window, _)| window.config().truncation_strategy)
        };
        assert_eq!(
            strategy(None),
            Some(TruncationStrategy::KeepSystemAndRecent)
        );

        let chosen = crate::config::ContextFileConfig {
            strategy: Some("keep-recent".to_string()),
            ..Default::default()
        };
        assert_eq!(
            strategy(Some(&chosen)),
            Some(TruncationStrategy::KeepRecent)
        );
    }

    #[test]
    fn the_variables_that_hold_a_provider_key_are_found_by_value() {
        let os = |text: &str| std::ffi::OsString::from(text);
        let variables = vec![
            (os("PATH"), os("/usr/bin")),
            (os("MY_GATEWAY_KEY"), os("sk-live-1")),
            (os("ANTHROPIC_API_KEY"), os("sk-live-1")),
            (os("OTHER_KEY"), os("sk-live-2")),
            (os("EMPTY"), os("")),
        ];

        // A local provider's empty key matches nothing, least of all every
        // empty variable.
        let found = variables_holding(["sk-live-1", ""].into_iter(), variables.clone().into_iter());
        assert_eq!(found, ["ANTHROPIC_API_KEY", "MY_GATEWAY_KEY"]);

        let none = variables_holding([""].into_iter(), variables.into_iter());
        assert!(none.is_empty(), "{none:?}");
    }
    use crate::llm::CircuitBreakerConfig;

    /// Builds a provider map from `(name, config)` pairs.
    fn provider_map(entries: Vec<(&str, ProviderConfig)>) -> HashMap<String, ProviderConfig> {
        entries
            .into_iter()
            .map(|(name, config)| (name.to_string(), config))
            .collect()
    }

    /// The validator's message for a config it should reject.
    fn failover_rejection(providers: &HashMap<String, ProviderConfig>) -> String {
        let err = validate_failover(providers)
            .expect_err("validate_failover accepted a configuration it should have rejected");
        err.to_string()
    }

    #[test]
    fn validate_failover_accepts_providers_with_no_chains() {
        let providers = provider_map(vec![
            ("primary", ProviderConfig::ollama("llama3.2")),
            ("backup", ProviderConfig::ollama("qwen3")),
        ]);
        assert!(validate_failover(&providers).is_ok());
    }

    #[test]
    fn validate_failover_accepts_a_chain_naming_configured_providers() {
        let providers = provider_map(vec![
            (
                "primary",
                ProviderConfig::ollama("llama3.2").with_failover(["backup", "last-resort"]),
            ),
            ("backup", ProviderConfig::ollama("qwen3")),
            ("last-resort", ProviderConfig::ollama("phi4")),
        ]);
        assert!(validate_failover(&providers).is_ok());
    }

    #[test]
    fn validate_failover_rejects_a_chain_naming_an_unconfigured_provider() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2").with_failover(["typo"]),
        )]);
        let message = failover_rejection(&providers);
        assert!(message.contains("providers.primary.failover"), "{message}");
        assert!(message.contains("`typo`"), "{message}");
        // The remedy is only actionable if it says what *is* configured.
        assert!(message.contains("`primary`"), "{message}");
    }

    #[test]
    fn validate_failover_rejects_a_chain_naming_itself() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2").with_failover(["primary"]),
        )]);
        let message = failover_rejection(&providers);
        assert!(message.contains("providers.primary.failover"), "{message}");
        assert!(message.contains("itself"), "{message}");
    }

    #[test]
    fn validate_failover_rejects_a_duplicated_chain_entry() {
        let providers = provider_map(vec![
            (
                "primary",
                ProviderConfig::ollama("llama3.2").with_failover(["backup", "backup"]),
            ),
            ("backup", ProviderConfig::ollama("qwen3")),
        ]);
        let message = failover_rejection(&providers);
        assert!(message.contains("twice"), "{message}");
        assert!(message.contains("`backup`"), "{message}");
    }

    #[test]
    fn validate_failover_rejects_a_zero_failure_threshold() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2").with_circuit_breaker(CircuitBreakerConfig::new(
                0,
                std::time::Duration::from_secs(30),
            )),
        )]);
        let message = failover_rejection(&providers);
        assert!(
            message.contains("providers.primary.circuit_breaker.failure_threshold"),
            "{message}"
        );
    }

    #[test]
    fn validate_failover_rejects_a_zero_cooldown() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2")
                .with_circuit_breaker(CircuitBreakerConfig::new(3, std::time::Duration::ZERO)),
        )]);
        let message = failover_rejection(&providers);
        assert!(
            message.contains("providers.primary.circuit_breaker.cooldown_secs"),
            "{message}"
        );
    }

    #[test]
    fn validate_failover_ignores_breaker_numbers_when_the_breaker_is_off() {
        // A disabled breaker never consults either number, so nonsense in them
        // is inert rather than a launch failure.
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2")
                .with_circuit_breaker(CircuitBreakerConfig::new(0, std::time::Duration::ZERO))
                .without_circuit_breaker(),
        )]);
        assert!(validate_failover(&providers).is_ok());
    }

    #[test]
    fn validate_failover_rejects_a_fallback_model_equal_to_the_primary_model() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2").with_fallback_model("llama3.2"),
        )]);
        let message = failover_rejection(&providers);
        assert!(
            message.contains("providers.primary.fallback_model"),
            "{message}"
        );
        assert!(message.contains("`llama3.2`"), "{message}");
    }

    #[test]
    fn validate_failover_accepts_a_distinct_fallback_model() {
        let providers = provider_map(vec![(
            "primary",
            ProviderConfig::ollama("llama3.2").with_fallback_model("llama3.2:1b"),
        )]);
        assert!(validate_failover(&providers).is_ok());
    }

    #[test]
    fn validate_failover_reports_the_same_offender_across_runs() {
        // Two broken providers, one HashMap: without a sorted walk the reported
        // offender would depend on hash order and the error would flap.
        let providers = provider_map(vec![
            (
                "alpha",
                ProviderConfig::ollama("llama3.2").with_failover(["nope"]),
            ),
            (
                "zulu",
                ProviderConfig::ollama("qwen3").with_failover(["nope"]),
            ),
        ]);
        let first = failover_rejection(&providers);
        assert!(first.contains("providers.alpha.failover"), "{first}");
        for _ in 0..8 {
            assert_eq!(failover_rejection(&providers), first);
        }
    }

    #[test]
    fn builder_default_has_no_provider() {
        let builder = ActonAIBuilder::default();
        assert!(builder.providers.is_empty());
        assert!(builder.app_name.is_none());
    }

    #[test]
    fn builder_app_name_sets_name() {
        let builder = ActonAI::builder().app_name("test-app");
        assert_eq!(builder.app_name, Some("test-app".to_string()));
    }

    #[test]
    fn builder_ollama_sets_provider() {
        let builder = ActonAI::builder().ollama("llama3.2");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.model, "llama3.2");
        assert!(config.api_key.is_empty());
    }

    #[test]
    fn builder_ollama_at_sets_custom_url() {
        let builder = ActonAI::builder().ollama_at("http://custom:11434/v1", "llama3.2");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.model, "llama3.2");
        // The address names the server, in whichever form it was written.
        assert_eq!(config.base_url, "http://custom:11434");
        assert_eq!(
            config.provider_type,
            crate::llm::ProviderType::ollama_at("http://custom:11434")
        );
    }

    #[test]
    fn builder_anthropic_sets_provider() {
        let builder = ActonAI::builder().anthropic("sk-ant-test");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.api_key, "sk-ant-test");
        assert!(config.model.contains("claude"));
    }

    #[test]
    fn builder_anthropic_model_sets_custom_model() {
        let builder = ActonAI::builder().anthropic_model("sk-ant-test", "claude-3-haiku");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.api_key, "sk-ant-test");
        assert_eq!(config.model, "claude-3-haiku");
    }

    #[test]
    fn builder_openai_sets_provider() {
        let builder = ActonAI::builder().openai("sk-test");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.api_key, "sk-test");
        assert!(config.model.contains("gpt"));
    }

    #[test]
    fn builder_openai_model_sets_custom_model() {
        let builder = ActonAI::builder().openai_model("sk-test", "gpt-4-turbo");
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.api_key, "sk-test");
        assert_eq!(config.model, "gpt-4-turbo");
    }

    #[test]
    fn builder_provider_sets_custom_config() {
        let custom_config =
            ProviderConfig::openai_compatible("http://custom:8080/v1", "custom-model");
        let builder = ActonAI::builder().provider(custom_config);
        assert!(!builder.providers.is_empty());

        let config = builder.providers.get(DEFAULT_PROVIDER_NAME).unwrap();
        assert_eq!(config.model, "custom-model");
        assert_eq!(config.base_url, "http://custom:8080/v1");
    }

    #[tokio::test]
    async fn launch_fails_without_provider() {
        let result = ActonAI::builder().app_name("test").launch().await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.is_configuration());
        assert!(err.to_string().contains("provider"));
    }

    #[test]
    fn with_builtins_enables_auto_builtins() {
        let builder = ActonAI::builder().with_builtins();
        assert!(builder.is_auto_builtins());
    }

    #[test]
    fn with_builtin_tools_enables_auto_builtins() {
        let builder = ActonAI::builder().with_builtin_tools(&["bash", "read_file"]);
        assert!(builder.is_auto_builtins());
    }

    #[test]
    fn manual_builtins_disables_auto_builtins() {
        let builder = ActonAI::builder().with_builtins().manual_builtins();
        assert!(!builder.is_auto_builtins());
    }

    #[test]
    fn default_builder_has_no_auto_builtins() {
        let builder = ActonAI::builder();
        assert!(!builder.is_auto_builtins());
    }

    // Multi-provider tests
    #[test]
    fn builder_provider_named_adds_named_provider() {
        let builder = ActonAI::builder()
            .provider_named("claude", ProviderConfig::anthropic("sk-test"))
            .provider_named("local", ProviderConfig::ollama("qwen2.5:7b"));

        assert_eq!(builder.providers.len(), 2);
        assert!(builder.providers.contains_key("claude"));
        assert!(builder.providers.contains_key("local"));
    }

    #[test]
    fn builder_default_provider_sets_name() {
        let builder = ActonAI::builder()
            .provider_named("claude", ProviderConfig::anthropic("sk-test"))
            .default_provider("claude");

        assert_eq!(builder.default_provider_name, Some("claude".to_string()));
    }

    #[test]
    fn resolve_default_single_provider() {
        let builder = ActonAI::builder().provider_named("only-one", ProviderConfig::ollama("test"));

        let name = builder.resolve_default_provider_name().unwrap();
        assert_eq!(name, "only-one");
    }

    #[test]
    fn resolve_default_explicit() {
        let builder = ActonAI::builder()
            .provider_named("a", ProviderConfig::ollama("test-a"))
            .provider_named("b", ProviderConfig::ollama("test-b"))
            .default_provider("b");

        let name = builder.resolve_default_provider_name().unwrap();
        assert_eq!(name, "b");
    }

    #[test]
    fn resolve_default_uses_default_name() {
        let builder = ActonAI::builder()
            .ollama("test") // Registers as "default"
            .provider_named("other", ProviderConfig::anthropic("sk-test"));

        let name = builder.resolve_default_provider_name().unwrap();
        assert_eq!(name, DEFAULT_PROVIDER_NAME);
    }

    #[test]
    fn resolve_default_fails_multiple_no_explicit() {
        let builder = ActonAI::builder()
            .provider_named("a", ProviderConfig::ollama("test-a"))
            .provider_named("b", ProviderConfig::ollama("test-b"));

        let result = builder.resolve_default_provider_name();
        assert!(result.is_err());
    }

    #[test]
    fn resolve_default_fails_invalid_name() {
        let builder = ActonAI::builder()
            .provider_named("actual", ProviderConfig::ollama("test"))
            .default_provider("nonexistent");

        let result = builder.resolve_default_provider_name();
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("nonexistent"));
    }

    // max_tool_rounds cascade tests:
    // constant (DEFAULT_MAX_TOOL_ROUNDS) → [defaults] TOML → builder override
    // → per-prompt PromptBuilder.max_tool_rounds() (not exercised here — that
    // path is a trivial setter covered in prompt.rs).

    #[tokio::test]
    async fn default_max_tool_rounds_falls_back_to_constant() {
        let runtime = ActonAI::builder()
            .ollama("test")
            .launch()
            .await
            .expect("launch");

        assert_eq!(
            runtime.default_max_tool_rounds(),
            crate::prompt::DEFAULT_MAX_TOOL_ROUNDS
        );

        let prompt = runtime.prompt("hi");
        assert_eq!(
            prompt.current_max_tool_rounds(),
            crate::prompt::DEFAULT_MAX_TOOL_ROUNDS
        );
    }

    #[tokio::test]
    async fn builder_max_tool_rounds_is_applied_to_runtime_and_prompts() {
        let runtime = ActonAI::builder()
            .ollama("test")
            .max_tool_rounds(42)
            .launch()
            .await
            .expect("launch");

        assert_eq!(runtime.default_max_tool_rounds(), 42);
        assert_eq!(runtime.prompt("hi").current_max_tool_rounds(), 42);
    }

    #[tokio::test]
    async fn toml_defaults_max_tool_rounds_is_applied() {
        let config = crate::config::ActonAIConfig::new()
            .with_provider("ollama", crate::config::NamedProviderConfig::ollama("test"))
            .with_default_provider("ollama");
        // Inject the [defaults] block manually.
        let config = crate::config::ActonAIConfig {
            defaults: Some(crate::config::ActonAIDefaults::new().with_max_tool_rounds(33)),
            ..config
        };

        let runtime = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        assert_eq!(runtime.default_max_tool_rounds(), 33);
    }

    #[tokio::test]
    async fn the_tool_timeout_comes_from_the_builder_then_the_file() {
        let launch = |builder: ActonAIBuilder, seconds: u64| {
            let config = crate::config::ActonAIConfig {
                defaults: Some(
                    crate::config::ActonAIDefaults::new().with_tool_timeout_secs(seconds),
                ),
                ..crate::config::ActonAIConfig::new()
                    .with_provider("ollama", crate::config::NamedProviderConfig::ollama("test"))
                    .with_default_provider("ollama")
            };
            builder.apply_config(config).expect("apply_config").launch()
        };

        let from_file = launch(ActonAI::builder(), 45).await.expect("launch");
        assert_eq!(
            from_file.default_tool_timeout(),
            Some(Duration::from_secs(45))
        );

        let builder = ActonAI::builder().tool_timeout(Duration::from_secs(7));
        let from_builder = launch(builder, 45).await.expect("launch");
        assert_eq!(
            from_builder.default_tool_timeout(),
            Some(Duration::from_secs(7))
        );

        // Zero is how a file says "no limit".
        let unlimited = launch(ActonAI::builder(), 0).await.expect("launch");
        assert_eq!(unlimited.default_tool_timeout(), None);
    }

    #[tokio::test]
    async fn rounds_for_when_nobody_set_any_give_way_to_the_file() {
        for (set, rounds) in [(None, 200), (Some(33), 33)] {
            let mut config = crate::config::ActonAIConfig::new();
            config.defaults =
                set.map(|set| crate::config::ActonAIDefaults::new().with_max_tool_rounds(set));
            let runtime = ActonAI::builder()
                .app_name("rounds-unless-set-test")
                .ollama("llama3.2")
                .tool_rounds_unless_set(crate::prompt::CHAT_MAX_TOOL_ROUNDS)
                .apply_config(config)
                .expect("the configuration is applied")
                .launch()
                .await
                .expect("launch should succeed");
            assert_eq!(runtime.default_max_tool_rounds(), rounds);
        }
    }

    #[tokio::test]
    async fn builder_max_tool_rounds_overrides_toml_defaults() {
        // Builder wins: user explicitly set 7 in code, config says 33.
        let config = crate::config::ActonAIConfig::new()
            .with_provider("ollama", crate::config::NamedProviderConfig::ollama("test"))
            .with_default_provider("ollama");
        let config = crate::config::ActonAIConfig {
            defaults: Some(crate::config::ActonAIDefaults::new().with_max_tool_rounds(33)),
            ..config
        };

        let runtime = ActonAI::builder()
            .max_tool_rounds(7)
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        assert_eq!(runtime.default_max_tool_rounds(), 7);
    }

    #[tokio::test]
    async fn per_prompt_max_tool_rounds_still_overrides_runtime_default() {
        let runtime = ActonAI::builder()
            .ollama("test")
            .max_tool_rounds(25)
            .launch()
            .await
            .expect("launch");

        let prompt = runtime.prompt("hi").max_tool_rounds(3);
        assert_eq!(prompt.current_max_tool_rounds(), 3);
        // Runtime default unchanged for subsequent prompts.
        assert_eq!(runtime.prompt("other").current_max_tool_rounds(), 25);
    }

    #[test]
    fn builder_with_skill_paths_stores_paths() {
        // We can't observe the private field directly, but launch() is the
        // observable boundary and is tested below. Here we just confirm the
        // builder methods chain and don't drop what they're given by calling
        // `with_skill_path` after `with_skill_paths`.
        let builder = ActonAI::builder()
            .ollama("test")
            .with_skill_paths(&[PathBuf::from("./a"), PathBuf::from("./b")])
            .with_skill_path("./c");
        assert_eq!(
            builder.skill_paths,
            vec![
                PathBuf::from("./a"),
                PathBuf::from("./b"),
                PathBuf::from("./c"),
            ]
        );
    }

    #[test]
    fn a_builder_mcp_server_overrides_the_config_file_entry() {
        use crate::config::McpServerConfig;

        let mut file_config = ActonAIConfig::default();
        file_config
            .mcp_servers
            .insert("fs".to_string(), McpServerConfig::stdio("from-file"));
        file_config
            .mcp_servers
            .insert("other".to_string(), McpServerConfig::stdio("only-in-file"));

        let builder = ActonAI::builder()
            .with_mcp_server("fs", McpServerConfig::stdio("from-builder"))
            .apply_config(file_config)
            .expect("apply_config");

        assert_eq!(builder.mcp_servers.len(), 2);
        assert_eq!(
            builder.mcp_servers["fs"].command.as_deref(),
            Some("from-builder"),
            "an explicit with_mcp_server call must win over the file"
        );
        assert_eq!(
            builder.mcp_servers["other"].command.as_deref(),
            Some("only-in-file")
        );
    }

    #[tokio::test]
    async fn launch_fails_when_an_mcp_server_names_no_transport() {
        use crate::config::McpServerConfig;

        let err = ActonAI::builder()
            .ollama("test")
            .with_mcp_server("broken", McpServerConfig::default())
            .launch()
            .await
            .expect_err("a server with neither command nor url must fail the launch");

        assert!(err.to_string().contains("broken"), "error = {err}");
    }

    #[tokio::test]
    async fn launch_without_mcp_servers_has_no_mcp_tools() {
        let runtime = ActonAI::builder()
            .ollama("test")
            .launch()
            .await
            .expect("launch");

        assert!(runtime.mcp().is_none());
    }

    #[tokio::test]
    async fn launch_with_skills_exposes_registry() {
        // Stage a temp dir containing one minimal skill file, launch with it,
        // and assert the registry is exposed and holds the skill.
        let dir = tempfile::tempdir().expect("tempdir");
        let skill_path = dir.path().join("sample.md");
        std::fs::write(
            &skill_path,
            "---\nname: sample\ndescription: A sample skill\n---\n\n# Sample\n\nContent.\n",
        )
        .expect("write skill file");

        let runtime = ActonAI::builder()
            .ollama("test")
            .with_skill_path(dir.path().to_path_buf())
            .launch()
            .await
            .expect("launch");

        let registry = runtime.skills().expect("skill registry present");
        assert_eq!(registry.len(), 1);
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"sample".to_string()), "names = {names:?}");
    }

    // -------------------------------------------------------------------
    // Budgets
    // -------------------------------------------------------------------

    /// A config whose one provider is priced, which is what a budget needs.
    fn priced_config() -> crate::config::ActonAIConfig {
        let mut provider = crate::config::NamedProviderConfig::ollama("test");
        provider.pricing = Some(crate::config::PricingFileConfig {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cache_read_per_mtok: None,
            cache_creation_per_mtok: None,
        });
        crate::config::ActonAIConfig::new()
            .with_provider("claude", provider)
            .with_default_provider("claude")
    }

    // -------------------------------------------------------------------
    // Telemetry
    // -------------------------------------------------------------------

    /// A config carrying a `[telemetry]` section pointing at a nonsense
    /// scheme, so a launch that reaches telemetry resolution must fail and
    /// one that ignores the section would silently succeed.
    #[cfg(feature = "otel")]
    fn config_with_bad_telemetry() -> crate::config::ActonAIConfig {
        crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [telemetry]\notlp_endpoint = \"grpc://localhost:4317\"\n",
        )
        .expect("the section parses even when it cannot be honoured")
    }

    #[cfg(feature = "otel")]
    #[tokio::test]
    async fn launch_fails_when_a_telemetry_endpoint_is_not_http() {
        let err = ActonAI::builder()
            .apply_config(config_with_bad_telemetry())
            .expect("apply_config")
            .launch()
            .await
            .expect_err("an OTLP/HTTP exporter cannot use a grpc endpoint");

        assert!(err.is_configuration(), "err = {err}");
        assert!(
            err.to_string().contains("telemetry.otlp_endpoint"),
            "err = {err}"
        );
    }

    #[cfg(feature = "otel")]
    #[tokio::test]
    async fn a_builder_telemetry_call_replaces_the_toml_section_wholesale() {
        // The TOML section is unusable. If the builder's telemetry replaced it
        // only field-by-field, the bad endpoint would survive and the launch
        // would fail — so a clean launch is the proof of wholesale precedence.
        let ai = ActonAI::builder()
            .apply_config(config_with_bad_telemetry())
            .expect("apply_config")
            .telemetry_from_globals()
            .launch()
            .await
            .expect("the builder's telemetry replaces the section entirely");

        assert!(format!("{ai:?}").contains("telemetry: true"));
    }

    /// Without the `otel` feature, a configured `[telemetry]` section must
    /// stop the launch and say why.
    ///
    /// This is the outcome the whole feature-off code path exists to produce:
    /// an operator who configured telemetry into a binary that cannot export
    /// it needs to be told, not left watching an empty collector.
    #[cfg(not(feature = "otel"))]
    #[tokio::test]
    async fn launch_fails_when_telemetry_is_configured_without_the_otel_feature() {
        let config = crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [telemetry]\notlp_endpoint = \"http://localhost:4318\"\n",
        )
        .expect("the section must parse even without the feature");

        let err = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect_err("telemetry that cannot be exported must not be ignored");

        assert!(err.is_configuration(), "err = {err}");
        let rendered = err.to_string();
        assert!(rendered.contains("otel"), "err = {rendered}");
        assert!(
            rendered.contains("built without"),
            "the error must name the missing feature: {rendered}"
        );
    }

    /// A config file with a provider and nothing else.
    fn plain_config() -> crate::config::ActonAIConfig {
        crate::config::from_str("[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n")
            .expect("a minimal provider config parses")
    }

    #[tokio::test]
    async fn a_runtime_admits_turns_until_something_says_otherwise() {
        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        // The default has to be Running: a runtime that launched paused would
        // be a library that silently does nothing.
        assert_eq!(
            ai.admission_state(),
            crate::introspection::AdmissionState::Running
        );
        assert!(ai.admission_state().admits());

        ai.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn pause_and_resume_move_the_gate_without_a_socket() {
        // No `.introspection()` call anywhere: admission control is in-process
        // state, and an embedder with its own control plane must get it
        // without opening a Unix socket.
        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        assert_eq!(ai.pause(), crate::introspection::AdmissionState::Paused);
        assert!(!ai.admission_state().admits());

        assert_eq!(ai.drain(), crate::introspection::AdmissionState::Draining);
        assert!(!ai.admission_state().admits());

        // Resume lifts a drain too, for the operator who changed their mind.
        assert_eq!(ai.resume(), crate::introspection::AdmissionState::Running);
        assert!(ai.admission_state().admits());

        ai.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_paused_runtime_refuses_a_turn_before_dispatching_it() {
        // The provider is Ollama on its default port, which is not running in
        // CI. That is the point: if the refusal did not happen first, this
        // would fail with a connection error instead.
        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        ai.pause();

        let err = ai
            .prompt("this must never be sent")
            .collect()
            .await
            .expect_err("a paused runtime admits nothing");

        assert!(err.is_turns_not_admitted(), "err = {err}");
        let rendered = err.to_string();
        assert!(rendered.contains("paused"), "err = {rendered}");
        assert!(rendered.contains("acton-ai resume"), "err = {rendered}");

        ai.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_resumed_runtime_dispatches_again() {
        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        ai.pause();
        ai.resume();

        let err = ai
            .prompt("this is allowed to fail, but not by refusal")
            .collect()
            .await
            .expect_err("no Ollama is listening in a test run");

        // The distinction is the whole point: after a resume the turn is
        // admitted and fails on its merits, rather than being turned away.
        assert!(!err.is_turns_not_admitted(), "err = {err}");

        ai.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn no_socket_is_created_unless_introspection_is_configured() {
        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        // Compiling the `ipc` feature in must not open a control socket. A
        // library that listens by default is one nobody can safely embed.
        assert!(ai.introspection_socket().is_none());

        ai.shutdown().await.expect("shutdown");
    }

    #[cfg(all(feature = "ipc", unix))]
    #[tokio::test]
    async fn an_introspection_socket_is_bound_owner_only_and_removed_on_shutdown() {
        let dir = tempfile::tempdir().expect("temp dir");
        let socket = dir.path().join("control.sock");

        let ai = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .introspection_at(&socket)
            .launch()
            .await
            .expect("launch");

        assert_eq!(ai.introspection_socket(), Some(socket.as_path()));
        assert!(
            socket.exists(),
            "the socket file must exist while listening"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&socket)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            // The permission bits are the access control, since the IPC layer
            // exposes no peer-credential hook. A regression here is a real
            // widening.
            assert_eq!(mode, crate::introspection::SOCKET_MODE, "{mode:#o}");
        }

        ai.shutdown().await.expect("shutdown");

        // A socket left behind would make the next launch treat a dead address
        // as possibly-live.
        assert!(!socket.exists(), "the socket must be gone after shutdown");

        // The operator-facing consequence, and the reason the file matters:
        // restarting in place at the same address has to work, immediately and
        // without a manual `rm`.
        let restarted = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .introspection_at(&socket)
            .launch()
            .await
            .expect("the same socket path is free once the first runtime is down");

        assert!(socket.exists());
        restarted.shutdown().await.expect("shutdown");
    }

    #[cfg(all(feature = "ipc", unix))]
    #[tokio::test]
    async fn a_second_runtime_cannot_take_over_a_live_socket() {
        let dir = tempfile::tempdir().expect("temp dir");
        let socket = dir.path().join("contested.sock");

        let first = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .introspection_at(&socket)
            .launch()
            .await
            .expect("the first runtime binds the socket");

        let err = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .introspection_at(&socket)
            .launch()
            .await
            .expect_err("two runtimes must not share one control address");

        assert!(err.is_configuration(), "err = {err}");
        // Naming the path is the difference between a five-second fix and a
        // long afternoon: the operator has to know *which* socket.
        assert!(
            err.to_string().contains(&socket.display().to_string()),
            "err = {err}"
        );

        first.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_relative_introspection_socket_path_fails_the_launch() {
        let err = ActonAI::builder()
            .apply_config(plain_config())
            .expect("apply_config")
            .introspection_at("control.sock")
            .launch()
            .await
            .expect_err("a socket that moves with the cwd is unfindable");

        assert!(err.is_configuration(), "err = {err}");
        assert!(err.to_string().contains("absolute"), "err = {err}");
    }

    #[tokio::test]
    async fn a_disabled_introspection_section_listens_and_fails_at_nothing() {
        // `enabled = false` must be inert in *every* build, including one
        // without the `ipc` feature: nothing was going to listen, so there is
        // nothing to refuse over.
        let config = crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [introspection]\nenabled = false\nsocket_path = \"/nonexistent/dir/x.sock\"\n",
        )
        .expect("the section parses");

        let ai = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("a disabled section is not a launch failure");

        assert!(ai.introspection_socket().is_none());

        ai.shutdown().await.expect("shutdown");
    }

    #[cfg(all(feature = "ipc", unix))]
    #[tokio::test]
    async fn a_builder_introspection_call_replaces_the_toml_section_wholesale() {
        // The TOML section names a socket mode that would be refused. If the
        // builder's call merged field-by-field instead of replacing, that mode
        // would survive and the launch would fail — so a clean launch at the
        // builder's own path is the proof.
        let config = crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [introspection]\nsocket_mode = 0o666\nsocket_path = \"/nonexistent/dir/x.sock\"\n",
        )
        .expect("the section parses even when it cannot be honoured");

        let dir = tempfile::tempdir().expect("temp dir");
        let socket = dir.path().join("builder-wins.sock");

        let ai = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .introspection_at(&socket)
            .launch()
            .await
            .expect("the builder's introspection replaces the section entirely");

        assert_eq!(ai.introspection_socket(), Some(socket.as_path()));

        ai.shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_world_writable_socket_mode_in_toml_fails_the_launch() {
        let config = crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [introspection]\nsocket_mode = 0o666\n",
        )
        .expect("the section parses");

        let err = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect_err("a control socket anyone can write to is refused");

        assert!(err.is_configuration(), "err = {err}");
        assert!(err.to_string().contains("pause"), "err = {err}");
    }

    /// Without the `ipc` feature, a configured `[introspection]` section must
    /// stop the launch and say why.
    ///
    /// The mirror of the telemetry case, and for the same reason: an operator
    /// whose `acton-ai status` finds nothing needs to be told the binary
    /// cannot listen, not left debugging the socket.
    #[cfg(not(all(feature = "ipc", unix)))]
    #[tokio::test]
    async fn launch_fails_when_introspection_is_configured_without_the_ipc_feature() {
        let config = crate::config::from_str(
            "[providers.local]\ntype = \"ollama\"\nmodel = \"test\"\n\
             [introspection]\nsocket_path = \"/run/agent.sock\"\n",
        )
        .expect("the section must parse even without the feature");

        let err = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect_err("a socket that cannot be created must not be ignored");

        assert!(err.is_configuration(), "err = {err}");
        let rendered = err.to_string();
        assert!(rendered.contains("ipc"), "err = {rendered}");
        assert!(
            rendered.contains("built without"),
            "the error must name the missing feature: {rendered}"
        );
    }

    #[tokio::test]
    async fn launch_fails_when_a_budget_has_no_accountant_to_count_for_it() {
        let err = ActonAI::builder()
            .apply_config(priced_config())
            .expect("apply_config")
            .budget_usd(5.00)
            .usage_tracking(false)
            .launch()
            .await
            .expect_err("a budget with nothing counting is not a budget");

        assert!(err.is_configuration(), "err = {err}");
        assert!(err.to_string().contains("usage tracking"), "err = {err}");
    }

    #[tokio::test]
    async fn launch_fails_when_a_budget_covers_an_unpriced_provider() {
        // `ollama("test")` carries no pricing, so its spending would be
        // invisible to the cap.
        let err = ActonAI::builder()
            .ollama("test")
            .budget_usd(5.00)
            .launch()
            .await
            .expect_err("an unpriced provider under a budget must fail closed");

        let message = err.to_string();
        assert!(err.is_configuration(), "err = {err}");
        assert!(
            message.contains(DEFAULT_PROVIDER_NAME),
            "the error must name the offending provider: {message}"
        );
        assert!(
            message.contains("pricing"),
            "the error must name the TOML table to add: {message}"
        );
        assert!(
            message.contains("allow_unpriced"),
            "the error must name the opt-out: {message}"
        );
    }

    /// A front end lists the models and links to the settings, so what is
    /// missing comes as data. The lines for the file can be pasted, and
    /// what only a programmer can use is kept apart from them.
    #[tokio::test]
    async fn a_start_without_prices_says_which_models_lack_one() {
        let config = crate::config::from_str(
            "default_provider = \"a/b\"\n\
             [providers.\"a/b\"]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [providers.\"a/b\".models.\"x \\\"1\\\"\"]\n\
             [providers.priced]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [providers.priced.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n\
             [providers.capped]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [providers.plan]\ntype = \"chatgpt\"\nmodel = \"gpt\"\n\
             [budget]\ntotal_usd = 5.0\n[budget.provider_tokens]\ncapped = 1000\n",
        )
        .expect("a configuration");
        let error = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect_err("two models have no price and one is on a plan");

        assert!(error.is_configuration());
        let ActonAIErrorKind::PricesMissing { unpriced, on_plan } = &error.kind else {
            panic!("{error}");
        };
        let found: Vec<_> = unpriced
            .iter()
            .map(|it| (it.provider.as_str(), it.service.as_str(), it.model.as_str()))
            .collect();
        assert_eq!(
            found,
            [("a/b", "a/b", "m"), ("a/b/x \"1\"", "a/b", "x \"1\"")]
        );
        assert_eq!(on_plan.len(), 1);
        assert_eq!(on_plan[0].provider, "plan");
        assert_eq!(
            unpriced[1].price_setting(),
            ["providers", "a/b", "models", "x \"1\"", "pricing"]
        );

        let advice = error.advice();
        let in_file = advice.in_file.expect("advice for the file");
        let in_code = advice.in_code.expect("advice for code");
        let pasted: String = in_file
            .lines()
            .filter(|line| line.starts_with("[providers") || line.contains(" = "))
            .filter(|line| !line.contains('`'))
            .map(|line| format!("{}\n", line.replace("...", "1.0")))
            .collect();
        let pasted: toml::Table = pasted.parse().expect("lines to paste");
        for model in unpriced {
            let priced = model
                .price_setting()
                .iter()
                .try_fold(&pasted, |table, step| table.get(step)?.as_table());
            assert!(priced.is_some_and(|it| it.len() >= 2), "{pasted}");
        }
        assert!(in_file.contains("chatgpt_tokens"), "{in_file}");
        assert!(in_code.contains("ActonAIBuilder::pricing"), "{in_code}");
        assert!(in_code.contains("Budget::chatgpt_tokens"), "{in_code}");

        let said = error.to_string();
        assert_eq!(said, format!("{}. {in_file}", error.problem()));
        assert!(!said.contains("::"), "{said}");
    }

    #[tokio::test]
    async fn builder_pricing_is_enough_to_launch_a_budget_without_a_config_file() {
        // The all-in-code path: without `pricing()` there would be no way to
        // price a provider outside TOML, and every programmatic budget would
        // fail the launch.
        let ai = ActonAI::builder()
            .ollama("test")
            .pricing(
                DEFAULT_PROVIDER_NAME,
                crate::accounting::ModelPricing::from_dollars_per_mtok(3.0, 15.0),
            )
            .budget_usd(5.00)
            .launch()
            .await
            .expect("a builder-priced provider satisfies the budget's pricing requirement");

        assert!(ai.is_budget_enforced());
        ai.shutdown().await.expect("clean shutdown");
    }

    /// Following the file is the default for a program in real time, and
    /// something to ask for on a time source the program drives.
    #[test]
    fn the_file_is_followed_unless_the_program_says_otherwise() {
        let driven = || {
            let start =
                crate::clock::EventTime::parse_rfc3339("2026-01-01T00:00:00Z").expect("a time");
            ActonAI::builder().time_source(crate::clock::TimeSource::driven(start))
        };
        assert!(ActonAI::builder().follows_config_file());
        assert!(!ActonAI::builder()
            .follow_config_file(false)
            .follows_config_file());
        assert!(!driven().follows_config_file());
        assert!(driven().follow_config_file(true).follows_config_file());
    }

    #[tokio::test]
    async fn allow_unpriced_launches_over_an_unpriced_provider() {
        let ai = ActonAI::builder()
            .ollama("test")
            .budget(Budget::usd(5.00).allow_unpriced())
            .launch()
            .await
            .expect("an explicit blind spot is allowed");

        assert!(ai.is_budget_enforced());
        ai.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn the_budget_usd_one_liner_launches_over_a_priced_provider() {
        let ai = ActonAI::builder()
            .apply_config(priced_config())
            .expect("apply_config")
            .budget_usd(5.00)
            .launch()
            .await
            .expect("a priced provider under a cap launches");

        assert!(ai.is_budget_enforced());
        let usage = ai.usage().await.expect("usage");
        let budget = usage.budget.expect("the snapshot must carry the cap");
        assert_eq!(budget.total.expect("a total cap").limit_microusd, 5_000_000);

        ai.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn launching_without_a_budget_enforces_nothing() {
        let ai = ActonAI::builder()
            .ollama("test")
            .launch()
            .await
            .expect("launch");

        assert!(!ai.is_budget_enforced());
        assert!(
            ai.usage().await.expect("usage").budget.is_none(),
            "no budget must read as absent, not as one with room left"
        );

        ai.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn launch_fails_when_a_cap_names_a_provider_that_was_never_configured() {
        // Otherwise the typo is a cap that silently never applies.
        let err = ActonAI::builder()
            .apply_config(priced_config())
            .expect("apply_config")
            .budget(Budget::for_provider("cluade", 2.00))
            .launch()
            .await
            .expect_err("a cap on a provider that does not exist must fail");

        let message = err.to_string();
        assert!(message.contains("cluade"), "err = {message}");
        assert!(message.contains("claude"), "err = {message}");
    }

    #[tokio::test]
    async fn a_builder_budget_replaces_the_toml_section_wholesale() {
        let config = crate::config::ActonAIConfig {
            budget: Some(crate::config::BudgetFileConfig {
                ledger: None,
                total_usd: Some(99.0),
                warn_at_percent: Some(10),
                allow_unpriced: Some(true),
                providers: Default::default(),
                provider_tokens: std::collections::BTreeMap::new(),
                chatgpt_tokens: None,
            }),
            ..priced_config()
        };

        // Applied after the builder call, to prove the precedence does not
        // depend on the order the two are written in.
        let ai = ActonAI::builder()
            .budget(Budget::usd(1.00))
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        let status = ai
            .usage()
            .await
            .expect("usage")
            .budget
            .expect("a budget is configured");
        assert_eq!(status.total.expect("a total cap").limit_microusd, 1_000_000);
        assert_eq!(
            status.warn_at_percent,
            crate::accounting::DEFAULT_WARN_AT_PERCENT,
            "the builder budget replaces the section, it does not merge with it"
        );
        assert!(!status.allow_unpriced);

        ai.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn the_toml_budget_applies_when_the_builder_sets_none() {
        let config = crate::config::ActonAIConfig {
            budget: Some(crate::config::BudgetFileConfig {
                ledger: None,
                total_usd: Some(7.0),
                warn_at_percent: None,
                allow_unpriced: None,
                providers: Default::default(),
                provider_tokens: std::collections::BTreeMap::new(),
                chatgpt_tokens: None,
            }),
            ..priced_config()
        };

        let ai = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        let status = ai.usage().await.expect("usage").budget.expect("a budget");
        assert_eq!(status.total.expect("a total cap").limit_microusd, 7_000_000);

        ai.shutdown().await.expect("clean shutdown");
    }

    /// A cap that came from the configuration is the accountant's as
    /// soon as the configuration keeper holds another: lowered below what
    /// is spent it refuses the next request, raised it lets it through
    /// again, and what was spent is still counted.
    #[tokio::test]
    async fn a_cap_changed_in_the_configuration_counts_while_the_runtime_runs() {
        use crate::accounting::{BudgetDecision, CheckBudget};
        use crate::config::{Caller, ChangeSettings, SettingChange, SettingsOutcome};
        use crate::messages::{Usage, UsageReport};
        use crate::types::{AgentId, CorrelationId};

        let config = crate::config::ActonAIConfig {
            budget: Some(crate::config::BudgetFileConfig {
                ledger: None,
                total_usd: Some(7.0),
                warn_at_percent: None,
                allow_unpriced: None,
                providers: Default::default(),
                provider_tokens: std::collections::BTreeMap::new(),
                chatgpt_tokens: None,
            }),
            ..priced_config()
        };
        let ai = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");
        assert!(ai.caps_follow_configuration());
        let accountant = ai.books().expect("a cap is in force").accountant;
        let broker = ai.runtime().broker();
        // Everything broadcast so far is in its listeners' mailboxes.
        let heard = || async { broker.ask(FlushBroadcasts).await.expect("flushed") };
        let may_go = || async {
            accountant
                .ask(CheckBudget::for_provider("claude"))
                .await
                .expect("answered")
        };

        // One million input tokens at $3: three dollars of the seven.
        broker
            .broadcast(UsageReport {
                provider: "claude".to_string(),
                model: "test".to_string(),
                correlation_id: CorrelationId::new(),
                agent_id: AgentId::new(),
                usage: Usage {
                    input_tokens: 1_000_000,
                    ..Usage::default()
                },
                estimated: false,
            })
            .await;
        heard().await;
        assert_eq!(may_go().await, BudgetDecision::Allowed);

        let cap = |dollars: f64| {
            ChangeSettings::for_this_run(
                [SettingChange::set(["budget", "total_usd"], dollars)],
                Caller::Person,
            )
        };
        let lowered = ai.change_settings(cap(2.0)).await.expect("answered");
        assert!(
            matches!(lowered, SettingsOutcome::Changed { .. }),
            "{lowered:?}"
        );
        heard().await;
        let refused = may_go().await;
        assert!(
            matches!(
                refused,
                BudgetDecision::Denied {
                    limit_microusd: 2_000_000,
                    spent_microusd: 3_000_000,
                    ..
                }
            ),
            "{refused:?}"
        );
        let status = ai.usage().await.expect("usage").budget.expect("a budget");
        assert_eq!(status.total.expect("a total cap").limit_microusd, 2_000_000);

        // Raising it is held for the person's word, and then counts.
        let held = ai.change_settings(cap(10.0)).await.expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("a raised cap is held: {held:?}");
        };
        assert_eq!(may_go().await, refused, "nothing changed yet");
        ai.confirm_change(ticket, word).await.expect("answered");
        heard().await;
        assert_eq!(may_go().await, BudgetDecision::Allowed);
        let list = ai.list_settings().await.expect("listed");
        let listed = list.get("budget.total_usd").expect("listed");
        assert_eq!(listed.when, crate::config::SettingWhen::AtOnce);

        ai.shutdown().await.expect("clean shutdown");
    }

    /// Caps set on the builder are the program's: the configuration's
    /// `[budget]` does not replace them, at the start or later.
    #[tokio::test]
    async fn a_builder_budget_does_not_follow_the_configuration() {
        let ai = ActonAI::builder()
            .budget(Budget::usd(1.00))
            .apply_config(priced_config())
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");
        assert!(!ai.caps_follow_configuration());
        let list = ai.list_settings().await.expect("listed");
        let listed = list.get("budget.total_usd").expect("listed");
        assert_eq!(listed.when, crate::config::SettingWhen::NextStart);
        ai.shutdown().await.expect("clean shutdown");
    }

    #[test]
    fn an_invalid_budget_is_rejected_before_anything_is_spawned() {
        let builder = ActonAI::builder()
            .ollama("test")
            .budget(Budget::usd(5.0).warn_at_percent(200));

        assert!(builder.resolve_budget().is_err());
    }

    /// A server that is not installed, one without a command, and a folder
    /// that has gone. Any of them ends a launch, unless it was told to go
    /// on.
    #[tokio::test]
    async fn a_launch_can_start_without_what_failed() {
        use crate::launch::LaunchEvent;

        let gone = std::path::PathBuf::from("/nonexistent/skills");
        let builder = || {
            ActonAI::builder()
                .app_name("without-what-failed")
                .ollama("test")
        };
        let missing = || crate::config::McpServerConfig::stdio("/nonexistent/mcp-server");
        let malformed = crate::config::McpServerConfig::default;

        for strict in [
            builder().with_mcp_server("missing", missing()),
            builder().with_mcp_server("malformed", malformed()),
            builder().with_skill_path(&gone),
        ] {
            assert!(strict.launch().await.is_err());
        }

        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ai = builder()
            .with_mcp_server("missing", missing())
            .with_mcp_server("malformed", malformed())
            .with_skill_path(&gone)
            .start_without_what_failed()
            .launch_reporter({
                let events = events.clone();
                move |event| events.lock().expect("no panic").push(event)
            })
            .launch()
            .await
            .expect("it starts without them");

        let failed: Vec<_> = ai
            .mcp()
            .expect("servers were configured")
            .failed()
            .collect();
        let names: Vec<_> = failed.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["malformed", "missing"]);
        let skills = ai.skills().expect("a path was given");
        let skipped = skills.skipped();
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].path, gone);

        let events = events.lock().expect("no panic").clone();
        let mut left_out = Vec::new();
        for event in &events {
            match event {
                LaunchEvent::McpServerFailed {
                    server,
                    reason,
                    text,
                } => {
                    assert!(text.contains(server) && text.contains(reason), "{text}");
                    assert!(text.matches("failed to connect").count() <= 1, "{text}");
                    left_out.push(server.clone());
                }
                LaunchEvent::SkillPathFailed { path, text, .. } => {
                    assert!(text.contains("/nonexistent/skills"), "{text}");
                    left_out.push(path.display().to_string());
                }
                _ => {}
            }
        }
        assert_eq!(left_out, ["/nonexistent/skills", "malformed", "missing"]);

        ai.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn launch_without_skills_has_no_registry() {
        let runtime = ActonAI::builder()
            .ollama("test")
            .launch()
            .await
            .expect("launch");
        assert!(runtime.skills().is_none());
    }

    #[tokio::test]
    async fn apply_config_merges_skills_section() {
        let dir = tempfile::tempdir().expect("tempdir");
        let toml_path = dir.path().join("toml-skill.md");
        std::fs::write(
            &toml_path,
            "---\nname: from-toml\ndescription: From the [skills] section\n---\n\n# TOML\n",
        )
        .expect("write skill");

        let config = crate::config::ActonAIConfig::new()
            .with_provider("ollama", crate::config::NamedProviderConfig::ollama("test"))
            .with_default_provider("ollama");
        let config = crate::config::ActonAIConfig {
            skills: Some(crate::config::SkillsFileConfig {
                paths: vec![toml_path.clone()],
                folders: None,
            }),
            ..config
        };

        let runtime = ActonAI::builder()
            .apply_config(config)
            .expect("apply_config")
            .launch()
            .await
            .expect("launch");

        let registry = runtime.skills().expect("registry");
        assert_eq!(registry.len(), 1);
    }

    // -- compaction resolution --------------------------------------------

    /// A `[context]` section carrying only compaction keys.
    fn context_with_compaction(
        threshold: Option<f64>,
        keep_recent_turns: Option<usize>,
    ) -> crate::config::ContextFileConfig {
        crate::config::ContextFileConfig {
            auto_compact: Some(true),
            compact_threshold: threshold,
            keep_recent_turns,
            ..Default::default()
        }
    }

    #[test]
    fn with_nothing_said_compaction_is_on_where_the_window_allows() {
        let default = crate::memory::CompactionConfig::default();
        assert_eq!(
            resolve_compaction(None, false, None).unwrap(),
            CompactionPolicy::WhereWindowAllows(default),
        );

        // The threshold and turn count apply without `auto_compact`.
        let context = crate::config::ContextFileConfig {
            max_tokens: Some(4096),
            keep_recent_turns: Some(2),
            ..Default::default()
        };
        let CompactionPolicy::WhereWindowAllows(resolved) =
            resolve_compaction(None, false, Some(&context)).unwrap()
        else {
            panic!("nothing said should leave the default policy");
        };
        assert_eq!(resolved.keep_recent_turns.get(), 2);
    }

    #[test]
    fn a_builder_policy_wins_over_the_toml_keys() {
        let explicit = crate::memory::CompactionConfig::default()
            .with_keep_recent_turns(crate::memory::KeepRecentTurns::new(9).unwrap());
        let context = context_with_compaction(None, Some(2));

        assert_eq!(
            resolve_compaction(Some(explicit), false, Some(&context)).unwrap(),
            CompactionPolicy::On(explicit),
        );
    }

    #[test]
    fn without_compaction_refuses_the_toml_keys() {
        let context = context_with_compaction(None, None);

        assert_eq!(
            resolve_compaction(None, true, Some(&context)).unwrap(),
            CompactionPolicy::Off,
        );
    }

    #[test]
    fn auto_compact_in_toml_switches_compaction_on_everywhere() {
        let context = context_with_compaction(Some(0.5), None);

        let CompactionPolicy::On(resolved) =
            resolve_compaction(None, false, Some(&context)).unwrap()
        else {
            panic!("auto_compact = true should yield a policy for every provider");
        };
        assert_eq!(resolved.threshold.get(), 0.5);
    }

    #[test]
    fn auto_compact_false_in_toml_switches_compaction_off() {
        // Even with settings that would not validate: off is off.
        let context = crate::config::ContextFileConfig {
            auto_compact: Some(false),
            compact_threshold: Some(1.5),
            ..Default::default()
        };

        assert_eq!(
            resolve_compaction(None, false, Some(&context)).unwrap(),
            CompactionPolicy::Off,
        );
    }

    #[test]
    fn an_invalid_toml_threshold_fails_the_launch_naming_its_key() {
        let context = context_with_compaction(Some(1.5), None);

        let error =
            resolve_compaction(None, false, Some(&context)).expect_err("1.5 is not a fraction");

        let rendered = error.to_string();
        assert!(rendered.contains("context"), "{rendered}");
        assert!(rendered.contains("compact_threshold"), "{rendered}");
    }

    #[tokio::test]
    async fn a_launched_runtime_reports_the_compaction_policy_it_was_given() {
        let runtime = ActonAI::builder()
            .ollama("test-model")
            .compaction(crate::memory::CompactionConfig::default())
            .launch()
            .await
            .expect("launch");

        assert_eq!(
            runtime.compaction(),
            Some(crate::memory::CompactionConfig::default()),
        );

        // Nothing said, and nothing known about the model: its window is
        // the small default, which is not one to compact against.
        let unknown = ActonAI::builder()
            .ollama("test-model")
            .launch()
            .await
            .expect("launch");
        assert_eq!(unknown.compaction(), None);
    }

    #[tokio::test]
    async fn compaction_is_on_by_default_only_where_the_window_allows() {
        let launch = |builder: ActonAIBuilder| async {
            let config = crate::config::from_str(
                "default_provider = \"known\"\n\
                 [providers.known]\ntype = \"ollama\"\nmodel = \"test\"\n\
                 context_window_tokens = 64000\n\
                 [providers.floor]\ntype = \"ollama\"\nmodel = \"test\"\n\
                 context_window_tokens = 32000\n\
                 [providers.small]\ntype = \"ollama\"\nmodel = \"test\"\n\
                 context_window_tokens = 16384\n\
                 [providers.guessed]\ntype = \"ollama\"\nmodel = \"test\"\n",
            )
            .expect("the config parses");
            builder
                .apply_config(config)
                .expect("apply_config")
                .launch()
                .await
                .expect("launch")
        };

        let runtime = launch(ActonAI::builder()).await;
        let default = crate::memory::CompactionConfig::default();
        assert_eq!(runtime.compaction_for("known"), Some(default));
        assert_eq!(runtime.compaction_for("floor"), Some(default));
        // Known, but a summary would come due every few rounds.
        assert_eq!(runtime.compaction_for("small"), None);
        assert_eq!(runtime.compaction_for("guessed"), None);
        assert_eq!(runtime.compaction_for("no-such-provider"), None);
        assert_eq!(runtime.compaction(), Some(default));

        // Asked for, it applies to all of them. Refused, to none.
        let on = launch(ActonAI::builder().compaction(default)).await;
        assert_eq!(on.compaction_for("small"), Some(default));
        assert_eq!(on.compaction_for("guessed"), Some(default));
        let off = launch(ActonAI::builder().without_compaction()).await;
        assert_eq!(off.compaction_for("known"), None);
    }
}
