//! The defaults that make an agent safe to point at a project, as one
//! builder call.
//!
//! Three things keep a fresh agent from doing harm in a folder:
//!
//! - **A workspace.** The file tools are confined to one directory.
//! - **A sandbox.** Shell commands and file writes run in a child process
//!   that starts in the workspace. On Linux the kernel refuses writes
//!   anywhere else. A `[sandbox]` section in the configuration replaces
//!   this profile, and `[sandbox] enabled = false` switches it off.
//! - **Approval.** A tool that can change something waits for a yes. With
//!   nobody to ask, the call is refused and the model is told why. A
//!   `[tool_policy] allow` list in the configuration is the operator's
//!   approval in writing, and takes the place of asking.
//!
//! [`ActonAIBuilder::with_safe_defaults`] applies a configuration and these
//! three in the order they depend on each other, then adds the built-in
//! tools. The `acton-ai` command line launches through the same call, so
//! an application that uses it starts as safe as the command line does.
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//! use acton_ai::safe_defaults::SafeDefaults;
//!
//! let config = acton_ai::config::load()?;
//! let ai = ActonAI::builder()
//!     .app_name("my-app")
//!     .with_safe_defaults(
//!         config,
//!         SafeDefaults::new("/path/to/project").ask(|call| async move {
//!             // Put the call in front of a person and wait for the answer.
//!             ApprovalDecision::Approve
//!         }),
//!     )?
//!     .launch()
//!     .await?;
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::approval::{needs_approval, refusal};
use crate::config::ActonAIConfig;
use crate::error::ActonAIError;
use crate::facade::ActonAIBuilder;
use crate::policy::{ApprovalDecision, ApprovalHookFn, ToolInvocation};
use crate::tools::builtins::BuiltinTools;
use crate::tools::sandbox::{HardeningMode, ProcessSandboxConfig};

/// What [`ActonAIBuilder::with_safe_defaults`] sets up beside the
/// configuration.
///
/// Made with [`SafeDefaults::new`], which refuses every call that could
/// change something and offers every built-in tool. [`ask`](Self::ask)
/// puts a person in front of those calls.
#[derive(Clone)]
#[must_use]
pub struct SafeDefaults {
    workspace: PathBuf,
    approval: Approval,
    tools: Option<Vec<String>>,
}

/// Who rules on a call.
#[derive(Clone)]
enum Approval {
    /// Nobody can be asked: calls that could change something are refused.
    Refuse,
    /// The application's hook rules on every call.
    Ask(Arc<dyn ApprovalHookFn>),
    /// Every call runs.
    Everything,
}

impl std::fmt::Debug for SafeDefaults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let approval = match self.approval {
            Approval::Refuse => "refuse",
            Approval::Ask(_) => "ask",
            Approval::Everything => "everything",
        };
        f.debug_struct("SafeDefaults")
            .field("workspace", &self.workspace)
            .field("approval", &approval)
            .field("tools", &self.tools)
            .finish()
    }
}

impl SafeDefaults {
    /// Safe defaults for work in `workspace`: the file and shell tools are
    /// confined to it, every built-in tool is offered, and a call that
    /// could change something is refused with
    /// [`refusal::not_approved`] until [`ask`](Self::ask) names someone
    /// to ask.
    pub fn new(workspace: impl Into<PathBuf>) -> Self {
        Self {
            workspace: workspace.into(),
            approval: Approval::Refuse,
            tools: None,
        }
    }

    /// Has `hook` rule on every call before it runs.
    ///
    /// The hook is asked about read-only calls too, so it can keep a
    /// record of them. [`needs_approval`] says which calls can change
    /// something, [`question_parts`](crate::approval::question_parts) gives
    /// what to show for one, and [`refusal`] has the sentences to refuse
    /// with. The hook is not installed when the configuration has a
    /// `[tool_policy] allow` list.
    pub fn ask<H>(mut self, hook: H) -> Self
    where
        H: ApprovalHookFn + 'static,
    {
        self.approval = Approval::Ask(Arc::new(hook));
        self
    }

    /// Lets every call run without a question.
    ///
    /// For a run whose operator has said so in advance. The workspace and
    /// the sandbox still apply.
    pub fn approve_everything(mut self) -> Self {
        self.approval = Approval::Everything;
        self
    }

    /// Offers only these built-in tools. Names that are not built-in tools
    /// are left out, and an empty list offers none.
    pub fn builtin_tools<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tools = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// The directory the tools are confined to.
    #[must_use]
    pub fn workspace(&self) -> &std::path::Path {
        &self.workspace
    }
}

impl ActonAIBuilder {
    /// Applies a configuration and the defaults that make an agent safe to
    /// point at a project, in the order they depend on each other:
    ///
    /// 1. the configuration, as [`apply_config`](Self::apply_config) does;
    /// 2. the workspace;
    /// 3. [`default_sandbox`], when the configuration has no `[sandbox]`
    ///    section and [`SANDBOX_BY_DEFAULT`] holds;
    /// 4. approval before a call that could change something, unless the
    ///    configuration's `[tool_policy]` has an `allow` list;
    /// 5. the built-in tools.
    ///
    /// Anything set on the builder afterwards wins, as with any two
    /// builder calls. See the [module documentation](crate::safe_defaults).
    ///
    /// # Errors
    ///
    /// Whatever [`apply_config`](Self::apply_config) refuses.
    pub fn with_safe_defaults(
        self,
        config: ActonAIConfig,
        defaults: SafeDefaults,
    ) -> Result<Self, ActonAIError> {
        let sandboxed_by_default = config.sandbox.is_none() && SANDBOX_BY_DEFAULT;
        let has_allowlist = config
            .tool_policy
            .as_ref()
            .is_some_and(|policy| policy.allow.is_some());

        let mut builder = self.apply_config(config)?.workspace(&defaults.workspace);
        if sandboxed_by_default {
            builder = builder.with_process_sandbox_config(default_sandbox());
        }
        if !has_allowlist {
            builder = match defaults.approval {
                Approval::Refuse => builder.on_tool_approval(refuse_changes),
                Approval::Ask(hook) => {
                    builder.on_tool_approval(move |invocation| hook.call(invocation))
                }
                Approval::Everything => builder,
            };
        }
        tracing::info!(
            workspace = %defaults.workspace.display(),
            sandbox_default = sandboxed_by_default,
            allowlist = has_allowlist,
            "safe defaults",
        );

        Ok(match defaults.tools {
            None => builder.with_builtins(),
            Some(names) => {
                let mut builtins = BuiltinTools::available();
                builtins.retain(|name| names.iter().any(|wanted| wanted == name));
                if builtins.is_empty() {
                    builder
                } else {
                    builder.with_builtin_tools(&builtins)
                }
            }
        })
    }
}

/// The ruling when nobody can be asked: reading runs, changing does not.
async fn refuse_changes(invocation: ToolInvocation) -> ApprovalDecision {
    if needs_approval(&invocation.tool_name) {
        ApprovalDecision::deny(refusal::not_approved(&invocation.tool_name))
    } else {
        ApprovalDecision::Approve
    }
}

/// The sandbox used when the configuration has no `[sandbox]` section.
///
/// Tuned for development work rather than for hostile code. The child starts
/// in the workspace with a scrubbed environment, so provider API keys never
/// reach a command the model wrote. On Linux it may read the whole filesystem
/// (toolchains live under the home directory) and write only to the workspace
/// and its own temp directory. Memory, CPU and file-size ceilings are off,
/// because a compiler or a test suite exceeds the library defaults at once;
/// the wall clock sits just above the shell tool's own ten-minute maximum, so
/// that limit is the one a command meets.
#[must_use]
pub fn default_sandbox() -> ProcessSandboxConfig {
    ProcessSandboxConfig::new()
        .with_timeout(Duration::from_secs(630))
        .with_memory_limit(None)
        .with_cpu_limit_secs(None)
        .with_fsize_limit(None)
        .with_hardening(HardeningMode::BestEffort)
        .with_read_exec_paths(readable_roots())
        .with_env_allowlist(DEFAULT_SANDBOX_ENV.iter().copied())
}

/// Whether [`default_sandbox`] is turned on when the configuration has no
/// `[sandbox]` section.
///
/// It is on Unix. On Windows it is not: the child-process sandbox has
/// never been run there by this project's tests, and its scrubbed
/// environment leaves out variables Windows programs expect. Switching an
/// unproven layer on for every command would break more than it protects,
/// so there the approval step is the control until a `[sandbox]` section
/// asks for more.
pub const SANDBOX_BY_DEFAULT: bool = cfg!(unix);

/// The paths the default sandbox may read and run programs from: the whole
/// filesystem, named the way the platform names it.
///
/// Only Linux reads this list, where Landlock confines the child to it. `/`
/// is the root there and on macOS. Windows has one root per drive and calls
/// `/` a relative path, which the sandbox refuses as a configuration error,
/// so nothing is named there.
fn readable_roots() -> Vec<PathBuf> {
    if cfg!(windows) {
        Vec::new()
    } else {
        vec![PathBuf::from("/")]
    }
}

/// Environment the default sandbox forwards: where things are, never what
/// unlocks them.
const DEFAULT_SANDBOX_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "GOROOT",
    "JAVA_HOME",
    "NVM_DIR",
    "PYENV_ROOT",
    "VIRTUAL_ENV",
];
