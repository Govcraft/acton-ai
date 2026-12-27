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
//!   approval in writing, and takes the place of asking. An approval mode
//!   of `deny` that somebody wrote comes before the list. An application
//!   that wants to refuse listed tools in other cases uses
//!   [`on_tool_approval`](ActonAIBuilder::on_tool_approval), which wins
//!   over the list: see [`SafeDefaults::ask`].
//!
//! [`ActonAIBuilder::with_safe_defaults`] applies a configuration and these
//! three in the order they depend on each other, then adds the built-in
//! tools. The `acton-ai` command line launches through the same call, so
//! an application that uses it starts as safe as the command line does.
//!
//! An application that a person works in starts with
//! [`ActonAIBuilder::safe_start`], which does this and closes what the
//! person's tools must not reach: see [`SafeStart`].
//!
//! The sandbox starts a second copy of your program for each sandboxed
//! call. `main` has to begin with
//! [`run_if_sandbox_child`](crate::tools::sandbox::process::runner::run_if_sandbox_child),
//! which turns that copy into the one-shot child and returns at once in the
//! application itself. Without it launch fails, because the copy would
//! start the whole application again.
//!
//! ```rust,ignore
//! use acton_ai::prelude::*;
//! use acton_ai::safe_defaults::SafeDefaults;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     // First, before anything else: see above.
//!     acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
//!     tokio::runtime::Runtime::new()?.block_on(run())
//! }
//!
//! async fn run() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = acton_ai::config::load()?;
//!     let ai = ActonAI::builder()
//!         .app_name("my-app")
//!         .with_safe_defaults(
//!             config,
//!             SafeDefaults::new("/path/to/project").ask(|call| async move {
//!                 // Put the call in front of a person and wait for the answer.
//!                 ApprovalDecision::Approve
//!             }),
//!         )?
//!         .launch()
//!         .await?;
//!     Ok(())
//! }
//! ```

mod start;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::approval::desk::Approvals;
use crate::approval::{needs_approval, refusal};
use crate::config::ActonAIConfig;
use crate::error::ActonAIError;
use crate::facade::ActonAIBuilder;
use crate::policy::{ApprovalDecision, ApprovalHookFn, ToolInvocation};
use crate::tools::builtins::BuiltinTools;
use crate::tools::sandbox::{HardeningMode, ProcessSandboxConfig};

pub(crate) use start::AtLaunch;
pub use start::{Confinement, SafeStart, Safeguards, WorkFolder};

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

/// Who rules on a tool call before it runs, as launch resolved it.
///
/// Read it with [`ActonAI::approval_in_force`](crate::facade::ActonAI::approval_in_force).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ApprovalInForce {
    /// A hook is asked about every call: the one given to
    /// [`SafeDefaults::ask`] or to `on_tool_approval`.
    Asked,
    /// Calls that could change something are refused: nobody can be asked,
    /// or the approval mode is `deny`.
    ChangesRefused,
    /// The tool policy in force has an `allow` list, which is the
    /// operator's approval in writing. Only listed tools run, and nobody
    /// is asked.
    Allowlist,
    /// Every call the tool policy admits runs without a question.
    NotAsked,
}

/// Who rules on a call.
#[derive(Clone)]
pub(crate) enum Approval {
    /// Nobody can be asked: calls that could change something are refused.
    Refuse,
    /// The application's hook rules on every call.
    Ask(Arc<dyn ApprovalHookFn>),
    /// The approval desk rules on every call.
    Desk(Approvals),
    /// Every call runs.
    Everything,
}

impl std::fmt::Debug for SafeDefaults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let approval = match self.approval {
            Approval::Refuse => "refuse",
            Approval::Ask(_) => "ask",
            Approval::Desk(_) => "desk",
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
    /// with. Before asking a person, deny a call that
    /// [`too_long_to_ask`](crate::approval::too_long_to_ask) names a reason
    /// for: nobody could read all of it.
    ///
    /// **The hook is left out when an `allow` list is in force**, whether
    /// from `[tool_policy]` or from
    /// [`tool_policy`](ActonAIBuilder::tool_policy). Listed tools have been
    /// approved in writing, so they run without a question, and the others
    /// do not run. That holds for a stricter hook too: it does not get to
    /// refuse a listed tool. [`ApprovalInForce::Allowlist`] says when this
    /// is so.
    ///
    /// `[cli] approval = "deny"` in the configuration comes before the
    /// list: every call that could change something is refused. A change of
    /// the mode while the runtime runs is followed only with
    /// [`ask_through`](Self::ask_through).
    ///
    /// A front end that wants the last word gives its hook to
    /// [`on_tool_approval`](ActonAIBuilder::on_tool_approval) instead. That
    /// one is always installed, and is asked about every call the list
    /// lets through.
    pub fn ask<H>(mut self, hook: H) -> Self
    where
        H: ApprovalHookFn + 'static,
    {
        self.approval = Approval::Ask(Arc::new(hook));
        self
    }

    /// Has the approval desk rule on every call before it runs: by the
    /// approval mode, and by asking whoever [staffs](Approvals::staff) it.
    ///
    /// Launch opens the desk, and
    /// [`ActonAI::approvals`](crate::facade::ActonAI::approvals) returns
    /// it. With a `[tool_policy] allow` list in force the listed tools run
    /// without a question, unless the approval mode is `deny`.
    pub fn ask_through(mut self, approvals: &Approvals) -> Self {
        self.approval = Approval::Desk(approvals.clone());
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
    ///    section, no sandbox was set on the builder before, and
    ///    [`SANDBOX_BY_DEFAULT`] holds;
    /// 4. approval before a call that could change something, unless the
    ///    tool policy in force at launch has an `allow` list. That is the
    ///    file's `[tool_policy]`, or the one given to
    ///    [`tool_policy`](Self::tool_policy), which replaces it;
    /// 5. the built-in tools.
    ///
    /// Anything set on the builder afterwards wins, as with any two
    /// builder calls. See the [module documentation](crate::safe_defaults).
    ///
    /// The sandbox runs a second copy of your program, so `main` must
    /// begin with
    /// [`run_if_sandbox_child`](crate::tools::sandbox::process::runner::run_if_sandbox_child).
    /// Launch fails with a configuration error when it does not.
    /// [`ActonAI::approval_in_force`](crate::facade::ActonAI::approval_in_force)
    /// and [`ActonAI::sandbox_config`](crate::facade::ActonAI::sandbox_config)
    /// say what launch settled on.
    ///
    /// # Errors
    ///
    /// Whatever [`apply_config`](Self::apply_config) refuses.
    pub fn with_safe_defaults(
        self,
        config: ActonAIConfig,
        defaults: SafeDefaults,
    ) -> Result<Self, ActonAIError> {
        let no_sandbox_section = config.sandbox.is_none();

        let mut builder = self.apply_config(config)?.workspace(&defaults.workspace);
        // A sandbox set on the builder before this call stays, as it does
        // under `apply_config`: it may be stricter than the default.
        let sandboxed_by_default =
            no_sandbox_section && SANDBOX_BY_DEFAULT && !builder.has_sandbox();
        if sandboxed_by_default {
            builder = builder.with_process_sandbox_config(default_sandbox());
        }
        // Who is asked is settled at launch, from the tool policy that
        // wins. A later `.tool_policy(..)` replaces the file's section, and
        // an allowlist that was replaced approves nothing.
        builder.safe_approval = Some(defaults.approval);
        tracing::info!(
            workspace = %defaults.workspace.display(),
            sandbox_default = sandboxed_by_default,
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

/// Every folder on this machine that one of the project's own applications
/// keeps a ChatGPT sign-in in, whether or not it exists: the `acton-ai`
/// command's, the one that `ACTON_AI_CHATGPT_DIR` puts in its place, and the
/// desktop application's.
///
/// The tokens in them are files, and the default sandbox lets a shell
/// command read the whole disk. So a run closes all of them with
/// [`keep_tools_out_of`](ActonAIBuilder::keep_tools_out_of), whichever
/// application it belongs to and whichever model answers. The folder of an
/// application of your own is not on this list: name it yourself.
///
/// A folder that is not there yet is closed as well. The file tools refuse
/// it by name. The sandbox looks again before each command, so the first
/// command after a sign-in is kept out of it. A command that was already
/// running when the folder was made is not.
///
/// ```rust
/// use acton_ai::prelude::*;
/// use acton_ai::safe_defaults::sign_in_folders;
///
/// let builder = sign_in_folders()
///     .into_iter()
///     .fold(ActonAI::builder(), ActonAIBuilder::keep_tools_out_of);
/// # let _ = builder;
/// ```
#[must_use]
pub fn sign_in_folders() -> Vec<PathBuf> {
    sign_in_folders_in(
        dirs::config_dir().as_deref(),
        std::env::var_os(SIGN_IN_FOLDER_ENV),
    )
}

/// Names another folder for the `acton-ai` command to keep its ChatGPT
/// sign-in in. Windows has no other way to move it, which this project's
/// tests need.
pub(crate) const SIGN_IN_FOLDER_ENV: &str = "ACTON_AI_CHATGPT_DIR";

/// [`sign_in_folders`], for a person whose configuration is in `config`
/// and whose environment names `moved`.
fn sign_in_folders_in(config: Option<&Path>, moved: Option<OsString>) -> Vec<PathBuf> {
    // The desktop application's second folder is for its own tests, which
    // sign in to a stand-in.
    const FOLDERS: [[&str; 2]; 3] = [
        ["acton-ai", "chatgpt"],
        ["acton-ai-desktop", "chatgpt"],
        ["acton-ai-desktop", "chatgpt-stand-in"],
    ];
    let moved = moved
        .filter(|folder| !folder.is_empty())
        .and_then(|folder| std::path::absolute(folder).ok());
    config
        .into_iter()
        .flat_map(|config| FOLDERS.map(|[app, folder]| config.join(app).join(folder)))
        .chain(moved)
        .collect()
}

/// The ruling when nobody can be asked: reading runs, changing does not.
pub(crate) async fn refuse_changes(invocation: ToolInvocation) -> ApprovalDecision {
    if needs_approval(&invocation.tool_name) {
        ApprovalDecision::deny(refusal::not_approved(&invocation.tool_name))
    } else {
        ApprovalDecision::Approve
    }
}

/// The ruling where the configuration has a list of tools that may run and
/// an approval mode that refuses changes. The mode comes first.
pub(crate) async fn refused_by_mode(invocation: ToolInvocation) -> ApprovalDecision {
    if needs_approval(&invocation.tool_name) {
        ApprovalDecision::deny(refusal::by_mode(&invocation.tool_name))
    } else {
        ApprovalDecision::AsListed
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_place_a_sign_in_can_be_in_is_named_and_a_moved_one_is_one_more() {
        let config = Path::new("config");
        let usual = [
            config.join("acton-ai").join("chatgpt"),
            config.join("acton-ai-desktop").join("chatgpt"),
            config.join("acton-ai-desktop").join("chatgpt-stand-in"),
        ];

        assert_eq!(sign_in_folders_in(Some(config), None), usual);
        assert_eq!(sign_in_folders_in(Some(config), Some("".into())), usual);

        // Moving it does not open the folder an earlier sign-in is in.
        let folders = sign_in_folders_in(Some(config), Some("moved".into()));
        assert_eq!(folders[..3], usual);
        assert!(folders[3].is_absolute() && folders[3].ends_with("moved"));

        assert_eq!(sign_in_folders_in(None, Some("moved".into())).len(), 1);
    }
}
