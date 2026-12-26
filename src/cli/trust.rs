//! What a CLI run may touch, and who has to say yes first.
//!
//! Three defaults make a fresh `acton-ai` safe to point at a project:
//!
//! - **A workspace.** The filesystem built-ins are confined to one directory:
//!   the current one, or `--workspace`.
//! - **A sandbox.** Shell commands and file writes run in a child process
//!   that starts in the workspace. On Linux the kernel refuses writes
//!   anywhere else. A `[sandbox]` section replaces this profile, and
//!   `[sandbox] enabled = false` switches it off.
//! - **Approval.** A tool that can change something waits for a yes. An
//!   interactive chat asks on the terminal. A run with nobody to ask refuses
//!   the call and tells the model why, unless the operator approved the tool
//!   in writing.
//!
//! "In writing" means the tool is named under `[tool_policy] allow` or in a
//! job's `tools` list, or the run was started with `--approval auto`.

use std::path::PathBuf;
use std::time::Duration;

use crate::cli::approval::{ApprovalRules, Approvals};
use crate::cli::error::CliError;
use crate::config::{ApprovalMode, CliFileConfig};
use crate::conversation::EXIT_CONVERSATION_TOOL;
use crate::extract::STRUCTURED_OUTPUT_TOOL;
use crate::memory::MEMORY_SEARCH_TOOL;
use crate::tools::builtins::GET_CONTEXT_REMAINING_TOOL;
use crate::tools::sandbox::{HardeningMode, ProcessSandboxConfig};

/// Flags that decide what a run may touch.
#[derive(Debug, Clone, Default, clap::Args)]
pub struct TrustArgs {
    /// Directory the file and shell tools are confined to.
    ///
    /// Defaults to the current directory.
    #[arg(long, global = true, value_name = "DIR")]
    pub workspace: Option<PathBuf>,

    /// What to do when the model asks for a tool that can change something:
    /// ask, auto or deny.
    ///
    /// Defaults to ask in an interactive chat and deny everywhere else.
    /// Tools named under [tool_policy] allow, or in a job's tools list, are
    /// already approved.
    #[arg(long, global = true, value_name = "MODE")]
    pub approval: Option<ApprovalMode>,
}

/// The resolved answers for one invocation.
#[derive(Debug, Clone)]
pub struct Trust {
    /// The directory the file and shell tools are confined to.
    pub workspace: PathBuf,
    /// What happens to a call nobody approved in writing.
    pub approval: ApprovalMode,
    /// Whether `AGENTS.md` files join the system prompt.
    pub agents_md: bool,
    /// Tool names the operator approved for this run, beyond the config's
    /// allowlist. A job's `tools` list lands here.
    pub preapproved: Vec<String>,
    /// Whether the run offers the model the approved tools and no others.
    ///
    /// A job that lists its tools is such a run. Every tool that can execute
    /// was approved in writing, so no gate is installed, and a call to
    /// anything else gets the loop's own "not found" answer.
    pub only_preapproved: bool,
    /// Whether the approval mode can change while the run is going, as it
    /// can in a chat with a person at the keyboard. Such a run keeps its
    /// approvals even while the mode is `auto`, so that `ask` has somewhere
    /// to take effect.
    pub adjustable: bool,
}

impl Trust {
    /// Resolves the flags against the `[cli]` section.
    ///
    /// `interactive` says whether a person is at the terminal for the whole
    /// run. It picks the default approval mode and nothing else: an explicit
    /// flag or config value always wins.
    ///
    /// # Errors
    ///
    /// Fails when the workspace is not an existing directory.
    pub fn resolve(
        args: &TrustArgs,
        cli: Option<&CliFileConfig>,
        interactive: bool,
    ) -> Result<Self, CliError> {
        let requested = match &args.workspace {
            Some(path) => path.clone(),
            None => std::env::current_dir().map_err(|error| {
                CliError::request(format!(
                    "cannot read the current directory to use as the workspace: {error}"
                ))
            })?,
        };
        let workspace = requested.canonicalize().map_err(|error| {
            CliError::request(format!(
                "cannot use '{}' as the workspace: {error}",
                requested.display()
            ))
        })?;
        if !workspace.is_dir() {
            return Err(CliError::request(format!(
                "workspace '{}' is not a directory",
                workspace.display()
            )));
        }

        let approval = args
            .approval
            .or_else(|| cli.and_then(|cli| cli.approval))
            .unwrap_or(if interactive {
                ApprovalMode::Ask
            } else {
                ApprovalMode::Deny
            });

        Ok(Self {
            workspace,
            approval,
            agents_md: cli.and_then(|cli| cli.agents_md).unwrap_or(true),
            preapproved: Vec::new(),
            only_preapproved: false,
            adjustable: false,
        })
    }

    /// Lets the approval mode be changed during the run.
    #[must_use]
    pub fn adjustable(mut self) -> Self {
        self.adjustable = true;
        self
    }

    /// Approves these tool names for this run.
    #[must_use]
    pub fn with_preapproved<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.preapproved.extend(names.into_iter().map(Into::into));
        self
    }

    /// Approves these tool names and records that the run offers no others.
    #[must_use]
    pub fn with_only<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.only_preapproved = true;
        self.with_preapproved(names)
    }

    /// The approvals this run needs, to be opened once the runtime is up.
    ///
    /// `None` when nothing would ever be refused or asked about, so the
    /// prompt loop keeps its no-policy fast path: the mode is `auto`, the
    /// config carries an allowlist and every call that reaches the hook has
    /// therefore already been approved in writing, or the run offers only
    /// tools its definition approved. A run whose mode can change keeps its
    /// approvals in `auto` too, where they approve every call until the
    /// mode is changed.
    #[must_use]
    pub fn approvals(&self, config_has_allowlist: bool) -> Option<Approvals> {
        let never_asks = self.approval == ApprovalMode::Auto && !self.adjustable;
        if never_asks || config_has_allowlist || self.only_preapproved {
            return None;
        }
        Some(Approvals::new(ApprovalRules {
            mode: self.approval,
            preapproved: self.preapproved.clone(),
        }))
    }
}

/// The sandbox the CLI uses when the config has no `[sandbox]` section.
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

/// Whether the CLI turns [`default_sandbox`] on when the config has no
/// `[sandbox]` section.
///
/// It does on Unix. On Windows it does not: the child-process sandbox has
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

/// Tools that only read, compute, or talk to the harness itself.
///
/// Everything else waits for approval: shell commands, file writes, network
/// fetches, and every MCP or custom tool, whose effects the CLI cannot know.
const READ_ONLY_TOOLS: &[&str] = &[
    "read_file",
    "list_directory",
    "glob",
    "grep",
    "calculate",
    "update_plan",
    "list_skills",
    "activate_skill",
    GET_CONTEXT_REMAINING_TOOL,
    EXIT_CONVERSATION_TOOL,
    STRUCTURED_OUTPUT_TOOL,
    // A search reads, and can ask only the one service the operator's
    // config names. `web_fetch` waits because it can POST to any address.
    crate::tools::builtins::WEB_SEARCH_TOOL,
    // Looking a saved fact up changes nothing. Saving, correcting and
    // forgetting one change what every later chat is told, so they wait.
    MEMORY_SEARCH_TOOL,
];

/// Whether a call to this tool has to be approved before it runs.
#[must_use]
pub fn needs_approval(tool_name: &str) -> bool {
    !READ_ONLY_TOOLS.contains(&tool_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trust(mode: ApprovalMode) -> Trust {
        Trust {
            workspace: PathBuf::from("/"),
            approval: mode,
            agents_md: true,
            preapproved: Vec::new(),
            only_preapproved: false,
            adjustable: false,
        }
    }

    #[test]
    fn reading_tools_run_without_approval_and_changing_tools_wait_for_it() {
        for tool in [
            "read_file",
            "grep",
            "glob",
            "list_directory",
            "calculate",
            "web_search",
        ] {
            assert!(!needs_approval(tool), "{tool} only reads");
        }
        for tool in [
            "bash",
            "write_file",
            "edit_file",
            "web_fetch",
            "mcp__github__create_issue",
            "a_custom_tool",
        ] {
            assert!(needs_approval(tool), "{tool} can change something");
        }
    }

    #[test]
    fn a_person_at_the_terminal_is_asked_and_an_unattended_run_refuses() {
        let args = TrustArgs::default();
        let chat = Trust::resolve(&args, None, true).expect("the current directory resolves");
        let job = Trust::resolve(&args, None, false).expect("the current directory resolves");
        assert_eq!(chat.approval, ApprovalMode::Ask);
        assert_eq!(job.approval, ApprovalMode::Deny);
    }

    #[test]
    fn the_flag_beats_the_config_which_beats_the_default() {
        let config = CliFileConfig {
            approval: Some(ApprovalMode::Auto),
            ..CliFileConfig::default()
        };
        let from_config =
            Trust::resolve(&TrustArgs::default(), Some(&config), false).expect("resolves");
        assert_eq!(from_config.approval, ApprovalMode::Auto);

        let flagged = TrustArgs {
            approval: Some(ApprovalMode::Deny),
            ..TrustArgs::default()
        };
        let from_flag = Trust::resolve(&flagged, Some(&config), true).expect("resolves");
        assert_eq!(from_flag.approval, ApprovalMode::Deny);
    }

    #[test]
    fn a_workspace_that_does_not_exist_is_refused_before_anything_runs() {
        let args = TrustArgs {
            workspace: Some(PathBuf::from("/definitely/not/a/real/directory")),
            ..TrustArgs::default()
        };
        let error = Trust::resolve(&args, None, false).expect_err("no such directory");
        assert!(error.to_string().contains("workspace"), "{error}");
    }

    #[test]
    fn auto_mode_and_a_written_allowlist_need_no_approvals_at_all() {
        assert!(trust(ApprovalMode::Auto).approvals(false).is_none());
        assert!(trust(ApprovalMode::Deny).approvals(true).is_none());
        assert!(trust(ApprovalMode::Deny).approvals(false).is_some());
        assert!(trust(ApprovalMode::Deny)
            .with_only(["bash"])
            .approvals(false)
            .is_none());
    }

    #[test]
    fn a_run_whose_mode_can_change_keeps_its_approvals_while_it_is_auto() {
        let chat = trust(ApprovalMode::Auto).adjustable();
        assert!(chat.approvals(false).is_some());
        // A written allowlist still decides everything by itself.
        assert!(chat.approvals(true).is_none());
    }

    /// The profile has to be one the sandbox accepts on the platform it is
    /// built for. `/` is not an absolute path on Windows, and naming it there
    /// once made every CLI run fail before it started.
    #[test]
    fn the_default_sandbox_names_only_paths_this_platform_calls_absolute() {
        let sandbox = default_sandbox();

        assert!(sandbox
            .read_exec_paths
            .iter()
            .all(|path| path.is_absolute()));
        assert_eq!(sandbox.read_exec_paths.is_empty(), cfg!(windows));
        assert_eq!(SANDBOX_BY_DEFAULT, cfg!(unix));
    }

    #[test]
    fn the_default_sandbox_keeps_secrets_out_and_lets_toolchains_run() {
        let sandbox = default_sandbox();
        assert!(sandbox.validate().is_ok());
        assert!(!sandbox
            .env_allowlist
            .iter()
            .any(|name| name.contains("KEY") || name.contains("TOKEN")));
        assert_eq!(sandbox.memory_limit, None);
        assert!(sandbox.timeout > Duration::from_secs(600));
    }
}
