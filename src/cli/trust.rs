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

use crate::approval::desk::{ApprovalRules, Approvals};
use crate::cli::error::CliError;
use crate::config::{ApprovalMode, CliFileConfig};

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

    /// Accept, for this run, every setting of ./acton-ai.toml in the
    /// current folder.
    ///
    /// A file found in the folder may not switch the sandbox off, approve
    /// tools, start programs or send a key to an address until you agree to
    /// it. A chat asks. Other commands stop and say what the file wants,
    /// unless this flag is given or ACTON_AI_TRUST_PROJECT_CONFIG=1 is set.
    /// A file named with --config needs neither.
    #[arg(long, global = true)]
    pub trust_project_config: bool,
}

/// The resolved answers for one invocation.
#[derive(Debug, Clone)]
pub struct Trust {
    /// The directory the file and shell tools are confined to.
    pub workspace: PathBuf,
    /// What happens to a call nobody approved in writing.
    pub approval: ApprovalMode,
    /// Whether somebody named that mode, with the flag or in the
    /// configuration. A `deny` that is only this run's default leaves the
    /// tools that were approved in writing running.
    pub approval_named: bool,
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

        let named = args.approval.or_else(|| cli.and_then(|cli| cli.approval));
        let approval = named.unwrap_or(if interactive {
            ApprovalMode::Ask
        } else {
            ApprovalMode::Deny
        });

        Ok(Self {
            workspace,
            approval,
            approval_named: named.is_some(),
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
    /// tools its definition approved. Two runs keep their approvals all the
    /// same: one whose mode can change, and one that was told to refuse,
    /// which comes before any list.
    #[must_use]
    pub fn approvals(&self, config_has_allowlist: bool) -> Option<Approvals> {
        let told_to_refuse = self.approval_named && self.approval == ApprovalMode::Deny;
        let nothing_to_ask =
            self.approval == ApprovalMode::Auto || config_has_allowlist || self.only_preapproved;
        if nothing_to_ask && !told_to_refuse && !self.adjustable {
            return None;
        }
        Some(if self.approval_named {
            Approvals::new(ApprovalRules {
                mode: self.approval,
                preapproved: self.preapproved.clone(),
            })
        } else if self.approval == ApprovalMode::Deny {
            Approvals::refusing_by_default(self.preapproved.iter().cloned())
        } else {
            Approvals::as_configured()
        })
    }
}

pub use crate::approval::needs_approval;
pub use crate::safe_defaults::{default_sandbox, SANDBOX_BY_DEFAULT};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn trust(mode: ApprovalMode) -> Trust {
        Trust {
            workspace: PathBuf::from("/"),
            approval: mode,
            approval_named: false,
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
        // Also with an allowlist, which a change to `deny` comes before.
        assert!(chat.approvals(true).is_some());
    }

    #[test]
    fn a_run_that_was_told_to_refuse_keeps_its_approvals_beside_a_list() {
        let told = Trust {
            approval_named: true,
            ..trust(ApprovalMode::Deny)
        };
        assert!(told.approvals(true).is_some());
        assert!(told.with_only(["bash"]).approvals(false).is_some());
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
