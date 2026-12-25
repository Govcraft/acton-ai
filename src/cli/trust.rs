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

use std::collections::BTreeSet;
use std::future::Future;
use std::io::Write as _;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::cli::error::CliError;
use crate::config::{ApprovalMode, CliFileConfig};
use crate::conversation::EXIT_CONVERSATION_TOOL;
use crate::extract::STRUCTURED_OUTPUT_TOOL;
use crate::policy::{name_matches, ApprovalDecision, ToolInvocation};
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
#[derive(Clone)]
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
    /// How to ask, when asking is possible.
    pub prompter: Option<Arc<dyn Prompter>>,
}

impl std::fmt::Debug for Trust {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trust")
            .field("workspace", &self.workspace)
            .field("approval", &self.approval)
            .field("agents_md", &self.agents_md)
            .field("preapproved", &self.preapproved)
            .field("only_preapproved", &self.only_preapproved)
            .field("prompter", &self.prompter.is_some())
            .finish()
    }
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
                CliError::configuration(format!(
                    "cannot read the current directory to use as the workspace: {error}"
                ))
            })?,
        };
        let workspace = requested.canonicalize().map_err(|error| {
            CliError::configuration(format!(
                "cannot use '{}' as the workspace: {error}",
                requested.display()
            ))
        })?;
        if !workspace.is_dir() {
            return Err(CliError::configuration(format!(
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
            prompter: None,
        })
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

    /// Supplies the way to ask a person. Without one, `ask` refuses.
    #[must_use]
    pub fn with_prompter(mut self, prompter: Arc<dyn Prompter>) -> Self {
        self.prompter = Some(prompter);
        self
    }

    /// Builds the approval gate for this run.
    ///
    /// `None` when nothing would ever be refused or asked about, so the
    /// prompt loop keeps its no-policy fast path: the mode is `auto`, the
    /// config carries an allowlist and every call that reaches the hook has
    /// therefore already been approved in writing, or the run offers only
    /// tools its definition approved.
    #[must_use]
    pub fn gate(&self, config_has_allowlist: bool) -> Option<Arc<ApprovalGate>> {
        if self.approval == ApprovalMode::Auto || config_has_allowlist || self.only_preapproved {
            return None;
        }
        Some(Arc::new(ApprovalGate {
            mode: self.approval,
            preapproved: self.preapproved.clone(),
            prompter: self.prompter.clone(),
            remembered: Mutex::new(BTreeSet::new()),
            warned: Mutex::new(BTreeSet::new()),
            asking: tokio::sync::Mutex::new(()),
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
        .with_read_exec_paths([PathBuf::from("/")])
        .with_env_allowlist(DEFAULT_SANDBOX_ENV.iter().copied())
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
];

/// Whether a call to this tool has to be approved before it runs.
#[must_use]
pub fn needs_approval(tool_name: &str) -> bool {
    !READ_ONLY_TOOLS.contains(&tool_name)
}

/// What a person answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Run this call.
    Yes,
    /// Run this call, and stop asking about this tool until the process
    /// exits.
    Always,
    /// Do not run this call.
    No,
}

/// The future a [`Prompter`] returns.
pub type AnswerFuture = Pin<Box<dyn Future<Output = Answer> + Send>>;

/// A way to put one tool call in front of a person.
pub trait Prompter: Send + Sync {
    /// Shows the call and waits for the answer.
    fn ask(&self, invocation: &ToolInvocation) -> AnswerFuture;
}

/// Decides the calls nobody approved in writing.
pub struct ApprovalGate {
    mode: ApprovalMode,
    preapproved: Vec<String>,
    prompter: Option<Arc<dyn Prompter>>,
    /// Tools the person answered "always" for.
    remembered: Mutex<BTreeSet<String>>,
    /// Tools already reported as refused, so the hint appears once each.
    warned: Mutex<BTreeSet<String>>,
    /// One question on the terminal at a time, even when calls overlap.
    asking: tokio::sync::Mutex<()>,
}

impl std::fmt::Debug for ApprovalGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApprovalGate")
            .field("mode", &self.mode)
            .field("preapproved", &self.preapproved)
            .field("prompter", &self.prompter.is_some())
            .finish_non_exhaustive()
    }
}

impl ApprovalGate {
    /// Decides one call. This is the body of the tool-approval hook.
    pub async fn decide(&self, invocation: ToolInvocation) -> ApprovalDecision {
        let tool = invocation.tool_name.clone();
        if !needs_approval(&tool) || self.is_preapproved(&tool) {
            return ApprovalDecision::Approve;
        }

        let prompter = match (self.mode, &self.prompter) {
            (ApprovalMode::Auto, _) => return ApprovalDecision::Approve,
            (ApprovalMode::Ask, Some(prompter)) => prompter,
            (ApprovalMode::Ask | ApprovalMode::Deny, _) => return self.refuse(&tool),
        };

        // Hold the terminal for one question at a time. A call that waited
        // behind an "always" for the same tool no longer needs to ask.
        let _turn = self.asking.lock().await;
        if self.is_preapproved(&tool) {
            return ApprovalDecision::Approve;
        }
        match prompter.ask(&invocation).await {
            Answer::Yes => ApprovalDecision::Approve,
            Answer::Always => {
                lock(&self.remembered).insert(tool);
                ApprovalDecision::Approve
            }
            Answer::No => ApprovalDecision::deny(format!(
                "The user declined this `{tool}` call, so it did not run. Do not retry it \
                 unless they ask. Continue another way, or ask them what to do instead."
            )),
        }
    }

    fn is_preapproved(&self, tool: &str) -> bool {
        self.preapproved
            .iter()
            .any(|pattern| name_matches(pattern, tool))
            || lock(&self.remembered).contains(tool)
    }

    /// Refuses a call that nobody is available to approve, and says once on
    /// stderr how to approve it next time.
    fn refuse(&self, tool: &str) -> ApprovalDecision {
        if lock(&self.warned).insert(tool.to_string()) {
            tracing::warn!(
                "`{tool}` was refused: it can change things and this run has nobody to ask. \
                 Approve it with --approval auto, or name it under [tool_policy] allow."
            );
        }
        ApprovalDecision::deny(format!(
            "`{tool}` is not approved for this run, so it did not run. Do not retry it. \
             Continue without it, or say what you could not do."
        ))
    }
}

/// Locks a set whose contents cannot be left half-updated.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Longest argument preview shown before a question.
const PREVIEW_MAX_CHARS: usize = 2000;

/// What the person is shown: the one argument that says what the call does,
/// or the whole argument object when no single field does.
#[must_use]
pub fn describe(invocation: &ToolInvocation) -> String {
    let arguments = &invocation.arguments;
    let salient = ["command", "path", "url"]
        .iter()
        .find_map(|key| arguments.get(key).and_then(serde_json::Value::as_str));
    let text = match salient {
        Some(value) => value.to_string(),
        None => serde_json::to_string_pretty(arguments).unwrap_or_else(|_| arguments.to_string()),
    };
    let clean = sanitize_block(&text);
    if clean.chars().count() <= PREVIEW_MAX_CHARS {
        clean
    } else {
        let cut: String = clean.chars().take(PREVIEW_MAX_CHARS).collect();
        format!("{cut}…")
    }
}

/// Removes anything that could make the terminal show a different call from
/// the one being approved: control characters and Unicode direction
/// overrides. Line breaks stay, because a multi-line command has to be read
/// in full.
fn sanitize_block(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\n' => '\n',
            '\t' => ' ',
            c if c.is_control() => char::REPLACEMENT_CHARACTER,
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => {
                char::REPLACEMENT_CHARACTER
            }
            c => c,
        })
        .collect()
}

/// Asks on the controlling terminal, one key per answer.
///
/// The question goes to stderr so stdout stays the assistant's text. The key
/// is read in raw mode rather than as a line: a line read on a helper thread
/// cannot be interrupted, and one left blocked after a cancelled turn would
/// swallow the next thing typed at the chat prompt.
pub struct TerminalPrompter {
    /// Run before the question is drawn, to clear a spinner off the line.
    before: Box<dyn Fn() + Send + Sync>,
}

impl TerminalPrompter {
    /// Creates a prompter that calls `before` ahead of each question.
    #[must_use]
    pub fn new(before: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            before: Box::new(before),
        }
    }
}

impl Prompter for TerminalPrompter {
    fn ask(&self, invocation: &ToolInvocation) -> AnswerFuture {
        (self.before)();
        let tool = sanitize_block(&invocation.tool_name).replace('\n', " ");
        let preview = describe(invocation);
        Box::pin(async move {
            let cancelled = Arc::new(AtomicBool::new(false));
            // Dropping this future, as a cancelled turn does, releases the
            // terminal instead of leaving a thread holding it in raw mode.
            let _release = CancelOnDrop(Arc::clone(&cancelled));
            tokio::task::spawn_blocking(move || read_answer(&tool, &preview, &cancelled))
                .await
                .unwrap_or(Answer::No)
        })
    }
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn read_answer(tool: &str, preview: &str, cancelled: &AtomicBool) -> Answer {
    use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};

    let mut stderr = std::io::stderr();
    let indented = preview.replace('\n', "\n    ");
    let _ = write!(
        stderr,
        "\n  Allow {tool}?\n    {indented}\n  [y] yes   [a] always this session   [n] no  "
    );
    let _ = stderr.flush();

    if crossterm::terminal::enable_raw_mode().is_err() {
        let _ = writeln!(stderr, "no (cannot read the terminal)");
        return Answer::No;
    }
    let answer = loop {
        if cancelled.load(Ordering::Relaxed) {
            break Answer::No;
        }
        match event::poll(Duration::from_millis(100)) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(_) => break Answer::No,
        }
        let Ok(Event::Key(key)) = event::read() else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'd') if control => break Answer::No,
            KeyCode::Char('y' | 'Y') => break Answer::Yes,
            KeyCode::Char('a' | 'A') => break Answer::Always,
            KeyCode::Char('n' | 'N') | KeyCode::Esc => break Answer::No,
            _ => {}
        }
    };
    let _ = crossterm::terminal::disable_raw_mode();
    let _ = writeln!(
        stderr,
        "{}",
        match answer {
            Answer::Yes => "yes",
            Answer::Always => "always",
            Answer::No => "no",
        }
    );
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            tool_name: tool.to_string(),
            arguments,
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            agent: None,
            delegated_by: None,
        }
    }

    /// Answers every question the same way and counts them.
    struct Scripted {
        answer: Answer,
        asked: AtomicUsize,
    }

    impl Scripted {
        fn new(answer: Answer) -> Arc<Self> {
            Arc::new(Self {
                answer,
                asked: AtomicUsize::new(0),
            })
        }
    }

    impl Prompter for Scripted {
        fn ask(&self, _invocation: &ToolInvocation) -> AnswerFuture {
            self.asked.fetch_add(1, Ordering::Relaxed);
            let answer = self.answer;
            Box::pin(async move { answer })
        }
    }

    fn trust(mode: ApprovalMode) -> Trust {
        Trust {
            workspace: PathBuf::from("/"),
            approval: mode,
            agents_md: true,
            preapproved: Vec::new(),
            only_preapproved: false,
            prompter: None,
        }
    }

    #[test]
    fn reading_tools_run_without_approval_and_changing_tools_wait_for_it() {
        for tool in ["read_file", "grep", "glob", "list_directory", "calculate"] {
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
    fn auto_mode_and_a_written_allowlist_need_no_gate_at_all() {
        assert!(trust(ApprovalMode::Auto).gate(false).is_none());
        assert!(trust(ApprovalMode::Deny).gate(true).is_none());
        assert!(trust(ApprovalMode::Deny).gate(false).is_some());
        assert!(trust(ApprovalMode::Deny)
            .with_only(["bash"])
            .gate(false)
            .is_none());
    }

    #[tokio::test]
    async fn an_unattended_run_refuses_a_shell_command_but_still_reads_files() {
        let gate = trust(ApprovalMode::Deny).gate(false).expect("a gate");

        let refused = gate
            .decide(call("bash", json!({"command": "rm -rf ."})))
            .await;
        let ApprovalDecision::Deny { reason } = refused else {
            panic!("an unapproved shell command must not run");
        };
        assert!(reason.contains("not approved"), "{reason}");

        let read = gate
            .decide(call("read_file", json!({"path": "a.txt"})))
            .await;
        assert_eq!(read, ApprovalDecision::Approve);
    }

    #[tokio::test]
    async fn a_tool_named_in_the_job_runs_without_asking() {
        let gate = trust(ApprovalMode::Deny)
            .with_preapproved(["bash", "mcp__docs__*"])
            .gate(false)
            .expect("a gate");

        for tool in ["bash", "mcp__docs__search"] {
            assert_eq!(
                gate.decide(call(tool, json!({}))).await,
                ApprovalDecision::Approve,
                "{tool} was named by the operator"
            );
        }
        assert!(matches!(
            gate.decide(call("write_file", json!({}))).await,
            ApprovalDecision::Deny { .. }
        ));
    }

    #[tokio::test]
    async fn asking_without_a_terminal_refuses_instead_of_running() {
        let gate = trust(ApprovalMode::Ask).gate(false).expect("a gate");
        assert!(matches!(
            gate.decide(call("bash", json!({"command": "ls"}))).await,
            ApprovalDecision::Deny { .. }
        ));
    }

    #[tokio::test]
    async fn yes_runs_one_call_and_the_next_one_asks_again() {
        let prompter = Scripted::new(Answer::Yes);
        let gate = trust(ApprovalMode::Ask)
            .with_prompter(prompter.clone())
            .gate(false)
            .expect("a gate");

        for _ in 0..2 {
            assert_eq!(
                gate.decide(call("bash", json!({"command": "ls"}))).await,
                ApprovalDecision::Approve
            );
        }
        assert_eq!(prompter.asked.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn always_stops_asking_about_that_tool_only() {
        let prompter = Scripted::new(Answer::Always);
        let gate = trust(ApprovalMode::Ask)
            .with_prompter(prompter.clone())
            .gate(false)
            .expect("a gate");

        for _ in 0..3 {
            gate.decide(call("bash", json!({"command": "ls"}))).await;
        }
        assert_eq!(prompter.asked.load(Ordering::Relaxed), 1);

        gate.decide(call("write_file", json!({"path": "a"}))).await;
        assert_eq!(prompter.asked.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn no_tells_the_model_the_user_declined() {
        let gate = trust(ApprovalMode::Ask)
            .with_prompter(Scripted::new(Answer::No))
            .gate(false)
            .expect("a gate");

        let ApprovalDecision::Deny { reason } =
            gate.decide(call("bash", json!({"command": "ls"}))).await
        else {
            panic!("a declined call must not run");
        };
        assert!(reason.contains("declined"), "{reason}");
    }

    #[test]
    fn the_question_shows_the_whole_command_and_no_terminal_tricks() {
        let shown = describe(&call(
            "bash",
            json!({"command": "echo safe\n\u{1b}[2Krm -rf ~\u{202e}"}),
        ));
        assert!(shown.contains("echo safe\n"), "line breaks stay readable");
        assert!(shown.contains("rm -rf ~"), "the hidden command is visible");
        assert!(!shown.contains('\u{1b}'), "no escape sequences");
        assert!(!shown.contains('\u{202e}'), "no direction overrides");
    }

    #[test]
    fn a_tool_with_no_obvious_argument_shows_all_of_them() {
        let shown = describe(&call("mcp__crm__update", json!({"id": 7, "tier": "gold"})));
        assert!(shown.contains("\"id\": 7") && shown.contains("\"tier\": \"gold\""));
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
