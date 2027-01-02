//! Bash command execution built-in tool.
//!
//! Executes shell commands with timeout and output capture. On Windows the
//! shell is the bash that Git for Windows brings.

use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use acton_sandbox::RunningCommand;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::time::timeout;

/// Bash command execution tool executor.
///
/// Executes shell commands and captures output. A command that runs into its
/// time limit, or whose execution is dropped, is stopped together with
/// everything it started. One that finishes keeps what it left running in
/// the background.
#[derive(Debug, Clone)]
pub struct BashTool {
    /// Default timeout in seconds
    default_timeout: u64,
    /// Maximum allowed timeout in seconds
    max_timeout: u64,
    /// The directory commands run in, and may not leave.
    ///
    /// `None` runs them wherever the host process is, which is right for a
    /// single-workspace CLI and wrong for a daemon serving several.
    root: Option<PathBuf>,
    /// Folders this tool is kept out of, wherever they lie.
    kept_out: Vec<PathBuf>,
    /// Environment variables a command does not inherit.
    withheld_env: Vec<String>,
    /// Whether commands stay in the host process's group.
    in_callers_group: bool,
}

impl Default for BashTool {
    fn default() -> Self {
        Self {
            default_timeout: 120,
            max_timeout: 600,
            root: None,
            kept_out: Vec::new(),
            withheld_env: Vec::new(),
            in_callers_group: false,
        }
    }
}

/// Arguments for the bash tool.
#[derive(Debug, Deserialize)]
struct BashArgs {
    /// Command to execute
    command: String,
    /// Timeout in seconds (default: 120, max: 600)
    #[serde(default)]
    timeout: Option<u64>,
    /// Working directory (default: current directory)
    #[serde(default)]
    cwd: Option<String>,
}

impl BashArgs {
    /// The arguments of a call that has a command to run.
    fn to_run(args: Value) -> Result<Self, ToolError> {
        let args: Self = serde_json::from_value(args)
            .map_err(|e| ToolError::validation_failed("bash", format!("invalid arguments: {e}")))?;
        if args.command.is_empty() {
            return Err(ToolError::validation_failed(
                "bash",
                "command cannot be empty",
            ));
        }
        Ok(args)
    }
}

/// Maximum output size to capture (1MB).
const MAX_OUTPUT_SIZE: usize = 1024 * 1024;

impl BashTool {
    /// Creates a new bash tool with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Confines commands to `root`: they start there, and may not name a
    /// working directory outside it.
    #[must_use]
    pub fn with_root(mut self, root: PathBuf) -> Self {
        self.root = Some(root);
        self
    }

    /// Keeps this tool out of `folders`, even inside its root: where a
    /// sign-in is stored, say.
    #[must_use]
    pub fn with_kept_out(mut self, folders: Vec<PathBuf>) -> Self {
        self.kept_out = folders;
        self
    }

    /// The directory commands are confined to, if any.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Keeps the named environment variables out of every command.
    ///
    /// A command the model writes inherits the host process's environment,
    /// and `env` prints it. This is for the variables the host needs and
    /// the command does not, such as the API key the model is called with.
    /// A runtime does this by itself for its own providers' keys.
    #[must_use]
    pub fn without_env(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.withheld_env.extend(names.into_iter().map(Into::into));
        self
    }

    /// Leaves commands in the host process's group, for the sandbox's child:
    /// it is stopped as a group, and its command has to be part of that.
    #[must_use]
    pub(crate) fn in_callers_group(mut self) -> Self {
        self.in_callers_group = true;
        self
    }

    /// Creates a new bash tool with custom timeout settings.
    #[must_use]
    pub fn with_timeouts(default_timeout: u64, max_timeout: u64) -> Self {
        Self {
            default_timeout,
            max_timeout,
            ..Self::default()
        }
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        use crate::messages::ToolDefinition;

        ToolConfig::new(ToolDefinition {
            idempotent: false,
            parallel: false,
            name: "bash".to_string(),
            description: "Use to execute a shell command and capture its output. Use for system operations, git commands, build tools, and anything else that requires a shell.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute"
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in SECONDS, not milliseconds (default: 120; values above 600 are clamped to 600)",
                        "minimum": 1
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Absolute path to working directory. Only specify if you need a different directory than the current one."
                    }
                },
                "required": ["command"]
            }),
        })
        .with_sandbox(true) // Mark as requiring sandbox by default
    }

    /// Truncates output if it exceeds the maximum size.
    fn truncate_output(output: &str) -> (String, bool) {
        if output.len() > MAX_OUTPUT_SIZE {
            let truncated = &output[..MAX_OUTPUT_SIZE];
            // Try to truncate at a line boundary
            let last_newline = truncated.rfind('\n').unwrap_or(MAX_OUTPUT_SIZE);
            (
                format!(
                    "{}\n\n... (output truncated, {} bytes total)",
                    &output[..last_newline],
                    output.len()
                ),
                true,
            )
        } else {
            (output.to_string(), false)
        }
    }
}

/// The bash of this system, asked to run `command` in `folder`.
#[cfg(not(windows))]
#[allow(clippy::unnecessary_wraps)]
pub(in crate::tools) fn bash_running(
    command: &str,
    folder: Option<&Path>,
) -> Result<Command, ToolError> {
    let mut bash = Command::new("bash");
    bash.arg("-c").arg(command);
    if let Some(folder) = folder {
        bash.current_dir(folder);
    }
    Ok(bash)
}

/// Git's bash, asked to run `command` in `folder`.
#[cfg(windows)]
pub(in crate::tools) fn bash_running(
    command: &str,
    folder: Option<&Path>,
) -> Result<Command, ToolError> {
    use crate::git_bash;
    let bash = git_bash::here(folder)
        .ok_or_else(|| ToolError::execution_failed("bash", git_bash::MISSING))?;
    Ok(git_bash::running(&bash, command, folder))
}

/// Whether a command's errors say the system refused it something.
fn was_refused(stderr: &str) -> bool {
    stderr.contains("Permission denied") || stderr.contains("Operation not permitted")
}

use super::beside_a_kept_out_folder;

impl ToolExecutorTrait for BashTool {
    fn cannot_work(&self, args: &Value) -> Option<ToolError> {
        BashArgs::to_run(args.clone()).err()
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let default_timeout = self.default_timeout;
        let max_timeout = self.max_timeout;
        let root = self.root.clone();
        let withheld_env = self.withheld_env.clone();
        let in_callers_group = self.in_callers_group;
        let kept_out = self.kept_out.clone();
        let started_in = self.root.clone().or_else(|| std::env::current_dir().ok());
        let validator =
            super::scoped_validator(self.root.as_ref()).with_kept_out(self.kept_out.clone());

        Box::pin(async move {
            let args = BashArgs::to_run(args)?;

            // Validate and set timeout
            let timeout_secs = args.timeout.unwrap_or(default_timeout).min(max_timeout);

            // Where the command runs. A confined tool starts in its root
            // and checks any requested directory against it; an unconfined
            // one keeps the older, looser checks.
            let working_dir = match args.cwd.as_deref() {
                Some(cwd) => {
                    let path = super::named_path("bash", root.as_deref(), cwd).map_err(|_| {
                        ToolError::validation_failed("bash", "cwd must be an absolute path")
                    })?;
                    let path = path.as_path();
                    if root.is_some() {
                        Some(
                            validator
                                .validate_directory(path)
                                .map_err(|e| ToolError::validation_failed("bash", e.to_string()))?,
                        )
                    } else {
                        if !path.exists() {
                            return Err(ToolError::execution_failed(
                                "bash",
                                format!("working directory does not exist: {cwd}"),
                            ));
                        }
                        if !path.is_dir() {
                            return Err(ToolError::execution_failed(
                                "bash",
                                format!("cwd is not a directory: {cwd}"),
                            ));
                        }
                        Some(path.to_path_buf())
                    }
                }
                None => root,
            };

            // Build the command
            let mut cmd = bash_running(&args.command, working_dir.as_deref())?;
            cmd.stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null());
            for name in &withheld_env {
                cmd.env_remove(name);
            }

            let spawn = if in_callers_group {
                RunningCommand::spawn_in_callers_group
            } else {
                RunningCommand::spawn
            };
            let mut running = spawn(&mut cmd).map_err(|e| {
                ToolError::execution_failed("bash", format!("failed to spawn process: {e}"))
            })?;

            // The time limit drops the wait, as does a caller that stops
            // waiting. Either one stops the command and all it started.
            let result = timeout(Duration::from_secs(timeout_secs), async move {
                let (stdout, stderr) = running.read_output().await?;
                let status = running.finish().await?;
                Ok::<_, std::io::Error>((status, stdout, stderr))
            })
            .await;

            match result {
                Ok(Ok((status, stdout_buf, stderr_buf))) => {
                    let stdout = String::from_utf8_lossy(&stdout_buf);
                    let stderr = String::from_utf8_lossy(&stderr_buf);

                    let (stdout_str, stdout_truncated) = Self::truncate_output(&stdout);
                    let (stderr_str, stderr_truncated) = Self::truncate_output(&stderr);

                    let exit_code = status.code().unwrap_or(-1);

                    let mut answer = json!({
                        "exit_code": exit_code,
                        "stdout": stdout_str,
                        "stderr": stderr_str,
                        "success": status.success(),
                        "truncated": stdout_truncated || stderr_truncated
                    });
                    if !status.success() && was_refused(&stderr) {
                        if let Some(note) = started_in
                            .as_deref()
                            .and_then(|base| beside_a_kept_out_folder(&kept_out, base))
                        {
                            answer["note"] = json!(note);
                        }
                    }
                    Ok(answer)
                }
                Ok(Err(e)) => Err(ToolError::execution_failed(
                    "bash",
                    format!("process error: {e}"),
                )),
                Err(_) => Err(ToolError::timeout(
                    "bash",
                    Duration::from_secs(timeout_secs),
                )),
            }
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args: BashArgs = serde_json::from_value(args.clone())
            .map_err(|e| ToolError::validation_failed("bash", format!("invalid arguments: {e}")))?;

        if args.command.is_empty() {
            return Err(ToolError::validation_failed(
                "bash",
                "command cannot be empty",
            ));
        }

        match ruins_the_machine(&args.command) {
            Some(what) => Err(ToolError::validation_failed(
                "bash",
                format!("the command is dangerous and was not run: it {what}"),
            )),
            None => Ok(()),
        }
    }

    fn requires_sandbox(&self) -> bool {
        true
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(self.default_timeout)
    }
}

/// Whether what lies at `name` below `/dev` can be written to without a loss:
/// it takes in everything, it is a stream, or it is a file in memory.
fn holds_nothing_to_lose(name: &str) -> bool {
    let streams = ["null", "zero", "full", "stdout", "stderr", "tty"];
    streams.contains(&name) || name.starts_with("shm/") || name.starts_with("fd/")
}

/// What a command does that nobody means, in words that follow "it".
///
/// A net for accidents, not a boundary: the approval and the sandbox are
/// that. So it goes by whole words, and `rm -rf /tmp/build` is not taken for
/// `rm -rf /`.
fn ruins_the_machine(command: &str) -> Option<&'static str> {
    let bare: String = command.chars().filter(|c| !c.is_whitespace()).collect();
    if bare.contains(":(){:|:&};:") {
        return Some("starts copies of itself without end");
    }
    let parts = command.split([';', '&', '|', '\n', '(', ')']);
    parts.into_iter().find_map(|part| {
        let mut words = part.split_whitespace().skip_while(|word| *word == "sudo");
        let program = words.next()?;
        let words: Vec<&str> = words.collect();
        let on_a_device = |name: &str| {
            let device = words.iter().find_map(|word| word.strip_prefix(name));
            device.is_some_and(|device| !holds_nothing_to_lose(device))
        };
        let recursive = |word: &&str| {
            *word == "--recursive"
                || (!word.starts_with("--") && word.starts_with('-') && word.contains(['r', 'R']))
        };
        match program {
            "rm" if words.iter().any(recursive)
                && words.iter().any(|word| matches!(*word, "/" | "/*")) =>
            {
                Some("deletes everything on the machine")
            }
            "dd" if on_a_device("of=/dev/") => Some("writes over a device"),
            _ if program.starts_with("mkfs") && on_a_device("/dev/") => {
                Some("makes a new file system on a device")
            }
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // On Windows these need Git for Windows, as the tool does.
    #[tokio::test]
    async fn bash_simple_command() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "echo 'hello world'"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert_eq!(result["exit_code"], 0);
        assert!(result["stdout"].as_str().unwrap().contains("hello world"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_does_not_pass_on_a_withheld_variable() {
        // PATH is set in every environment the tests run in, so nothing has
        // to be added to this process's own environment to have one to
        // withhold.
        let tool = BashTool::new().without_env(["PATH"]);
        let result = tool
            .execute(json!({
                "command": "/usr/bin/env | /usr/bin/grep -c '^PATH=' || true; echo \"home=${HOME:+set}\""
            }))
            .await
            .unwrap();

        let stdout = result["stdout"].as_str().unwrap();
        assert!(stdout.starts_with("0\n"), "PATH was passed on: {stdout}");
        // bash gives itself a default PATH variable but does not export it,
        // and the rest of the environment is untouched.
        assert!(stdout.contains("home=set"), "{stdout}");
    }

    #[tokio::test]
    async fn bash_with_stderr() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "echo 'error' >&2"
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        assert!(result["stderr"].as_str().unwrap().contains("error"));
    }

    #[tokio::test]
    async fn bash_exit_code() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "exit 42"
            }))
            .await
            .unwrap();

        assert!(!result["success"].as_bool().unwrap());
        assert_eq!(result["exit_code"], 42);
    }

    #[tokio::test]
    async fn bash_with_cwd() {
        let dir = tempfile::TempDir::new().unwrap();

        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "pwd",
                "cwd": dir.path().to_str().unwrap()
            }))
            .await
            .unwrap();

        assert!(result["success"].as_bool().unwrap());
        // The output should contain the temp directory path
        let stdout = result["stdout"].as_str().unwrap();
        assert!(stdout.contains(dir.path().file_name().unwrap().to_str().unwrap()));
    }

    #[tokio::test]
    async fn bash_timeout() {
        let tool = BashTool::with_timeouts(1, 5); // 1 second timeout
        let result = tool
            .execute(json!({
                "command": "sleep 10",
                "timeout": 1
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("timed out"));
    }

    #[tokio::test]
    async fn a_command_reaches_bash_as_it_was_written() {
        let folder = tempfile::tempdir().unwrap();
        // A resolved path, which on Windows begins in a way of its own.
        let root = folder.path().canonicalize().unwrap();
        let tool = BashTool::new().with_root(root);
        let command =
            "# \"both\" 'kinds'\nprintf '%s|' \"a  b\" 'c\\d' \"e\\\"f\" *.none > said\ncat said";
        let result = tool.execute(json!({ "command": command })).await.unwrap();

        assert_eq!(result["stdout"], "a  b|c\\d|e\"f|*.none|", "{result}");
        assert!(folder.path().join("said").is_file());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_invalid_cwd() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "echo test",
                "cwd": "/nonexistent/directory"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("does not exist"));
    }

    #[tokio::test]
    async fn bash_relative_cwd_rejected() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": "echo test",
                "cwd": "relative/path"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("absolute"));
    }

    #[tokio::test]
    async fn bash_empty_command_rejected() {
        let tool = BashTool::new();
        let result = tool
            .execute(json!({
                "command": ""
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("empty"));
    }

    #[tokio::test]
    async fn bash_dangerous_command_rejected() {
        let tool = BashTool::new();
        let result = tool.validate_args(&json!({
            "command": "rm -rf /"
        }));

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("dangerous"));
    }

    #[test]
    fn only_what_ruins_the_machine_is_refused() {
        for command in [
            "rm -rf /",
            "cd /tmp && sudo rm -r -f /",
            "rm -rf /*",
            ":(){ :|:& };:",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda bs=1M",
        ] {
            assert!(ruins_the_machine(command).is_some(), "{command}");
        }
        for command in [
            "rm -rf /tmp/build",
            "rm -rf ./target",
            "rm /",
            "grep -rn 'mkfs.' docs",
            "mkfs.ext4 disk.img",
            "dd if=/dev/zero of=/dev/null count=1",
            "dd if=/dev/zero of=disk.img count=1",
            "dd if=/dev/zero of=/dev/shm/x bs=1M count=1",
            "echo hi | dd of=/dev/stderr",
            "echo hi | dd of=/dev/tty",
            "echo hi | dd of=/dev/fd/3",
            "ls / | grep rm",
        ] {
            assert_eq!(ruins_the_machine(command), None, "{command}");
        }
    }

    #[test]
    fn bash_requires_sandbox() {
        let tool = BashTool::new();
        assert!(tool.requires_sandbox());
    }

    #[test]
    fn truncate_output_small() {
        let (output, truncated) = BashTool::truncate_output("small output");
        assert_eq!(output, "small output");
        assert!(!truncated);
    }

    #[test]
    fn truncate_output_large() {
        let large_output = "x".repeat(MAX_OUTPUT_SIZE + 1000);
        let (output, truncated) = BashTool::truncate_output(&large_output);
        assert!(output.len() <= MAX_OUTPUT_SIZE + 100); // Some overhead for truncation message
        assert!(truncated);
        assert!(output.contains("truncated"));
    }

    #[test]
    fn config_has_correct_schema() {
        let config = BashTool::config();
        assert_eq!(config.definition.name, "bash");
        assert!(config.definition.description.contains("shell command"));
        assert!(config.sandboxed); // Should require sandbox

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["command"].is_object());
        assert!(schema["properties"]["timeout"].is_object());
        assert!(schema["properties"]["cwd"].is_object());
    }

    #[test]
    fn a_refusal_beside_a_kept_out_folder_is_explained() {
        let home = tempfile::tempdir().unwrap();
        let kept = home.path().join(".config/app/sign-in");
        std::fs::create_dir_all(&kept).unwrap();
        let real = home.path().canonicalize().unwrap();

        let note = beside_a_kept_out_folder(std::slice::from_ref(&kept), home.path())
            .expect("the sign-in is below the folder");
        // Built with `join`, so the separators are the system's own.
        for above in [
            real.clone(),
            real.join(".config"),
            real.join(".config").join("app"),
        ] {
            assert!(
                note.contains(&format!("{},", above.display()))
                    || note.contains(&format!("{}.", above.display())),
                "{note}"
            );
        }
        assert!(
            !note.contains("sign-in,"),
            "the folder itself is not named: {note}"
        );

        // A session elsewhere is told nothing.
        let project = tempfile::tempdir().unwrap();
        assert_eq!(beside_a_kept_out_folder(&[kept], project.path()), None);
        assert_eq!(beside_a_kept_out_folder(&[], home.path()), None);
        assert!(was_refused("touch: cannot touch 'x': Permission denied"));
        assert!(!was_refused("no such file"));
    }
}
