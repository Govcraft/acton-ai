//! Runs the command that a person gave to check work with.
//!
//! It runs where the model's own commands run, in the same sandbox and with
//! the same folders closed, because such a command runs code that the model
//! wrote. Without one it has a process of its own where that can be, which
//! ends the command when this program is killed. Other than `bash` it may take as long as the person says, what it
//! leaves in the background ends with it, and it gives the end of what was
//! printed, where a test run says what came of it.
//!
//! It is no tool of the model's: nothing registers it.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use acton_sandbox::RunningCommand;
use futures::FutureExt as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::time::timeout;

use super::builtins::bash::bash_running;
use super::error::ToolError;
use super::sandbox::process::runner::child_guard_was_called;
use super::sandbox::process::ProcessSandboxFactory;
use super::sandbox::{HardeningMode, ProcessSandboxConfig};
use super::{ToolExecutionFuture, ToolExecutorTrait};
use crate::facade::ActonAI;

/// What the sandbox's child knows it by.
pub(crate) const CHECK: &str = "run_check";

/// The most bytes of what it printed that are kept.
const MOST_KEPT: usize = 64 * 1024;

/// How much longer the sandbox waits than the command may take.
const MARGIN: Duration = Duration::from_secs(10);

/// How long what it printed last may be on its way once it has ended.
const LAST_WORDS: Duration = Duration::from_millis(500);

/// What came of a command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Checked {
    pub(crate) end: CheckEnd,
    /// The end of what it printed, in the order in which it came.
    pub(crate) printed: String,
    /// Whether it printed more before that.
    pub(crate) is_cut: bool,
}

/// How a command ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CheckEnd {
    Exited(i32),
    /// By a signal.
    Killed,
    /// It was stopped when its time was up.
    TimeUp,
}

#[derive(Debug, Serialize, Deserialize)]
struct CheckArgs {
    command: String,
    millis: u64,
}

/// Runs `command` in `folder`, which is the only one it may write in where
/// `ai` has a sandbox, for no longer than `limit`. `worker` is as in
/// [`ends_with_the_program`].
///
/// Dropping the future stops the command and what it started. An error says
/// that it could not be run.
pub(crate) async fn run(
    ai: &ActonAI,
    worker: Option<&Path>,
    folder: &Path,
    command: &str,
    limit: Duration,
) -> Result<Checked, ToolError> {
    let args = json!(CheckArgs {
        command: command.to_string(),
        millis: u64::try_from(limit.as_millis()).unwrap_or(u64::MAX),
    });
    let ran = match process_for(ai, worker) {
        Some(mut config) => {
            config.timeout = limit.saturating_add(MARGIN);
            // That is counted for each process, and the time limit holds for
            // all of them.
            config.cpu_limit_secs = None;
            let factory = match worker {
                Some(worker) => ProcessSandboxFactory::with_exe(worker.to_path_buf(), config)?,
                None => ProcessSandboxFactory::new(config)?,
            };
            factory.run_to_the_end(folder, CHECK, args).await?
        }
        None => {
            let tool = CheckTool::new(Some(folder.to_path_buf()));
            let tool = tool.without_env(ai.withheld_env());
            tool.execute(args).await?
        }
    };
    serde_json::from_value(ran).map_err(|error| not_run(&error))
}

/// Whether a command that is running ends when this program is killed.
///
/// On Unix only another process can see to that. It is a second copy of this
/// program, when that said that it [can be one], or `worker`, which is a
/// program that can.
///
/// [can be one]: crate::tools::sandbox::process::runner::run_if_sandbox_child
pub(crate) fn ends_with_the_program(ai: &ActonAI, worker: Option<&Path>) -> bool {
    cfg!(windows) || process_for(ai, worker).is_some()
}

/// How the process is set up in which a command runs. `None` when it runs
/// from this one.
fn process_for(ai: &ActonAI, worker: Option<&Path>) -> Option<ProcessSandboxConfig> {
    if let Some(config) = ai.sandbox_config() {
        return Some(config.clone());
    }
    let there_is_one = worker.is_some() || child_guard_was_called();
    (cfg!(unix) && there_is_one).then(|| not_confined(ai.withheld_env()))
}

/// A process that is no sandbox: the command may do what it may do here.
fn not_confined(withheld: &[String]) -> ProcessSandboxConfig {
    let names = std::env::vars_os().filter_map(|(name, _)| name.into_string().ok());
    let given = names.filter(|name| !withheld.contains(name));
    ProcessSandboxConfig {
        memory_limit: None,
        cpu_limit_secs: None,
        fsize_limit: None,
        env_allowlist: given.collect(),
        hardening: HardeningMode::Off,
        ..ProcessSandboxConfig::default()
    }
}

fn not_run(error: &impl std::fmt::Display) -> ToolError {
    ToolError::execution_failed(CHECK, error.to_string())
}

/// Runs the command in this process.
#[derive(Debug, Default)]
pub(crate) struct CheckTool {
    folder: Option<PathBuf>,
    withheld_env: Vec<String>,
    in_callers_group: bool,
}

impl CheckTool {
    pub(crate) fn new(folder: Option<PathBuf>) -> Self {
        Self {
            folder,
            ..Self::default()
        }
    }

    fn without_env(mut self, names: &[String]) -> Self {
        self.withheld_env = names.to_vec();
        self
    }

    /// As [`BashTool::in_callers_group`](super::builtins::BashTool).
    pub(crate) fn in_callers_group(mut self) -> Self {
        self.in_callers_group = true;
        self
    }

    fn start(&self, command: &str) -> Result<RunningCommand, ToolError> {
        let mut bash = bash_running(command, self.folder.as_deref())?;
        bash.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for name in &self.withheld_env {
            bash.env_remove(name);
        }
        let started = match self.in_callers_group {
            true => RunningCommand::spawn_in_callers_group(&mut bash),
            false => RunningCommand::spawn(&mut bash),
        };
        started.map_err(|error| not_run(&error))
    }
}

impl ToolExecutorTrait for CheckTool {
    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let started = serde_json::from_value::<CheckArgs>(args)
            .map_err(|error| ToolError::validation_failed(CHECK, error.to_string()))
            .and_then(|args| Ok((self.start(&args.command)?, args.millis)));
        Box::pin(async move {
            let (running, millis) = started?;
            let ran = watched(running, Duration::from_millis(millis)).await;
            let ran = ran.map_err(|error| not_run(&error))?;
            Ok(json!(ran))
        })
    }
}

/// Waits for the command to end, and for no longer than `limit`.
async fn watched(mut running: RunningCommand, limit: Duration) -> io::Result<Checked> {
    let (out, err) = (running.take_stdout(), running.take_stderr());
    let mut tail = Tail::default();
    let status = {
        let mut reading = Box::pin(tail.fill(out, err).fuse());
        let ending = async {
            let mut ended = Box::pin(running.finish_and_stop());
            let status = tokio::select! {
                status = &mut ended => status,
                () = &mut reading => ended.await,
            };
            // What it left behind is stopped, and can have held these open.
            let _ = timeout(LAST_WORDS, &mut reading).await;
            status
        };
        // The time limit drops the wait, which stops the command.
        timeout(limit, ending).await
    };
    let end = match status {
        Ok(status) => status?.code().map_or(CheckEnd::Killed, CheckEnd::Exited),
        Err(_) => CheckEnd::TimeUp,
    };
    Ok(tail.says(end))
}

/// The end of what a command prints.
#[derive(Debug, Default)]
struct Tail {
    kept: Vec<u8>,
    is_cut: bool,
}

impl Tail {
    /// Takes in both until both are closed.
    async fn fill(
        &mut self,
        mut out: Option<impl AsyncRead + Unpin>,
        mut err: Option<impl AsyncRead + Unpin>,
    ) {
        let (mut of_out, mut of_err) = (vec![0; 8192], vec![0; 8192]);
        while out.is_some() || err.is_some() {
            tokio::select! {
                read = some_of(&mut out, &mut of_out), if out.is_some() => self.add(&of_out[..read]),
                read = some_of(&mut err, &mut of_err), if err.is_some() => self.add(&of_err[..read]),
            }
        }
    }

    fn add(&mut self, printed: &[u8]) {
        self.kept.extend_from_slice(printed);
        if self.kept.len() > 2 * MOST_KEPT {
            self.cut();
        }
    }

    fn cut(&mut self) {
        let over = self.kept.len().saturating_sub(MOST_KEPT);
        if over > 0 {
            self.kept.drain(..over);
            self.is_cut = true;
        }
    }

    fn says(mut self, end: CheckEnd) -> Checked {
        self.cut();
        let printed = String::from_utf8_lossy(&self.kept);
        // A line that is not whole says little.
        let whole = printed.split_once('\n').filter(|_| self.is_cut);
        let printed = whole.map_or(&*printed, |(_, whole)| whole);
        Checked {
            end,
            printed: printed.to_string(),
            is_cut: self.is_cut,
        }
    }
}

/// Reads something of `stream`, and lets go of it at its end.
async fn some_of(stream: &mut Option<impl AsyncRead + Unpin>, into: &mut [u8]) -> usize {
    let Some(open) = stream else { return 0 };
    let read = open.read(into).await.unwrap_or_default();
    if read == 0 {
        *stream = None;
    }
    read
}

// They need a shell, which Windows may not have.
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::Instant;

    async fn ran(command: &str, limit: Duration) -> Checked {
        let args = CheckArgs {
            command: command.to_string(),
            millis: u64::try_from(limit.as_millis()).expect("short"),
        };
        let ran = CheckTool::default().execute(json!(args)).await;
        serde_json::from_value(ran.expect("it ran")).expect("it is one")
    }

    #[tokio::test]
    async fn a_command_says_how_it_ended_and_what_it_printed_last() {
        let minute = Duration::from_secs(60);
        let said = ran("echo one; echo two >&2; exit 3", minute).await;
        assert_eq!(said.end, CheckEnd::Exited(3));
        assert!(said.printed.contains("one\n") && said.printed.contains("two\n"));
        assert!(!said.is_cut);

        let long = ran("seq 1 100000; echo the end", minute).await;
        assert_eq!(long.end, CheckEnd::Exited(0));
        assert!(long.is_cut && long.printed.ends_with("99999\n100000\nthe end\n"));
        assert!(long.printed.len() <= MOST_KEPT);

        assert_eq!(ran("kill -9 $$", minute).await.end, CheckEnd::Killed);
        let none = ran("there-is-no-such-command", minute).await;
        assert_eq!(none.end, CheckEnd::Exited(127));
    }

    #[tokio::test]
    async fn one_that_takes_too_long_is_stopped_and_what_it_printed_is_there() {
        let since = Instant::now();
        let slow = ran("echo test a; sleep 50", Duration::from_millis(600)).await;
        assert_eq!(slow.end, CheckEnd::TimeUp);
        assert_eq!(slow.printed, "test a\n");
        assert!(since.elapsed() < Duration::from_secs(20));
    }

    #[tokio::test]
    async fn what_it_leaves_in_the_background_ends_with_it() {
        let dir = tempfile::tempdir().expect("a folder");
        let file = dir.path().join("written");
        let command = format!(
            "while :; do echo x >> '{}'; sleep 0.05; done & echo done",
            file.display()
        );
        let since = Instant::now();
        let said = ran(&command, Duration::from_secs(60)).await;
        assert_eq!(said.end, CheckEnd::Exited(0));
        assert!(since.elapsed() < Duration::from_secs(20), "it waited");
        let written = || std::fs::metadata(&file).map_or(0, |file| file.len());
        let then = written();
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(written(), then, "it goes on");
    }
}
