//! Starts the person's command in their own shell and follows it to its end.

use std::io;
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use acton_reactive::prelude::*;
use acton_sandbox::RunningCommand;
use tokio::io::AsyncReadExt as _;
use tokio::process::{ChildStderr, ChildStdout, Command};
use tokio::sync::mpsc;

use super::{Over, Printed, WatchEnded};
use crate::types::CommandId;

/// How much is read from a command at a time.
pub(super) const CHUNK: usize = 8 * 1024;

/// How long a command that has ended may stay silent before what it left
/// unread is taken to be all of it. Something it left running in the
/// background can hold its output open for as long as that runs.
const SILENCE: Duration = Duration::from_millis(100);

/// The most read from a command after it has ended.
const REST: usize = 1024 * 1024;

/// The programs asked for paging, which wait for keys the front end keeps.
const PAGERS: [&str; 4] = ["PAGER", "GIT_PAGER", "MANPAGER", "SYSTEMD_PAGER"];

/// Where the person's command is handed to a shell that is told to set the
/// pagers first.
const COMMAND_VARIABLE: &str = "ACTON_AI_COMMAND";

/// What such a shell is asked to run: the pagers set to `cat`, then the
/// command as it was typed.
///
/// A shell's startup files run before anything it is asked to do. zsh reads
/// `~/.zshenv` for every command, and an `export PAGER=less` there undoes a
/// pager set in the environment the shell starts with. Set here, after
/// those files, it holds. The command is not written into this line, where
/// its quotes, comments and line breaks would have to be quoted again: the
/// shell reads it from [`COMMAND_VARIABLE`], takes that out of the
/// environment so that nothing the command starts is handed it, and runs
/// it whole.
const SETS_PAGERS_THEN_RUNS: &str = "export PAGER=cat GIT_PAGER=cat MANPAGER=cat \
     SYSTEMD_PAGER=cat; __acton_ai_command=$ACTON_AI_COMMAND; unset ACTON_AI_COMMAND; \
     eval \"$__acton_ai_command\"";

/// The same in fish, which sets and unsets variables in its own words.
const SETS_PAGERS_THEN_RUNS_IN_FISH: &str = "export PAGER=cat GIT_PAGER=cat MANPAGER=cat \
     SYSTEMD_PAGER=cat; set -l __acton_ai_command $ACTON_AI_COMMAND; set -e ACTON_AI_COMMAND; \
     eval $__acton_ai_command";

/// The shells that read [`SETS_PAGERS_THEN_RUNS`] as meant. Any other but
/// fish is given the command alone, with the pagers set only in what it
/// starts with.
const READS_THAT: [&str; 7] = ["sh", "bash", "zsh", "dash", "ksh", "mksh", "ash"];

/// The program that runs the person's commands.
#[derive(Debug, Clone, Default)]
pub(super) struct Interpreter {
    /// The program. When there is none, the person's own shell, and on Windows
    /// the bash that the `bash` tool uses, or `cmd` where that is missing.
    pub(super) program: Option<std::ffi::OsString>,
    /// Variables it starts with, besides this process's own.
    pub(super) vars: Vec<(String, String)>,
}

impl Interpreter {
    /// The program, for a command that runs in `dir`.
    fn program(&self, dir: Option<&Path>) -> std::ffi::OsString {
        let (named, usual) = if cfg!(unix) {
            ("SHELL", "/bin/sh")
        } else {
            ("COMSPEC", "cmd.exe")
        };
        #[cfg(windows)]
        let bash = || crate::git_bash::here(dir).map(PathBuf::into_os_string);
        #[cfg(not(windows))]
        let bash = || {
            let _ = dir;
            None
        };
        self.program
            .clone()
            .or_else(bash)
            .or_else(|| std::env::var_os(named).filter(|shell| !shell.is_empty()))
            .unwrap_or_else(|| usual.into())
    }
}

/// Follows a command to its end: sends `owner` what it prints as it prints
/// it, and returns the message that says how it ended.
///
/// After each read it waits for `may_read` before the next, so the command
/// is read no faster than `owner` asks. A command that is not read waits
/// to write, which is what slows one that prints without end.
///
/// It follows the command for `front_end` and no longer than that actor
/// runs. Dropping this, and returning from it, stops the command, because
/// the command is dropped with it.
pub(super) async fn follow(
    command: RunningCommand,
    mut output: Output,
    mut may_read: mpsc::Receiver<()>,
    owner: ActorHandle,
    front_end: ActorHandle,
    id: CommandId,
) -> WatchEnded {
    // An actor's tracker is closed once the actor runs, and is empty when
    // the actor has stopped and everything it tracked is over.
    let watching = front_end.tracker();
    let mut open = true;
    let mut asked = true;
    let status = {
        let finish = command.finish();
        tokio::pin!(finish);
        let unwatched = watching.wait();
        tokio::pin!(unwatched);
        loop {
            // None comes first: output that never stops, as from
            // something left in the background, must not hide the end.
            tokio::select! {
                chunk = output.next(), if open && asked => match chunk {
                    Some(bytes) => {
                        owner.send(Printed { id: id.clone(), bytes }).await;
                        asked = false;
                    }
                    None => open = false,
                },
                // Closed only when the shell has let the command go.
                _ = may_read.recv(), if !asked => asked = true,
                () = &mut unwatched => {
                    return WatchEnded { id, over: Over::NobodyWatches };
                }
                status = &mut finish => break status,
            }
        }
    };
    if open {
        for bytes in output.rest().await {
            owner
                .send(Printed {
                    id: id.clone(),
                    bytes,
                })
                .await;
        }
    }
    WatchEnded {
        id,
        over: match status {
            Ok(status) => Over::Exited(status.code()),
            Err(error) => Over::Lost(error.to_string()),
        },
    }
}

/// Where a command's output is read from.
pub(super) enum Output {
    /// A terminal of the command's own. The command sees a terminal, so it
    /// colours its output and writes it line by line as it would for a
    /// person, and what it sends standard output and standard error comes
    /// in the order it was written.
    #[cfg(unix)]
    Terminal {
        reading: tokio::net::unix::pipe::Receiver,
        /// The command's end of the terminal, kept open until what the
        /// command wrote has been read: some systems throw away what is
        /// unread when the last holder of that end goes.
        held: Option<std::os::fd::OwnedFd>,
    },
    /// A pipe for each of standard output and standard error.
    Pipes {
        out: Option<ChildStdout>,
        err: Option<ChildStderr>,
    },
}

impl Output {
    /// The next of what the command printed, or `None` once nothing more
    /// can come.
    async fn next(&mut self) -> Option<Vec<u8>> {
        match self {
            #[cfg(unix)]
            Self::Terminal { reading, .. } => {
                let mut chunk = vec![0; CHUNK];
                // A terminal nothing has open any more fails to read on
                // some systems and reads as ended on others.
                match reading.read(&mut chunk).await {
                    Ok(read) if read > 0 => {
                        chunk.truncate(read);
                        Some(chunk)
                    }
                    _ => None,
                }
            }
            Self::Pipes { out, err } => loop {
                let (mut printed, mut complained) = (vec![0; CHUNK], vec![0; CHUNK]);
                let (read, from_out) = match (out.as_mut(), err.as_mut()) {
                    (None, None) => return None,
                    (Some(out), None) => (out.read(&mut printed).await, true),
                    (None, Some(err)) => (err.read(&mut complained).await, false),
                    (Some(out), Some(err)) => tokio::select! {
                        read = out.read(&mut printed) => (read, true),
                        read = err.read(&mut complained) => (read, false),
                    },
                };
                let mut chunk = if from_out { printed } else { complained };
                match read {
                    Ok(read) if read > 0 => {
                        chunk.truncate(read);
                        return Some(chunk);
                    }
                    _ if from_out => *out = None,
                    _ => *err = None,
                }
            },
        }
    }

    /// What the command had printed when it ended and nobody has read yet.
    async fn rest(&mut self) -> Vec<Vec<u8>> {
        let mut rest = Vec::new();
        let mut read = 0;
        #[cfg(unix)]
        if let Self::Terminal { reading, held } = self {
            // First what is there now, while this process still holds the
            // command's end. Then that end is let go, so the output ends
            // once nothing else holds it either.
            let mut chunk = vec![0; CHUNK];
            while read < REST {
                match nix::unistd::read(&*reading, &mut chunk) {
                    Ok(taken) if taken > 0 => {
                        read += taken;
                        rest.push(chunk[..taken].to_vec());
                    }
                    _ => break,
                }
            }
            held.take();
        }
        while read < REST {
            match tokio::time::timeout(SILENCE, self.next()).await {
                Ok(Some(chunk)) => {
                    read += chunk.len();
                    rest.push(chunk);
                }
                Ok(None) | Err(_) => break,
            }
        }
        rest
    }
}

/// Starts `command` in the person's shell.
pub(super) fn launch(
    command: &str,
    interpreter: &Interpreter,
    dir: Option<&Path>,
    room: (u16, u16),
) -> io::Result<(RunningCommand, Output)> {
    let mut shell = shell_running(command, interpreter.program(dir));
    shell.envs(interpreter.vars.iter().map(|(name, value)| (name, value)));
    // Nobody can type to it: the keys are the front end's.
    shell.stdin(Stdio::null());
    if let Some(dir) = dir {
        #[cfg(windows)]
        let dir = crate::git_bash::plain(dir);
        shell.current_dir(dir);
    }
    // For what the shell's startup files run, and for a shell that is not
    // asked to set them itself.
    for pager in PAGERS {
        shell.env(pager, "cat");
    }
    #[cfg(unix)]
    {
        if let Ok((reading, held)) = terminal_for(&mut shell, room) {
            let running = RunningCommand::spawn(&mut shell)?;
            // `shell` holds the command's end of the terminal as well.
            // While anything does, the terminal's output never ends.
            drop(shell);
            let held = Some(held);
            return Ok((running, Output::Terminal { reading, held }));
        }
    }
    #[cfg(not(unix))]
    let _ = room;
    shell.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut running = RunningCommand::spawn(&mut shell)?;
    let output = Output::Pipes {
        out: running.take_stdout(),
        err: running.take_stderr(),
    };
    Ok((running, output))
}

/// `program`, a shell, asked to run `command`.
fn shell_running(command: &str, program: std::ffi::OsString) -> Command {
    let name = Path::new(&program)
        .file_name()
        .and_then(|name| name.to_str());
    #[cfg(windows)]
    let name = name.map(|name| name.to_ascii_lowercase());
    #[cfg(windows)]
    let name = name.as_deref().map(|name| name.trim_end_matches(".exe"));
    #[cfg(windows)]
    if name == Some("cmd") {
        let mut shell = Command::new(program);
        // Passed as written. The usual quoting of arguments is not the
        // interpreter's own, and would change what the person typed.
        shell.raw_arg("/D /S /C").raw_arg(format!("\"{command}\""));
        return shell;
    }
    let asked = match name {
        Some("fish") => Some(SETS_PAGERS_THEN_RUNS_IN_FISH),
        Some(name) if READS_THAT.contains(&name) => Some(SETS_PAGERS_THEN_RUNS),
        _ => None,
    };
    let mut shell = Command::new(program);
    match asked {
        Some(asked) => shell.arg("-c").arg(asked).env(COMMAND_VARIABLE, command),
        None => shell.arg("-c").arg(command),
    };
    shell
}

/// Gives the command a terminal of its own to write to, `room` in size.
/// Returns the end what it writes is read from, and the command's own end.
#[cfg(unix)]
fn terminal_for(
    shell: &mut Command,
    (columns, rows): (u16, u16),
) -> io::Result<(tokio::net::unix::pipe::Receiver, std::os::fd::OwnedFd)> {
    use nix::fcntl::{fcntl, FcntlArg, FdFlag, OFlag};

    let size = nix::pty::Winsize {
        ws_row: rows.max(1),
        ws_col: columns.max(1),
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    let pair = nix::pty::openpty(Some(&size), None)?;
    // Neither end is for anything else this process starts, such as a
    // command of the model's: one that held the command's end open would
    // keep the output from ending. The command gets its end as its output.
    for end in [&pair.master, &pair.slave] {
        fcntl(end, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))?;
    }
    fcntl(&pair.master, FcntlArg::F_SETFL(OFlag::O_NONBLOCK))?;
    let reading = tokio::net::unix::pipe::Receiver::from_owned_fd_unchecked(pair.master)?;
    let held = pair.slave.try_clone()?;
    shell
        .stdout(Stdio::from(pair.slave.try_clone()?))
        .stderr(Stdio::from(pair.slave));
    Ok((reading, held))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On Windows this needs Git for Windows, as the `bash` tool does.
    #[tokio::test]
    async fn a_command_of_several_lines_runs_whole_and_in_its_folder() {
        let folder = tempfile::tempdir().expect("a folder");
        let dir = folder.path().canonicalize().expect("it is there");
        let command = "echo \"one  1\" > said\necho 'two'; echo $PAGER >> said";
        // On Unix this would be the shell of whoever runs the tests.
        let interpreter = Interpreter {
            program: cfg!(unix).then(|| "/bin/sh".into()),
            vars: Vec::new(),
        };

        let (running, _output) =
            launch(command, &interpreter, Some(&dir), (80, 24)).expect("it starts");
        let status = running.finish().await.expect("it ends");

        assert!(status.success(), "{status}");
        let said = std::fs::read_to_string(dir.join("said")).expect("it wrote there");
        assert_eq!(said, "one  1\ncat\n");
    }
}
