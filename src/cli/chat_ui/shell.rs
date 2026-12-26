//! Commands the person runs themselves: `!` and a command in the input box.
//!
//! One actor, the shell, owns the command that is running. Asking it to run
//! one, what the command prints, the command's end and a request to stop it
//! are all messages, so the shell decides each of them with the whole of the
//! command's state in hand. The command is followed by a task of the
//! shell's that it can let go of, which stops the command and everything it
//! started. What was printed goes on to the screen as lines, already read
//! for the colours the command asked for and nothing else it sent a
//! terminal.
//!
//! Output is paced by the screen. The shell sends the screen one batch of
//! lines and holds the next until the screen says the first is shown, and
//! the command is read no further while many lines wait. A command that
//! prints without end is then slowed to what the terminal shows, a key
//! such as Esc is never far behind in the screen's mailbox, and what waits
//! in memory stays small.
//!
//! The command is the person's own. It runs as them in the chat's working
//! directory, outside the sandbox and without the approvals a call from the
//! model goes through. Nothing but what the person entered in the input box
//! reaches this actor as a command: see the loop in [`live`](super::live).

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use acton_reactive::prelude::*;
use acton_sandbox::RunningCommand;
use futures::future::BoxFuture;
use mti::prelude::*;
use tokio::io::AsyncReadExt as _;
use tokio::process::{ChildStderr, ChildStdout, Command};
use tokio::sync::mpsc;

use crate::prompt::BackgroundTurn;

use super::ansi::Shown;
use super::text::{Line, Tone};

/// What a line in the input box starts with to be a command.
pub(crate) const MARK: char = '!';

/// How a note about a command opens in the conversation, inside the lines
/// [`Conversation::note`](crate::conversation::Conversation::note) puts
/// around every note. The model reads the note as part of the user's next
/// message; a reader of a stored session can tell by this line that the
/// note is a command's record.
pub(crate) const NOTE_OPENING: &str = "I ran this command in my terminal myself.";

/// The most the model is given of a command's output, in bytes of whole
/// lines, however large its window is.
const NOTE_MOST: usize = 10_000;

/// The least the model is given of it, however small its window is: enough
/// for the lines that say how a build or a test run went.
const NOTE_LEAST: usize = 1_000;

/// The part of the model's window one command's output may take: one in
/// this many. A note stays in the conversation, so what it takes it takes
/// from every later turn.
const NOTE_SHARE: usize = 16;

/// Bytes of a command's output counted to one token. Paths, numbers and
/// symbols come to more tokens than prose of the same length does.
const NOTE_BYTES_A_TOKEN: usize = 3;

/// The part of the note given to the start of the output, where a command
/// says what it is doing: one in this many. The rest goes to the end,
/// where it says how it went.
const NOTE_HEAD_PART: usize = 5;

/// The most of one line the model is given.
const NOTE_LINE: usize = 1_000;

/// How many lines may wait for the screen before the command is read no
/// further.
const WAITING_MOST: usize = 1_000;

/// How much is read from a command at a time.
const CHUNK: usize = 8 * 1024;

/// How long a line may grow before the part of it a carriage return has
/// written over is let go, as a progress bar's is.
const FOLD_AT: usize = 4 * 1024;

/// How long a line may be before it is shown as it stands.
const LINE_MAX: usize = 16 * 1024;

/// How long a command that has ended may stay silent before what it left
/// unread is taken to be all of it. Something it left running in the
/// background can hold its output open for as long as that runs.
const SILENCE: Duration = Duration::from_millis(100);

/// The most read from a command after it has ended.
const REST: usize = 1024 * 1024;

/// What a program writes to take the whole screen for itself, as an editor
/// or a pager does: the requests for the terminal's other screen.
const TAKEOVERS: [&[u8]; 3] = [b"\x1b[?1049h", b"\x1b[?1047h", b"\x1b[?47h"];

/// The programs asked for paging, which wait for keys the chat keeps.
#[cfg(unix)]
const PAGERS: [&str; 4] = ["PAGER", "GIT_PAGER", "MANPAGER", "SYSTEMD_PAGER"];

/// Where the person's command is handed to a shell that is told to set the
/// pagers first.
#[cfg(unix)]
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
#[cfg(unix)]
const SETS_PAGERS_THEN_RUNS: &str = "export PAGER=cat GIT_PAGER=cat MANPAGER=cat \
     SYSTEMD_PAGER=cat; __acton_ai_command=$ACTON_AI_COMMAND; unset ACTON_AI_COMMAND; \
     eval \"$__acton_ai_command\"";

/// The same in fish, which sets and unsets variables in its own words.
#[cfg(unix)]
const SETS_PAGERS_THEN_RUNS_IN_FISH: &str = "export PAGER=cat GIT_PAGER=cat MANPAGER=cat \
     SYSTEMD_PAGER=cat; set -l __acton_ai_command $ACTON_AI_COMMAND; set -e ACTON_AI_COMMAND; \
     eval $__acton_ai_command";

/// The shells that read [`SETS_PAGERS_THEN_RUNS`] as meant. Any other but
/// fish is given the command alone, with the pagers set only in what it
/// starts with.
#[cfg(unix)]
const READS_THAT: [&str; 7] = ["sh", "bash", "zsh", "dash", "ksh", "mksh", "ash"];

/// The program that runs the person's commands.
#[derive(Debug, Clone, Default)]
pub(crate) struct Interpreter {
    /// The program. The person's own shell when there is none.
    program: Option<std::ffi::OsString>,
    /// Variables it starts with, besides this process's own.
    vars: Vec<(String, String)>,
}

impl Interpreter {
    fn program(&self) -> std::ffi::OsString {
        let (named, usual) = if cfg!(unix) {
            ("SHELL", "/bin/sh")
        } else {
            ("COMSPEC", "cmd.exe")
        };
        self.program
            .clone()
            .or_else(|| std::env::var_os(named).filter(|shell| !shell.is_empty()))
            .unwrap_or_else(|| usual.into())
    }
}

/// How many bytes of one command's output the model is given, when the
/// messages of a request may hold `window` tokens. A model whose window is
/// not known is given the most.
pub(crate) fn note_room(window: Option<usize>) -> usize {
    window.map_or(NOTE_MOST, |tokens| {
        (tokens / NOTE_SHARE)
            .saturating_mul(NOTE_BYTES_A_TOKEN)
            .clamp(NOTE_LEAST, NOTE_MOST)
    })
}

/// The command in what was entered, when it is one.
pub(crate) fn command_in(entered: &str) -> Option<&str> {
    entered.strip_prefix(MARK).map(str::trim)
}

/// Whether `command` only changes the shell it runs in, which ends with it:
/// a `cd`, or a variable set for what follows.
pub(crate) fn changes_only_its_own_shell(command: &str) -> bool {
    let alone = !command.contains(['&', ';', '|', '\n']);
    let first = command.split_whitespace().next().unwrap_or_default();
    alone && matches!(first, "cd" | "pushd" | "popd" | "export" | "unset")
}

/// Names one command the person ran: `cmd_01h455vb4pex5vsknk084sn02q`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CommandId(MagicTypeId);

impl CommandId {
    /// The TypeID prefix of a command's identifier.
    pub(crate) const PREFIX: &'static str = "cmd";

    /// A new identifier, sortable by when it was made.
    pub(crate) fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }
}

impl fmt::Display for CommandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// How a command came to its end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Ending {
    /// It ran to its end, with this exit code. `None` when a signal ended
    /// it.
    Exited(Option<i32>),
    /// The person stopped it.
    Stopped,
    /// It asked for the whole screen, which the chat keeps, and was
    /// stopped.
    NeedsTerminal,
    /// It did not start, or was lost.
    Failed(String),
}

/// How much of a command's output the model is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Shared {
    /// The lines the command printed.
    pub lines: usize,
    /// How many of them the model is not given.
    pub left_out: usize,
}

/// A command and its end, for whoever asked for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Finished {
    pub command: String,
    pub ending: Ending,
    /// What the conversation keeps of it: the command, what it printed and
    /// how it ended.
    pub note: String,
}

/// Run a command the person entered.
#[acton_message]
pub(crate) struct RunCommand {
    pub id: CommandId,
    pub command: String,
    /// The room its output has on the screen, in columns and rows.
    pub room: (u16, u16),
    /// How many bytes of its output the model is given: see [`note_room`].
    pub note_room: usize,
    /// Where its end is reported.
    pub caller: mpsc::Sender<Finished>,
}

/// Stop the command, and everything it started.
#[acton_message]
pub(crate) struct StopCommand {
    pub id: CommandId,
}

/// To the screen: a command has started.
#[acton_message]
pub(crate) struct CommandBegan {
    pub command: String,
}

/// To the screen: the command printed something. The screen answers with
/// [`OutputShown`] once it has shown it.
#[acton_message]
pub(crate) struct CommandPrinted {
    pub id: CommandId,
    /// The lines that ended, in order.
    pub lines: Vec<Line>,
    /// The line it is still writing, as it stands.
    pub partial: Option<Line>,
}

/// To the screen: the command is over.
#[acton_message]
pub(crate) struct CommandEnded {
    pub ending: Ending,
    pub shared: Shared,
}

/// From the screen: what it was last sent of this command's output is on
/// the terminal.
#[acton_message]
pub(crate) struct OutputShown {
    pub id: CommandId,
}

/// From the task that follows the command: bytes it printed.
#[acton_message]
struct Printed {
    id: CommandId,
    bytes: Vec<u8>,
}

/// From the task that follows the command: it has ended.
#[acton_message]
struct Exited {
    id: CommandId,
    /// Its exit code, or why it could not be waited for.
    code: Result<Option<i32>, String>,
}

/// The shell: the one owner of the person's running command.
#[acton_actor]
struct Shell {
    /// Where what the command prints is shown. What the screen answers
    /// comes back to the shell.
    screen: Option<OutboundEnvelope>,
    /// Where commands start: the chat's working directory.
    dir: Option<PathBuf>,
    /// What runs them.
    interpreter: Interpreter,
    running: Option<Running>,
}

/// The command that is running.
#[derive(Debug)]
struct Running {
    id: CommandId,
    command: String,
    caller: mpsc::Sender<Finished>,
    reader: Reader,
    transcript: Transcript,
    takeover: Takeover,
    pace: Pace,
    /// Tells the task that follows the command to read on.
    read_on: mpsc::Sender<()>,
    /// The task that follows the command. Letting go of it stops the
    /// command and everything it started.
    _following: BackgroundTurn,
}

impl Running {
    /// Carries out what [`Pace`] decided: lets the command be read on, and
    /// returns what the screen is sent now.
    fn carry_out(&self, step: Step) -> Option<CommandPrinted> {
        if step.read_on {
            // One read is asked for at a time, so there is room. When the
            // task has gone there is nothing left to read.
            let _ = self.read_on.try_send(());
        }
        step.send.map(|(lines, partial)| CommandPrinted {
            id: self.id.clone(),
            lines,
            partial,
        })
    }
}

/// What the screen is sent of a command's output, and when.
///
/// The screen is sent one batch at a time and says when it has shown it.
/// Lines that end meanwhile wait here, and while [`WAITING_MOST`] of them
/// do the command is not read.
#[derive(Debug, Default)]
struct Pace {
    /// Lines that ended and the screen has not been sent.
    waiting: Vec<Line>,
    /// The line the command is still writing, as it stands.
    partial: Option<Line>,
    /// Whether the screen has yet to be sent what is held here.
    unsent: bool,
    /// Whether the screen has yet to say it showed what it was last sent.
    showing: bool,
    /// Whether the task that follows the command waits to read on.
    held: bool,
}

/// What to do after output arrived or the screen showed some.
#[derive(Debug, Default, PartialEq)]
struct Step {
    /// What the screen is sent now.
    send: Option<(Vec<Line>, Option<Line>)>,
    /// Whether the command may be read on.
    read_on: bool,
}

impl Pace {
    /// The command printed `lines` and is writing `partial`.
    fn printed(&mut self, lines: Vec<Line>, partial: Option<Line>) -> Step {
        self.waiting.extend(lines);
        self.partial = partial;
        self.unsent = true;
        self.held = true;
        self.step()
    }

    /// The screen has shown what it was last sent.
    fn shown(&mut self) -> Step {
        self.showing = false;
        self.step()
    }

    fn step(&mut self) -> Step {
        let send = (self.unsent && !self.showing).then(|| {
            self.unsent = false;
            self.showing = true;
            (std::mem::take(&mut self.waiting), self.partial.clone())
        });
        let read_on = self.held && self.waiting.len() < WAITING_MOST;
        if read_on {
            self.held = false;
        }
        Step { send, read_on }
    }

    /// The lines the screen has not been sent, now that the command is
    /// over.
    fn rest(&mut self) -> Vec<Line> {
        std::mem::take(&mut self.waiting)
    }
}

impl Shell {
    /// Ends the running command as `ending`. What it had printed goes to
    /// the screen, then its end, then the outcome to whoever asked for it,
    /// in that order. A command that is still running is stopped by this.
    fn end(&mut self, ending: Ending) -> BoxFuture<'static, ()> {
        let Some(mut running) = self.running.take() else {
            return Reply::ready();
        };
        // What a program wrote on its way to taking the screen over is
        // addressed to a terminal and reads as nothing.
        let unended = if ending == Ending::NeedsTerminal {
            None
        } else {
            running.reader.finish()
        };
        if let Some(line) = &unended {
            running.transcript.push(&line.text());
        }
        let mut last = running.pace.rest();
        last.extend(unended);
        let finished = Finished {
            note: note(&running.command, &running.transcript, &ending),
            command: running.command.clone(),
            ending: ending.clone(),
        };
        let shared = running.transcript.shared();
        let caller = running.caller.clone();
        let screen = self.screen.clone();
        let id = running.id.clone();
        // Here the command stops, if it has not ended by itself.
        drop(running);
        Reply::pending(async move {
            if let Some(screen) = screen {
                if !last.is_empty() {
                    let printed = CommandPrinted {
                        id,
                        lines: last,
                        partial: None,
                    };
                    screen.send(printed).await;
                }
                screen.send(CommandEnded { ending, shared }).await;
            }
            // Fails only when the caller has left.
            let _ = caller.send(finished).await;
        })
    }
}

/// Reports a command that never ran.
fn refused(
    screen: Option<OutboundEnvelope>,
    run: RunCommand,
    reason: String,
) -> BoxFuture<'static, ()> {
    let ending = Ending::Failed(reason);
    let finished = Finished {
        note: note(&run.command, &Transcript::default(), &ending),
        command: run.command,
        ending: ending.clone(),
    };
    Reply::pending(async move {
        if let Some(screen) = screen {
            let shared = Shared::default();
            screen.send(CommandEnded { ending, shared }).await;
        }
        let _ = run.caller.send(finished).await;
    })
}

/// Starts the shell. What its commands print is shown by `screen`, and they
/// start in `dir`, or where this process is when there is none.
pub(crate) async fn start(
    runtime: &mut ActorRuntime,
    screen: &ActorHandle,
    dir: Option<PathBuf>,
) -> ActorHandle {
    start_with(runtime, screen, dir, Interpreter::default()).await
}

/// Starts the shell like [`start`], with `interpreter` running its
/// commands.
async fn start_with(
    runtime: &mut ActorRuntime,
    screen: &ActorHandle,
    dir: Option<PathBuf>,
    interpreter: Interpreter,
) -> ActorHandle {
    let mut shell = runtime.new_actor::<Shell>();
    shell.model.interpreter = interpreter;
    shell.model.screen = Some(shell.handle().create_envelope(Some(screen.reply_address())));
    shell.model.dir = dir;

    shell.mutate_on::<RunCommand>(|actor, ctx| {
        let run = ctx.message().clone();
        let screen = actor.model.screen.clone();
        // One at a time. The loop asks for the next once this one is over.
        if actor.model.running.is_some() {
            return refused(screen, run, "another command is still running".to_string());
        }
        let launched = launch(
            &run.command,
            &actor.model.interpreter,
            actor.model.dir.as_deref(),
            run.room,
        );
        let (command, output) = match launched {
            Ok(started) => started,
            Err(error) => return refused(screen, run, error.to_string()),
        };
        let (read_on, may_read) = mpsc::channel(1);
        let following = BackgroundTurn::start(
            actor.handle(),
            follow(
                command,
                output,
                may_read,
                actor.handle().clone(),
                run.id.clone(),
            ),
        );
        let began = CommandBegan {
            command: run.command.clone(),
        };
        actor.model.running = Some(Running {
            id: run.id,
            command: run.command,
            caller: run.caller,
            reader: Reader::default(),
            transcript: Transcript::sized(run.note_room),
            takeover: Takeover::default(),
            pace: Pace::default(),
            read_on,
            _following: following,
        });
        Reply::pending(async move {
            if let Some(screen) = screen {
                screen.send(began).await;
            }
        })
    });

    shell.mutate_on::<Printed>(|actor, ctx| {
        let printed = ctx.message();
        let screen = actor.model.screen.clone();
        // What a command that was stopped had still sent is not shown.
        let Some(running) = actor
            .model
            .running
            .as_mut()
            .filter(|running| running.id == printed.id)
        else {
            return Reply::ready();
        };
        if running.takeover.seen_in(&printed.bytes) {
            return actor.model.end(Ending::NeedsTerminal);
        }
        let (lines, partial) = running.reader.read(&printed.bytes);
        for line in &lines {
            running.transcript.push(&line.text());
        }
        let step = running.pace.printed(lines, partial);
        let send = running.carry_out(step);
        Reply::pending(async move {
            if let (Some(screen), Some(printed)) = (screen, send) {
                screen.send(printed).await;
            }
        })
    });

    shell.mutate_on::<OutputShown>(|actor, ctx| {
        let shown = ctx.message();
        let screen = actor.model.screen.clone();
        // The last of a command that is over needs nothing after it.
        let Some(running) = actor
            .model
            .running
            .as_mut()
            .filter(|running| running.id == shown.id)
        else {
            return Reply::ready();
        };
        let step = running.pace.shown();
        let send = running.carry_out(step);
        Reply::pending(async move {
            if let (Some(screen), Some(printed)) = (screen, send) {
                screen.send(printed).await;
            }
        })
    });

    shell.mutate_on::<Exited>(|actor, ctx| {
        let exited = ctx.message();
        if !is_running(&actor.model, &exited.id) {
            return Reply::ready();
        }
        let ending = match &exited.code {
            Ok(code) => Ending::Exited(*code),
            Err(lost) => Ending::Failed(lost.clone()),
        };
        actor.model.end(ending)
    });

    shell.mutate_on::<StopCommand>(|actor, ctx| {
        if !is_running(&actor.model, &ctx.message().id) {
            return Reply::ready();
        }
        actor.model.end(Ending::Stopped)
    });

    shell.start().await
}

fn is_running(shell: &Shell, id: &CommandId) -> bool {
    shell
        .running
        .as_ref()
        .is_some_and(|running| running.id == *id)
}

/// Follows a command to its end: sends `owner` what it prints as it prints
/// it, and returns the message that says how it ended.
///
/// After each read it waits for `may_read` before the next, so the command
/// is read no faster than `owner` asks. A command that is not read waits
/// to write, which is what slows one that prints without end.
///
/// Dropping this stops the command, because the command is dropped with it.
async fn follow(
    command: RunningCommand,
    mut output: Output,
    mut may_read: mpsc::Receiver<()>,
    owner: ActorHandle,
    id: CommandId,
) -> Exited {
    let mut open = true;
    let mut asked = true;
    let status = {
        let finish = command.finish();
        tokio::pin!(finish);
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
    Exited {
        id,
        code: status
            .map(|status| status.code())
            .map_err(|error| error.to_string()),
    }
}

/// Where a command's output is read from.
enum Output {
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
fn launch(
    command: &str,
    interpreter: &Interpreter,
    dir: Option<&Path>,
    room: (u16, u16),
) -> io::Result<(RunningCommand, Output)> {
    let mut shell = shell_running(command, interpreter);
    shell.envs(interpreter.vars.iter().map(|(name, value)| (name, value)));
    // Nobody can type to it: the keys are the chat's.
    shell.stdin(Stdio::null());
    if let Some(dir) = dir {
        shell.current_dir(dir);
    }
    #[cfg(unix)]
    {
        // For what the shell's startup files run, and for a shell that is
        // not asked to set them itself.
        for pager in PAGERS {
            shell.env(pager, "cat");
        }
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

/// The person's own shell, asked to run `command`.
#[cfg(unix)]
fn shell_running(command: &str, interpreter: &Interpreter) -> Command {
    let program = interpreter.program();
    let asked = match Path::new(&program)
        .file_name()
        .and_then(|name| name.to_str())
    {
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

/// The command interpreter, asked to run `command` as it was typed.
#[cfg(windows)]
fn shell_running(command: &str, interpreter: &Interpreter) -> Command {
    let mut shell = Command::new(interpreter.program());
    // Passed as written. The usual quoting of arguments is not the
    // interpreter's own, and would change what the person typed.
    shell.raw_arg("/D /S /C").raw_arg(format!("\"{command}\""));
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

/// Notices a program asking for the whole screen, wherever in what it
/// writes the request falls.
#[derive(Debug, Default)]
struct Takeover {
    /// The end of what was seen last, which may be the start of a request.
    carried: Vec<u8>,
}

impl Takeover {
    fn seen_in(&mut self, bytes: &[u8]) -> bool {
        let mut window = std::mem::take(&mut self.carried);
        window.extend_from_slice(bytes);
        let seen = TAKEOVERS
            .iter()
            .any(|request| window.windows(request.len()).any(|part| part == *request));
        let longest = TAKEOVERS.iter().map(|request| request.len()).max();
        let keep = window
            .len()
            .saturating_sub(longest.unwrap_or(1).saturating_sub(1));
        self.carried = window.split_off(keep);
        seen
    }
}

/// A line with what it struck over itself turned into the looks that
/// stands for.
///
/// `man` and its kin write for a printer: a letter, a backspace and the
/// same letter again is bold, and an underscore, a backspace and a letter
/// is underlined. Read without the backspaces those come out as doubled
/// letters. Here each pair becomes one letter in bold or underlined, which
/// the model is given as the plain letter. Any other letter written over
/// another takes its place.
fn overstruck(line: &str) -> std::borrow::Cow<'_, str> {
    const BACK: char = '\u{8}';
    if !line.contains(BACK) {
        return std::borrow::Cow::Borrowed(line);
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Look {
        Plain,
        Bold,
        Under,
    }
    let mut cells: Vec<(char, Look)> = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != BACK {
            cells.push((c, Look::Plain));
            continue;
        }
        // A backspace with nothing before or after it moves nothing.
        if cells.is_empty() {
            continue;
        }
        let Some(over) = chars.next_if(|&next| next != BACK) else {
            continue;
        };
        let Some(under) = cells.pop() else { continue };
        cells.push(match (under.0, over) {
            (was, now) if was == now => (now, Look::Bold),
            ('_', now) => (now, Look::Under),
            (was, '_') => (was, Look::Under),
            (_, now) => (now, under.1),
        });
    }
    let mut out = String::with_capacity(line.len());
    let mut look = Look::Plain;
    for (c, wanted) in cells {
        if wanted != look {
            out.push_str(match look {
                Look::Bold => "\u{1b}[22m",
                Look::Under => "\u{1b}[24m",
                Look::Plain => "",
            });
            out.push_str(match wanted {
                Look::Bold => "\u{1b}[1m",
                Look::Under => "\u{1b}[4m",
                Look::Plain => "",
            });
            look = wanted;
        }
        out.push(c);
    }
    out.push_str(match look {
        Look::Bold => "\u{1b}[22m",
        Look::Under => "\u{1b}[24m",
        Look::Plain => "",
    });
    std::borrow::Cow::Owned(out)
}

/// Turns what a command writes into lines, as the bytes arrive.
#[derive(Debug, Default)]
struct Reader {
    /// The start of a character whose other bytes have not arrived.
    undecoded: Vec<u8>,
    /// The line being written, as the command wrote it.
    partial: String,
    /// The look the command had turned on when that line began.
    shown: Shown,
}

impl Reader {
    /// Takes in more of the output. Returns the lines that ended, and the
    /// line still being written as it stands.
    fn read(&mut self, bytes: &[u8]) -> (Vec<Line>, Option<Line>) {
        self.undecoded.extend_from_slice(bytes);
        self.decode();
        let mut lines = Vec::new();
        while let Some(end) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=end).collect();
            lines.push(
                self.shown
                    .line(&overstruck(line.trim_end_matches('\n')), Tone::Plain),
            );
        }
        // A progress bar rewrites one line for as long as it runs. What a
        // carriage return has written over can go, once the look it left
        // on is taken note of.
        if self.partial.len() > FOLD_AT {
            if let Some(at) = self.partial.rfind('\r') {
                let over: String = self.partial.drain(..=at).collect();
                self.shown.line(&over, Tone::Plain);
            }
        }
        if self.partial.len() > LINE_MAX {
            let line = std::mem::take(&mut self.partial);
            lines.push(self.shown.line(&overstruck(&line), Tone::Plain));
        }
        (lines, self.preview())
    }

    /// The line that never ended, now that the command has.
    fn finish(&mut self) -> Option<Line> {
        if !self.undecoded.is_empty() {
            self.partial
                .push_str(&String::from_utf8_lossy(&self.undecoded));
            self.undecoded.clear();
        }
        let partial = std::mem::take(&mut self.partial);
        let line = self.shown.line(&overstruck(&partial), Tone::Plain);
        (!line.text().is_empty()).then_some(line)
    }

    fn preview(&self) -> Option<Line> {
        let line = self
            .shown
            .clone()
            .line(&overstruck(&self.partial), Tone::Plain);
        (!line.text().trim().is_empty()).then_some(line)
    }

    /// Moves what is text from `undecoded` to `partial`. Bytes that are not
    /// text are shown as such; the start of a character stays until the
    /// rest of it arrives.
    fn decode(&mut self) {
        let mut bytes = std::mem::take(&mut self.undecoded);
        let mut from = 0;
        while from < bytes.len() {
            match std::str::from_utf8(&bytes[from..]) {
                Ok(text) => {
                    self.partial.push_str(text);
                    from = bytes.len();
                }
                Err(error) => {
                    let valid = from + error.valid_up_to();
                    self.partial
                        .push_str(&String::from_utf8_lossy(&bytes[from..valid]));
                    match error.error_len() {
                        Some(bad) => {
                            self.partial.push(char::REPLACEMENT_CHARACTER);
                            from = valid + bad;
                        }
                        None => {
                            self.undecoded = bytes.split_off(valid);
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// What the model is given of a command's output: its start and its end,
/// each within a size, and a count of what is left out between them.
#[derive(Debug)]
struct Transcript {
    /// The most the start may hold, in bytes.
    head_most: usize,
    /// The most the end may hold.
    tail_most: usize,
    /// The most of one line that is kept.
    line_most: usize,
    head: Vec<String>,
    head_bytes: usize,
    head_full: bool,
    tail: VecDeque<String>,
    tail_bytes: usize,
    lines: usize,
    left_out: usize,
}

impl Default for Transcript {
    fn default() -> Self {
        Self::sized(NOTE_MOST)
    }
}

impl Transcript {
    /// A record that gives the model `room` bytes of the output: see
    /// [`note_room`].
    fn sized(room: usize) -> Self {
        let room = room.clamp(NOTE_LEAST, NOTE_MOST);
        let head_most = room / NOTE_HEAD_PART;
        Self {
            head_most,
            tail_most: room - head_most,
            line_most: NOTE_LINE.min(room / 4),
            head: Vec::new(),
            head_bytes: 0,
            head_full: false,
            tail: VecDeque::new(),
            tail_bytes: 0,
            lines: 0,
            left_out: 0,
        }
    }

    fn push(&mut self, line: &str) {
        self.lines += 1;
        let line = clipped(line.trim_end(), self.line_most);
        if !self.head_full && self.head_bytes + line.len() <= self.head_most {
            self.head_bytes += line.len() + 1;
            self.head.push(line);
            return;
        }
        self.head_full = true;
        self.tail_bytes += line.len() + 1;
        self.tail.push_back(line);
        while self.tail_bytes > self.tail_most && self.tail.len() > 1 {
            if let Some(dropped) = self.tail.pop_front() {
                self.tail_bytes -= dropped.len() + 1;
                self.left_out += 1;
            }
        }
    }

    fn shared(&self) -> Shared {
        Shared {
            lines: self.lines,
            left_out: self.left_out,
        }
    }

    fn text(&self) -> String {
        let mut rows: Vec<String> = self.head.clone();
        if self.left_out > 0 {
            rows.push(format!(
                "[... {} {} left out ...]",
                self.left_out,
                if self.left_out == 1 { "line" } else { "lines" }
            ));
        }
        rows.extend(self.tail.iter().cloned());
        // Blank lines at the end say nothing.
        while rows.last().is_some_and(|row| row.is_empty()) {
            rows.pop();
        }
        rows.join("\n")
    }
}

/// A line cut to `most` bytes, which is what the model is given of one.
fn clipped(line: &str, most: usize) -> String {
    if line.len() <= most {
        return line.to_string();
    }
    let mut end = most;
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} [... line cut ...]", &line[..end])
}

/// What the conversation keeps of a command.
fn note(command: &str, transcript: &Transcript, ending: &Ending) -> String {
    let printed = transcript.text();
    let printed = if printed.is_empty() {
        "(no output)"
    } else {
        printed.as_str()
    };
    let ended = match ending {
        Ending::Exited(Some(code)) => format!("[exit code {code}]"),
        Ending::Exited(None) => "[ended by a signal]".to_string(),
        Ending::Stopped => "[I stopped it before it finished]".to_string(),
        Ending::NeedsTerminal => {
            "[stopped: it needs a whole terminal, which it does not have here]".to_string()
        }
        Ending::Failed(reason) => format!("[it did not run: {reason}]"),
    };
    format!("{NOTE_OPENING}\n$ {command}\n{printed}\n{ended}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn only_a_line_that_starts_with_the_mark_is_a_command() {
        assert_eq!(command_in("!ls -la"), Some("ls -la"));
        assert_eq!(command_in("! git status "), Some("git status"));
        assert_eq!(command_in("!"), Some(""));
        assert_eq!(command_in("run !ls"), None);
        assert_eq!(command_in(" !ls"), None);
        assert_eq!(command_in("/help"), None);
    }

    #[test]
    fn a_command_that_only_changes_its_own_shell_is_told_apart() {
        assert!(changes_only_its_own_shell("cd docs"));
        assert!(changes_only_its_own_shell("export RUST_LOG=debug"));
        assert!(!changes_only_its_own_shell("cd docs && ls"));
        assert!(!changes_only_its_own_shell("cdk deploy"));
        assert!(!changes_only_its_own_shell("ls"));
    }

    #[test]
    fn a_command_id_is_a_type_id_with_its_own_prefix() {
        let (first, second) = (CommandId::new(), CommandId::new());
        assert!(first.to_string().starts_with("cmd_"), "{first}");
        assert_ne!(first, second);
    }

    #[test]
    fn lines_end_where_the_command_ended_them_however_the_bytes_arrive() {
        let mut reader = Reader::default();
        let (lines, partial) = reader.read(b"one\ntw");
        assert_eq!(texts(&lines), ["one"]);
        assert_eq!(partial.map(|line| line.text()).as_deref(), Some("tw"));

        let (lines, partial) = reader.read(b"o\r\nthree");
        assert_eq!(texts(&lines), ["two"]);
        assert_eq!(partial.map(|line| line.text()).as_deref(), Some("three"));
        assert_eq!(
            reader.finish().map(|line| line.text()).as_deref(),
            Some("three")
        );
        assert_eq!(reader.finish(), None);
    }

    #[test]
    fn a_character_cut_in_two_by_a_read_is_one_character() {
        let mut reader = Reader::default();
        let bytes = "naïve ✓\n".as_bytes();
        let (first, _) = reader.read(&bytes[..3]);
        assert!(first.is_empty());
        let (rest, _) = reader.read(&bytes[3..]);
        assert_eq!(texts(&rest), ["naïve ✓"]);
        // Bytes that are no text at all are shown as such, not kept back.
        let (lines, _) = reader.read(b"a\xffb\n");
        assert_eq!(texts(&lines), ["a\u{fffd}b"]);
    }

    #[test]
    fn a_colour_turned_on_in_one_read_holds_in_the_next() {
        let mut reader = Reader::default();
        let (lines, _) = reader.read(b"\x1b[31mred\nstill red\n\x1b[0mplain\n");
        assert_eq!(texts(&lines), ["red", "still red", "plain"]);
        assert!(matches!(lines[0].0[0].tone, Tone::Shown(_)));
        assert!(matches!(lines[1].0[0].tone, Tone::Shown(_)));
        assert_eq!(lines[2].0[0].tone, Tone::Plain);
    }

    #[test]
    fn a_progress_bar_shows_as_its_latest_state_and_does_not_grow() {
        let mut reader = Reader::default();
        let mut partial = None;
        for percent in 0..2_000 {
            (_, partial) = reader.read(format!("\rworking {percent}").as_bytes());
        }
        assert_eq!(
            partial.map(|line| line.text()).as_deref(),
            Some("working 1999")
        );
        assert!(
            reader.partial.len() <= FOLD_AT + 32,
            "{}",
            reader.partial.len()
        );
        let (lines, _) = reader.read(b"\rdone\n");
        assert_eq!(texts(&lines), ["done"]);
    }

    #[test]
    fn a_line_that_never_ends_is_shown_in_parts() {
        let mut reader = Reader::default();
        let (lines, _) = reader.read(&vec![b'x'; LINE_MAX + 1]);
        assert_eq!(lines.len(), 1);
        assert!(reader.partial.is_empty());
    }

    #[test]
    fn a_request_for_the_whole_screen_is_seen_across_two_reads() {
        let mut takeover = Takeover::default();
        assert!(!takeover.seen_in(b"plain \x1b[31mred\x1b[0m"));
        assert!(!takeover.seen_in(b"text \x1b[?10"));
        assert!(takeover.seen_in(b"49h\x1b[H"));
        assert!(Takeover::default().seen_in(b"\x1b[?47h"));
        // Hiding the cursor is not taking the screen.
        assert!(!Takeover::default().seen_in(b"\x1b[?25l"));
    }

    #[test]
    fn the_model_is_given_the_start_and_the_end_of_a_long_output() {
        let mut transcript = Transcript::default();
        for n in 0..5_000 {
            transcript.push(&format!("line {n:04} {}", "x".repeat(40)));
        }
        let text = transcript.text();
        assert!(text.len() <= NOTE_MOST + 100, "{}", text.len());
        assert!(text.starts_with("line 0000"), "{text}");
        assert!(text.ends_with(&format!("line 4999 {}", "x".repeat(40))));
        let shared = transcript.shared();
        assert_eq!(shared.lines, 5_000);
        assert!(text.contains(&format!("[... {} lines left out ...]", shared.left_out)));
        let given = text.lines().count() - 1;
        assert_eq!(given + shared.left_out, 5_000);
    }

    #[test]
    fn a_small_window_is_given_less_of_the_output_and_still_its_end() {
        // Sixteen commands at their largest would fill the window.
        assert_eq!(note_room(None), NOTE_MOST);
        assert_eq!(note_room(Some(200_000)), NOTE_MOST);
        assert_eq!(note_room(Some(32_000)), 6_000);
        assert_eq!(note_room(Some(4_000)), NOTE_LEAST);
        assert_eq!(note_room(Some(0)), NOTE_LEAST);

        let mut transcript = Transcript::sized(note_room(Some(8_000)));
        for n in 0..5_000 {
            transcript.push(&format!("line {n:04} {}", "x".repeat(40)));
        }
        transcript.push(&"y".repeat(5_000));
        transcript.push("test result: FAILED. 1 failed");
        let text = transcript.text();
        assert!(text.len() <= 1_500 + 100, "{}", text.len());
        assert!(text.starts_with("line 0000"), "{text}");
        assert!(text.ends_with("test result: FAILED. 1 failed"), "{text}");
        // One long line cannot take the whole of a small note.
        assert!(text.contains(&format!("{} [... line cut ...]", "y".repeat(375))));
        assert!(!text.contains(&"y".repeat(376)));
    }

    fn lines(count: usize) -> Vec<Line> {
        (0..count).map(|n| Line::plain(format!("{n}"))).collect()
    }

    #[test]
    fn the_screen_is_sent_one_batch_at_a_time() {
        let mut pace = Pace::default();
        // The first goes straight on, and the command is read on.
        let step = pace.printed(lines(2), None);
        assert_eq!(step.send, Some((lines(2), None)));
        assert!(step.read_on);
        // What is printed before the screen has shown that waits.
        let step = pace.printed(lines(3), Some(Line::plain("40%")));
        assert_eq!(step.send, None);
        assert!(step.read_on);
        let step = pace.printed(lines(1), Some(Line::plain("80%")));
        assert_eq!(step.send, None);
        // Then it goes on together, with the line as it stands by now.
        let step = pace.shown();
        let mut waited = lines(3);
        waited.extend(lines(1));
        assert_eq!(step.send, Some((waited, Some(Line::plain("80%")))));
        // Nothing new: nothing is sent, and nothing is owed.
        assert_eq!(pace.shown(), Step::default());
        assert!(pace.rest().is_empty());
    }

    #[test]
    fn a_line_being_written_is_shown_when_nothing_else_is_new() {
        let mut pace = Pace::default();
        pace.printed(lines(1), None);
        pace.shown();
        let step = pace.printed(Vec::new(), Some(Line::plain("linking")));
        assert_eq!(step.send, Some((Vec::new(), Some(Line::plain("linking")))));
    }

    #[test]
    fn a_command_is_not_read_while_many_lines_wait_for_the_screen() {
        let mut pace = Pace::default();
        assert!(pace.printed(lines(10), None).read_on);
        // The screen is busy with those. A flood arrives behind them.
        let step = pace.printed(lines(WAITING_MOST), None);
        assert_eq!(step.send, None);
        assert!(!step.read_on, "the command waits to be read");
        // Once the screen has shown what it had, the flood goes to it and
        // the command is read again, once.
        let step = pace.shown();
        assert_eq!(step.send.map(|(lines, _)| lines.len()), Some(WAITING_MOST));
        assert!(step.read_on);
        // What waits when the command ends is not lost.
        assert_eq!(pace.printed(lines(4), None).send, None);
        assert_eq!(pace.rest().len(), 4);
        // The screen's word for the flood asks for no second read.
        assert!(!pace.shown().read_on);
    }

    #[test]
    fn letters_struck_over_themselves_are_bold_and_read_once() {
        let mut reader = Reader::default();
        // As `man` writes a heading, an option and a word in a sentence.
        let (lines, _) = reader.read(
            b"S\x08SE\x08EE\x08E A\x08AL\x08LS\x08SO\x08O\n  _\x08f_\x08i_\x08l_\x08e plain a\x08b\n",
        );
        assert_eq!(lines[0].text(), "SEE ALSO");
        assert!(lines[0].0.iter().all(|span| span.text.trim().is_empty()
            || matches!(span.tone, Tone::Shown(paint) if paint.bold)));
        assert_eq!(lines[1].text(), "  file plain b");
        assert!(lines[1].0.iter().any(|span| span.text == "file"
            && matches!(span.tone, Tone::Shown(paint) if paint.underline)));
        // The look ends with the letters it was for.
        let (lines, _) = reader.read(b"after\n");
        assert_eq!(lines[0], Line::plain("after"));
        // A stray backspace is nothing.
        assert_eq!(overstruck("\u{8}a\u{8}"), "a");
    }

    #[test]
    fn one_enormous_line_is_cut() {
        let mut transcript = Transcript::default();
        transcript.push(&"é".repeat(NOTE_LINE));
        let text = transcript.text();
        assert!(text.len() < NOTE_LINE + 40);
        assert!(text.ends_with("[... line cut ...]"));
    }

    #[test]
    fn the_note_says_what_ran_what_it_printed_and_how_it_ended() {
        let mut transcript = Transcript::default();
        transcript.push("error: nope");
        transcript.push("");
        let said = note("cargo test", &transcript, &Ending::Exited(Some(101)));
        assert_eq!(
            said,
            format!("{NOTE_OPENING}\n$ cargo test\nerror: nope\n[exit code 101]")
        );
        let silent = note("true", &Transcript::default(), &Ending::Stopped);
        assert!(silent.contains("\n(no output)\n[I stopped it"), "{silent}");
    }

    #[cfg(unix)]
    mod running {
        use super::*;
        use crate::actor_host::ActorHost;

        /// Stands where the screen does and passes on what it is sent.
        #[acton_actor]
        struct Watcher {
            seen: Option<mpsc::UnboundedSender<String>>,
            /// Whether it never says it has shown what it was sent.
            busy: bool,
        }

        impl Watcher {
            fn saw(&self, what: String) {
                if let Some(seen) = &self.seen {
                    let _ = seen.send(what);
                }
            }
        }

        async fn watcher(
            runtime: &mut ActorRuntime,
            busy: bool,
        ) -> (ActorHandle, mpsc::UnboundedReceiver<String>) {
            let (seen, saw) = mpsc::unbounded_channel();
            let mut watcher = runtime.new_actor::<Watcher>();
            watcher.model.seen = Some(seen);
            watcher.model.busy = busy;
            watcher.mutate_on_sync::<CommandBegan>(|actor, ctx| {
                actor.model.saw(format!("began {}", ctx.message().command));
            });
            watcher.mutate_on::<CommandPrinted>(|actor, ctx| {
                let printed = ctx.message();
                for line in &printed.lines {
                    actor.model.saw(format!("line {}", line.text()));
                }
                // A screen that is busy says nothing yet.
                if actor.model.busy {
                    return Reply::ready();
                }
                let reply = ctx.reply_envelope();
                let id = printed.id.clone();
                Reply::pending(async move { reply.send(OutputShown { id }).await })
            });
            watcher.mutate_on_sync::<CommandEnded>(|actor, ctx| {
                let read = ctx.message().shared.lines;
                actor.model.saw(format!("read {read}"));
                actor.model.saw("ended".to_string());
            });
            (watcher.start().await, saw)
        }

        struct Started {
            shell: ActorHandle,
            saw: mpsc::UnboundedReceiver<String>,
            dir: tempfile::TempDir,
        }

        async fn started(runtime: &mut ActorRuntime) -> Started {
            started_with(runtime, false).await
        }

        /// As [`started`], with a screen that never says it has shown
        /// what it was sent when `busy`.
        async fn started_with(runtime: &mut ActorRuntime, busy: bool) -> Started {
            // A shell that reads no startup file for a command, so what
            // this machine's own files set changes nothing here.
            started_in(runtime, busy, interpreter("/bin/sh", &[])).await
        }

        fn interpreter(program: &str, vars: &[(&str, &str)]) -> Interpreter {
            Interpreter {
                program: Some(program.into()),
                vars: vars
                    .iter()
                    .map(|(name, value)| (name.to_string(), value.to_string()))
                    .collect(),
            }
        }

        /// The shell `name` on this machine, when it is installed.
        fn installed(name: &str) -> Option<String> {
            ["/bin", "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin"]
                .iter()
                .map(|dir| format!("{dir}/{name}"))
                .find(|path| Path::new(path).exists())
        }

        async fn started_in(
            runtime: &mut ActorRuntime,
            busy: bool,
            interpreter: Interpreter,
        ) -> Started {
            let (screen, saw) = watcher(runtime, busy).await;
            let dir = tempfile::tempdir().expect("a directory");
            let dir_path = Some(dir.path().to_path_buf());
            let shell = start_with(runtime, &screen, dir_path, interpreter).await;
            Started { shell, saw, dir }
        }

        async fn run(shell: &ActorHandle, command: &str) -> (CommandId, mpsc::Receiver<Finished>) {
            let (caller, finished) = mpsc::channel(1);
            let id = CommandId::new();
            shell
                .send(RunCommand {
                    id: id.clone(),
                    command: command.to_string(),
                    room: (80, 24),
                    note_room: NOTE_MOST,
                    caller,
                })
                .await;
            (id, finished)
        }

        #[tokio::test]
        async fn a_command_runs_where_the_chat_works_and_reports_its_exit_code() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            std::fs::write(started.dir.path().join("here.txt"), "x").expect("a file");

            let (_id, mut finished) = run(&started.shell, "ls; echo oops >&2; exit 3").await;
            let finished = finished.recv().await.expect("an outcome");

            assert_eq!(finished.ending, Ending::Exited(Some(3)));
            assert!(finished.note.starts_with(NOTE_OPENING), "{}", finished.note);
            assert!(finished.note.contains("$ ls; echo oops >&2; exit 3\n"));
            assert!(finished.note.contains("here.txt"), "{}", finished.note);
            assert!(finished.note.contains("oops"), "{}", finished.note);
            assert!(
                finished.note.ends_with("[exit code 3]"),
                "{}",
                finished.note
            );

            // The screen was told in order, and of the end last.
            let mut seen = Vec::new();
            while let Some(what) = started.saw.recv().await {
                let over = what == "ended";
                seen.push(what);
                if over {
                    break;
                }
            }
            assert_eq!(
                seen.first().map(String::as_str),
                Some("began ls; echo oops >&2; exit 3")
            );
            assert!(seen.contains(&"line here.txt".to_string()), "{seen:?}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn the_command_writes_to_a_terminal_so_it_keeps_its_colours() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let started = started(&mut runtime).await;

            let (_id, mut finished) = run(
                &started.shell,
                "test -t 1 && test -t 2 && echo a-terminal; test -t 0 || echo no-keys; echo $PAGER",
            )
            .await;
            let finished = finished.recv().await.expect("an outcome");

            assert!(finished.note.contains("a-terminal"), "{}", finished.note);
            assert!(finished.note.contains("no-keys"), "{}", finished.note);
            assert!(finished.note.contains("\ncat\n"), "{}", finished.note);
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn stopping_ends_a_command_that_would_run_on() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            let (id, mut finished) = run(&started.shell, "echo started; sleep 600").await;
            while let Some(what) = started.saw.recv().await {
                if what == "line started" {
                    break;
                }
            }
            started.shell.send(StopCommand { id }).await;
            let finished = finished.recv().await.expect("an outcome");

            assert_eq!(finished.ending, Ending::Stopped);
            assert!(
                finished.note.contains("started\n[I stopped it"),
                "{}",
                finished.note
            );
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        /// What a command sees of the pagers and of itself, in each shell.
        const AS_TYPED: &str = "echo \"two  spaces\" # and a comment\necho $PAGER-$GIT_PAGER-$MANPAGER-$SYSTEMD_PAGER\nenv | grep -c ACTON_AI_COMMAND\nexit 3";

        #[tokio::test]
        async fn a_pager_set_by_a_startup_file_does_not_outlast_the_chat_s_own() {
            let Some(zsh) = installed("zsh") else {
                eprintln!("skipped: zsh is not installed");
                return;
            };
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            // zsh reads this for every command, after it has started.
            let home = tempfile::tempdir().expect("a directory");
            std::fs::write(
                home.path().join(".zshenv"),
                "export PAGER=less GIT_PAGER=less MANPAGER=less SYSTEMD_PAGER=less\n",
            )
            .expect("a startup file");
            let zdotdir = home.path().to_string_lossy().into_owned();
            let started = started_in(
                &mut runtime,
                false,
                interpreter(&zsh, &[("ZDOTDIR", &zdotdir)]),
            )
            .await;

            let (_id, mut finished) = run(&started.shell, AS_TYPED).await;
            let finished = finished.recv().await.expect("an outcome");

            assert!(
                finished.note.contains("\ncat-cat-cat-cat\n"),
                "{}",
                finished.note
            );
            // And the command ran as it was typed.
            assert!(
                finished.note.contains("\ntwo  spaces\n"),
                "{}",
                finished.note
            );
            assert_eq!(finished.ending, Ending::Exited(Some(3)));
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn each_known_shell_runs_the_command_as_typed_with_the_pagers_set() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            for name in ["sh", "bash", "zsh", "fish"] {
                let Some(shell) = installed(name) else {
                    eprintln!("skipped: {name} is not installed");
                    continue;
                };
                let started = started_in(&mut runtime, false, interpreter(&shell, &[])).await;
                let (_id, mut finished) = run(&started.shell, AS_TYPED).await;
                let finished = finished.recv().await.expect("an outcome");
                let note = &finished.note;
                assert!(note.contains("\ncat-cat-cat-cat\n"), "{name}: {note}");
                // What the command starts is not handed the command.
                assert!(note.contains("\ncat-cat-cat-cat\n0\n"), "{name}: {note}");
                assert!(note.contains("\ntwo  spaces\n"), "{name}: {note}");
                assert_eq!(finished.ending, Ending::Exited(Some(3)), "{name}");
            }
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_shell_that_is_not_known_is_given_the_command_alone() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            // `echo` stands for a shell of another kind: it is asked to run
            // `-c` and the command, and says so.
            let started = started_in(&mut runtime, false, interpreter("/bin/echo", &[])).await;
            let (_id, mut finished) = run(&started.shell, "ls 'a b'").await;
            let finished = finished.recv().await.expect("an outcome");
            assert!(
                finished.note.contains("\n-c ls 'a b'\n"),
                "{}",
                finished.note
            );
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_long_output_reaches_the_screen_whole_and_in_order() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            let (_id, mut finished) = run(&started.shell, "seq 1 20000").await;
            let finished = finished.recv().await.expect("an outcome");
            assert_eq!(finished.ending, Ending::Exited(Some(0)));

            let mut next = 1;
            while let Some(what) = started.saw.recv().await {
                if what == "ended" {
                    break;
                }
                if let Some(line) = what.strip_prefix("line ") {
                    assert_eq!(line, next.to_string());
                    next += 1;
                }
            }
            assert_eq!(next, 20_001);
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn output_without_end_is_read_no_faster_than_the_screen_shows_it() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            // The screen takes the first of it and is then busy for good.
            let mut started = started_with(&mut runtime, true).await;

            let (id, mut finished) = run(&started.shell, "yes").await;
            while let Some(what) = started.saw.recv().await {
                if what == "line y" {
                    break;
                }
            }
            started.shell.send(StopCommand { id }).await;
            let finished = finished.recv().await.expect("an outcome");
            assert_eq!(finished.ending, Ending::Stopped);

            // What the screen was sent first, then at most what may wait
            // and the read that passed it. However long the command ran,
            // no more of it was taken in.
            let mut read = None;
            while let Some(what) = started.saw.recv().await {
                if what == "ended" {
                    break;
                }
                if let Some(count) = what.strip_prefix("read ") {
                    read = count.parse::<usize>().ok();
                }
            }
            let read = read.expect("how much was read");
            assert!(read <= WAITING_MOST + CHUNK, "{read} lines were read");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_request_to_stop_another_command_stops_nothing() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let started = started(&mut runtime).await;

            let (_id, mut finished) = run(&started.shell, "echo still here").await;
            started
                .shell
                .send(StopCommand {
                    id: CommandId::new(),
                })
                .await;
            let finished = finished.recv().await.expect("an outcome");

            assert_eq!(finished.ending, Ending::Exited(Some(0)));
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_program_that_takes_the_whole_screen_is_stopped_and_named() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let started = started(&mut runtime).await;

            let (_id, mut finished) = run(
                &started.shell,
                "printf 'x\\033[?1049h\\033[Hmenu'; sleep 600",
            )
            .await;
            let finished = finished.recv().await.expect("an outcome");

            assert_eq!(finished.ending, Ending::NeedsTerminal);
            // What it drew on its way there is not kept as its output.
            assert!(
                finished.note.contains("\n(no output)\n"),
                "{}",
                finished.note
            );
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn what_a_command_leaves_in_the_background_does_not_keep_it_from_ending() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let started = started(&mut runtime).await;

            let (_id, mut finished) = run(&started.shell, "sleep 20 & echo foreground done").await;
            let finished = tokio::time::timeout(Duration::from_secs(10), finished.recv())
                .await
                .expect("the command ends without its background process")
                .expect("an outcome");

            assert_eq!(finished.ending, Ending::Exited(Some(0)));
            assert!(
                finished.note.contains("foreground done"),
                "{}",
                finished.note
            );
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_second_command_is_refused_while_one_runs() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let started = started(&mut runtime).await;

            let (first, mut first_finished) = run(&started.shell, "sleep 600").await;
            let (_second, mut second_finished) = run(&started.shell, "echo second").await;
            let refused = second_finished.recv().await.expect("an outcome");
            assert!(matches!(refused.ending, Ending::Failed(_)), "{refused:?}");

            started.shell.send(StopCommand { id: first }).await;
            let stopped = first_finished.recv().await.expect("an outcome");
            assert_eq!(stopped.ending, Ending::Stopped);
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_shell_that_stops_takes_its_command_with_it() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            let marker = started.dir.path().join("pid");

            let (_id, _finished) = run(
                &started.shell,
                &format!("echo $$ > {}; echo started; sleep 600", marker.display()),
            )
            .await;
            while let Some(what) = started.saw.recv().await {
                if what == "line started" {
                    break;
                }
            }
            let pid: i32 = std::fs::read_to_string(&marker)
                .expect("the command wrote its process id")
                .trim()
                .parse()
                .expect("a process id");
            started.shell.stop().await.expect("the shell stops");

            // The command was killed as the shell let go of it. It is gone
            // once the system has taken it away, which is not at once.
            let pid = nix::unistd::Pid::from_raw(pid);
            let gone = async {
                while nix::sys::signal::kill(pid, None).is_ok() {
                    tokio::task::yield_now().await;
                }
            };
            tokio::time::timeout(Duration::from_secs(10), gone)
                .await
                .expect("the command is gone");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }
    }
}
