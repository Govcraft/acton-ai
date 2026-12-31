//! Commands the person runs themselves, for any front end.
//!
//! A chat lets the person run a command of their own from where they type:
//! the CLI takes a line that starts with `!`. This module is everything
//! about that but the drawing. One actor, the [`Shell`], owns the command
//! that is running. A front end asks it to run one with [`RunCommand`] and
//! names the actor that is told about it:
//!
//! | The front end is sent | when |
//! |---|---|
//! | [`CommandStarted`] | the command has started |
//! | [`CommandPrinted`] | it printed something; answer with [`OutputShown`] |
//! | [`CommandEnded`] | it is over, or never started |
//!
//! Every [`RunCommand`] gets exactly one [`CommandEnded`], after everything
//! else about that command. A command that did not start gets only that.
//! [`StopCommand`] stops the command and everything it started.
//!
//! ```rust,ignore
//! use acton_ai::shell::*;
//!
//! // In the front end's actor:
//! window.mutate_on::<CommandPrinted>(|actor, ctx| {
//!     let printed = ctx.message();
//!     actor.model.draw(&printed.lines, printed.partial.as_ref());
//!     let shown = OutputShown { id: printed.id.clone() };
//!     let shell = ctx.reply_envelope();
//!     Reply::pending(async move { shell.send(shown).await })
//! });
//! window.mutate_on::<CommandEnded>(|actor, ctx| {
//!     let conversation = actor.model.conversation.clone();
//!     let note = ctx.message().note.clone();
//!     Reply::pending(async move {
//!         if let Some(note) = note {
//!             conversation.note(note).await;
//!         }
//!     })
//! });
//!
//! // Where the chat is put together:
//! let shell = Shell::start(&mut runtime, ShellOptions::new().dir(workspace)).await;
//! if let Some(command) = command_in(&entered) {
//!     let run = RunCommand::new(command, &window).secrets(ai.secret_source());
//!     shell.send(run).await;
//! }
//! ```
//!
//! # What the model reads
//!
//! Running a command asks the model nothing. [`CommandEnded::note`] holds
//! the command, the start and the end of what it printed, and how it ended.
//! Give it to [`Conversation::note`](crate::conversation::Conversation::note)
//! and the model reads it with the person's next message. It holds none of
//! the keys that [`RunCommand::secrets`] knows.
//!
//! # Output is paced by the front end
//!
//! The shell sends one [`CommandPrinted`] and holds the next until the
//! front end answers [`OutputShown`], and the command is read no further
//! while many lines wait. A command that prints without end is then slowed
//! to what the front end shows, and little waits in memory. A front end
//! that never answers sees the first batch and then nothing until the
//! command is over; the command can wait for as long as that takes, and
//! [`StopCommand`] still stops it.
//!
//! # When a command stops
//!
//! A command never outlives who it runs for. It is stopped, with everything
//! it started in its process group, when it is asked to with
//! [`StopCommand`], when the front end's actor stops, and when the shell
//! stops.
//!
//! # Whose command it is
//!
//! The person's own. It runs as them, in the directory the shell was
//! started with, outside the sandbox and without the approvals a call from
//! the model goes through. **Send [`RunCommand`] only for what the person
//! entered**, never for text a model or a tool wrote.
//!
//! It starts with this process's environment. An application started from a
//! desktop, such as from the Dock on macOS, can have a shorter `PATH` than
//! the person's terminal does, and a command they can run there may then
//! not be found. [`login_shell`](crate::login_shell) makes up for that.

use std::path::PathBuf;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use tokio::sync::mpsc;

use crate::prompt::BackgroundTurn;
use crate::secrets::SecretSource;
use crate::types::CommandId;

mod note;
pub(crate) mod output;
mod pace;
mod reader;
mod running;

pub use output::{Color, OutputLine, OutputSpan, Paint};

use note::{note, note_room, Transcript};
use pace::{Pace, Step};
use reader::{Reader, Takeover};
use running::{follow, launch, Interpreter};

/// What the person starts a line with for it to be a command.
pub const MARK: char = '!';

/// How a note about a command opens in the conversation, inside the lines
/// [`Conversation::note`](crate::conversation::Conversation::note) puts
/// around every note. The model reads the note as part of the user's next
/// message; a reader of a stored session can tell by this line that the
/// note is a command's record.
pub const NOTE_OPENING: &str = "I ran this command in my terminal myself.";

/// The room a command's output has when nobody says, in columns and rows.
const USUAL_ROOM: (u16, u16) = (80, 24);

/// The command in what was entered, when it is one: a line that starts with
/// [`MARK`]. It is empty when there is nothing after the mark.
#[must_use]
pub fn command_in(entered: &str) -> Option<&str> {
    entered.strip_prefix(MARK).map(str::trim)
}

/// Whether `command` only changes the shell it runs in, which ends with it:
/// a `cd`, or a variable set for what follows. Each command starts afresh,
/// so a front end can tell the person that this one carried nothing over.
#[must_use]
pub fn changes_only_its_own_shell(command: &str) -> bool {
    let alone = !command.contains(['&', ';', '|', '\n']);
    let first = command.split_whitespace().next().unwrap_or_default();
    alone && matches!(first, "cd" | "pushd" | "popd" | "export" | "unset")
}

/// How a command came to its end.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Ending {
    /// It ran to its end, with this exit code. `None` when a signal ended
    /// it.
    Exited(Option<i32>),
    /// It was stopped with [`StopCommand`].
    Stopped,
    /// It asked for a whole screen of its own, as an editor or a pager
    /// does, and was stopped.
    NeedsTerminal,
    /// It did not start, because the shell was still running another. That
    /// one runs on.
    Busy,
    /// It did not start, or was lost, for this reason.
    Failed(String),
}

/// How much of a command's output the model is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Shared {
    /// The lines the command printed.
    pub lines: usize,
    /// How many of them the model is not given.
    pub left_out: usize,
}

/// A command the person ran, as a saved conversation holds it: see
/// [`memory::note::read`](crate::memory::note::read).
///
/// Displayed, it reads as in a terminal: the command after a `$`, what it
/// printed, and how it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RanCommand {
    /// The command as it was entered.
    pub command: String,
    /// What it printed, as far as the model was given it: without colours,
    /// and with a line in place of what was left out. Empty when it printed
    /// nothing.
    pub printed: String,
    /// How it came to its end. `None` when the note was cut before it says.
    pub ending: Option<Ending>,
}

impl RanCommand {
    /// The command `noted`, the inside of a note, is the record of. `None`
    /// when it is about something else.
    pub(crate) fn read(noted: &str) -> Option<Self> {
        note::read(noted)
    }
}

/// To the shell: run a command the person entered.
///
/// One runs at a time. A command sent while another runs ends at once as
/// [`Ending::Busy`].
#[acton_message]
pub struct RunCommand {
    id: CommandId,
    command: String,
    front_end: ActorHandle,
    owner: Option<ActorHandle>,
    room: (u16, u16),
    window: Option<usize>,
    secrets: SecretSource,
}

impl RunCommand {
    /// Runs `command` and tells `front_end` about it. The command stops
    /// when that actor does.
    #[must_use]
    pub fn new(command: impl Into<String>, front_end: &ActorHandle) -> Self {
        Self {
            id: CommandId::new(),
            command: command.into(),
            front_end: front_end.clone(),
            owner: None,
            room: USUAL_ROOM,
            window: None,
            secrets: SecretSource::default(),
        }
    }

    /// Tells `owner` how the command ends too, with a [`CommandEnded`] of its
    /// own. That is for an actor that keeps the conversation while another
    /// one shows the output. It hears of the end even when the front end's
    /// actor stops first, which stops the command.
    #[must_use]
    pub fn owned_by(mut self, owner: &ActorHandle) -> Self {
        self.owner = Some(owner.clone());
        self
    }

    /// The room its output is shown in, which the command is told and may
    /// lay its output out for. 80 columns and 24 rows by default.
    #[must_use]
    pub fn room(mut self, columns: u16, rows: u16) -> Self {
        self.room = (columns, rows);
        self
    }

    /// How many tokens the model's window leaves for messages, as
    /// [`ContextWindow::available_tokens`](crate::memory::ContextWindow::available_tokens)
    /// says. The note about the command is kept to a small part of it. When
    /// it is `None`, as by default, the note may be as long as one gets:
    /// about 10,000 bytes of output.
    #[must_use]
    pub fn window(mut self, tokens: Option<usize>) -> Self {
        self.window = tokens;
        self
    }

    /// Keeps the keys and tokens `secrets` knows out of the note about the
    /// command, as they are when it ends. [`ActonAI::secret_source`] gives
    /// those of a runtime. A long line of the output is cut for the note, and
    /// what is left of a key there is found only here, not in the note
    /// afterwards. By default none is looked for.
    ///
    /// What the front end is sent stays as the command printed it.
    ///
    /// [`ActonAI::secret_source`]: crate::facade::ActonAI::secret_source
    #[must_use]
    pub fn secrets(mut self, secrets: SecretSource) -> Self {
        self.secrets = secrets;
        self
    }

    /// Names this command in everything that is said about it.
    #[must_use]
    pub fn id(&self) -> &CommandId {
        &self.id
    }
}

/// To the shell: stop the command, and everything it started.
///
/// It ends as [`Ending::Stopped`]. Nothing happens when the command is
/// already over.
#[acton_message]
pub struct StopCommand {
    /// The command to stop.
    pub id: CommandId,
}

/// To the shell: what the front end was last sent of this command's output
/// is shown, and it can take more.
#[acton_message]
pub struct OutputShown {
    /// The command that printed it.
    pub id: CommandId,
}

/// To the front end: a command has started.
#[acton_message]
#[non_exhaustive]
pub struct CommandStarted {
    /// The command's name.
    pub id: CommandId,
    /// The command as it was entered.
    pub command: String,
}

/// To the front end: the command printed something. Answer with
/// [`OutputShown`] through the reply envelope once it is shown; until then
/// no more is sent.
#[acton_message]
#[non_exhaustive]
pub struct CommandPrinted {
    /// The command that printed it.
    pub id: CommandId,
    /// The lines that ended, in order.
    pub lines: Vec<OutputLine>,
    /// The line it is still writing, as it stands. It takes the place of
    /// the one sent before, and is sent among `lines` once it ends.
    pub partial: Option<OutputLine>,
}

/// To the front end: the command is over. Sent once for every
/// [`RunCommand`], after everything else about that command.
#[acton_message]
#[non_exhaustive]
pub struct CommandEnded {
    /// The command that is over.
    pub id: CommandId,
    /// The command as it was entered.
    pub command: String,
    /// How it came to its end.
    pub ending: Ending,
    /// How much of its output `note` holds.
    pub shared: Shared,
    /// That output as the command printed it, without colours and with a
    /// line in place of what was left out. It is for the person: a key it
    /// printed is still in it.
    pub printed: String,
    /// What the model should read of it, for
    /// [`Conversation::note`](crate::conversation::Conversation::note),
    /// without the [`secrets`](RunCommand::secrets) the command came with.
    /// `None` when the command never ran, which leaves nothing to tell.
    pub note: Option<String>,
}

/// From the task that follows the command: bytes it printed.
#[acton_message]
struct Printed {
    id: CommandId,
    bytes: Vec<u8>,
}

/// From the task that follows the command: there is no more to follow.
#[acton_message]
struct WatchEnded {
    id: CommandId,
    over: Over,
}

/// Why a command is followed no further.
#[derive(Debug, Clone)]
enum Over {
    /// It ended, with this exit code if it has one.
    Exited(Option<i32>),
    /// It could not be waited for.
    Lost(String),
    /// The front end's actor has stopped, and nobody is left to run it for.
    NobodyWatches,
}

/// Where a [`Shell`] runs its commands.
#[derive(Debug, Clone, Default)]
pub struct ShellOptions {
    dir: Option<PathBuf>,
    interpreter: Interpreter,
}

impl ShellOptions {
    /// Commands that start where this process is.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts every command in `dir`: the directory the chat works in.
    #[must_use]
    pub fn dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = Some(dir.into());
        self
    }

    /// Has `interpreter` run the commands in place of the person's own
    /// shell.
    #[cfg(all(test, unix))]
    fn interpreter(mut self, interpreter: Interpreter) -> Self {
        self.interpreter = interpreter;
        self
    }
}

/// The one owner of the person's running command. See the
/// [module](self) for what it is sent and what it sends.
///
/// Start one for each chat. It runs one command at a time, and the commands
/// of one shell do not wait for another's.
#[acton_actor]
pub struct Shell {
    options: ShellOptions,
    running: Option<Running>,
}

/// Who hears of a command.
#[derive(Debug, Clone)]
struct Hears {
    /// Where what the command prints is shown. What the front end answers
    /// comes back to the shell.
    front_end: OutboundEnvelope,
    /// Who else is told how it ends.
    owner: Option<OutboundEnvelope>,
}

impl Hears {
    async fn end(self, ended: CommandEnded) {
        if let Some(owner) = self.owner {
            owner.send(ended.clone()).await;
        }
        self.front_end.send(ended).await;
    }
}

/// The command that is running.
#[derive(Debug)]
struct Running {
    id: CommandId,
    command: String,
    hears: Hears,
    reader: Reader,
    transcript: Transcript,
    secrets: SecretSource,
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
    /// sends the front end what it is to be sent now.
    fn carry_out(&self, step: Step) -> BoxFuture<'static, ()> {
        if step.read_on {
            // One read is asked for at a time, so there is room. When the
            // task has gone there is nothing left to read.
            let _ = self.read_on.try_send(());
        }
        let Some((lines, partial)) = step.send else {
            return Reply::ready();
        };
        let printed = CommandPrinted {
            id: self.id.clone(),
            lines,
            partial,
        };
        let front_end = self.hears.front_end.clone();
        Reply::pending(async move { front_end.send(printed).await })
    }
}

impl Shell {
    /// Starts a shell with nothing running. Stop it when its chat is over:
    /// a command that is still running stops with it.
    pub async fn start(runtime: &mut ActorRuntime, options: ShellOptions) -> ActorHandle {
        let mut shell = runtime.new_actor::<Self>();
        shell.model.options = options;

        shell.mutate_on::<RunCommand>(|actor, ctx| {
            let run = ctx.message().clone();
            let front_end = actor
                .handle()
                .create_envelope(Some(run.front_end.reply_address()));
            let owner = run
                .owner
                .as_ref()
                .map(|owner| actor.handle().create_envelope(Some(owner.reply_address())));
            let hears = Hears { front_end, owner };
            if actor.model.running.is_some() {
                return refused(hears, run, Ending::Busy);
            }
            let ShellOptions { dir, interpreter } = &actor.model.options;
            let launched = launch(&run.command, interpreter, dir.as_deref(), run.room);
            let (command, output) = match launched {
                Ok(started) => started,
                Err(error) => return refused(hears, run, Ending::Failed(error.to_string())),
            };
            let (read_on, may_read) = mpsc::channel(1);
            let following = BackgroundTurn::start(
                actor.handle(),
                follow(
                    command,
                    output,
                    may_read,
                    actor.handle().clone(),
                    run.front_end.clone(),
                    run.id.clone(),
                ),
            );
            let started = CommandStarted {
                id: run.id.clone(),
                command: run.command.clone(),
            };
            let front_end = hears.front_end.clone();
            actor.model.running = Some(Running {
                id: run.id,
                command: run.command,
                hears,
                reader: Reader::default(),
                transcript: Transcript::sized(note_room(run.window)),
                secrets: run.secrets,
                takeover: Takeover::default(),
                pace: Pace::default(),
                read_on,
                _following: following,
            });
            Reply::pending(async move { front_end.send(started).await })
        });

        shell.mutate_on::<Printed>(|actor, ctx| {
            let printed = ctx.message();
            // What a command that was stopped had still sent is not shown.
            let Some(running) = actor.model.running_as(&printed.id) else {
                return Reply::ready();
            };
            if running.takeover.seen_in(&printed.bytes) {
                return actor.model.end(Ending::NeedsTerminal);
            }
            let (lines, partial) = running.reader.read(&printed.bytes);
            let goes_on = running.reader.is_mid_line();
            running.transcript.take(&lines, goes_on);
            let step = running.pace.printed(lines, partial);
            running.carry_out(step)
        });

        shell.mutate_on::<OutputShown>(|actor, ctx| {
            // The last of a command that is over needs nothing after it.
            let Some(running) = actor.model.running_as(&ctx.message().id) else {
                return Reply::ready();
            };
            let step = running.pace.shown();
            running.carry_out(step)
        });

        shell.mutate_on::<WatchEnded>(|actor, ctx| {
            let WatchEnded { id, over } = ctx.message();
            if actor.model.running_as(id).is_none() {
                return Reply::ready();
            }
            match over {
                Over::Exited(code) => actor.model.end(Ending::Exited(*code)),
                Over::Lost(reason) => actor.model.end(Ending::Failed(reason.clone())),
                Over::NobodyWatches => {
                    // Nobody is left to show it. The command stopped when
                    // the task that followed it returned.
                    actor.model.end(Ending::Stopped)
                }
            }
        });

        shell.mutate_on::<StopCommand>(|actor, ctx| {
            if actor.model.running_as(&ctx.message().id).is_none() {
                return Reply::ready();
            }
            actor.model.end(Ending::Stopped)
        });

        shell.start().await
    }

    /// The running command, when it is the one `id` names.
    fn running_as(&mut self, id: &CommandId) -> Option<&mut Running> {
        self.running.as_mut().filter(|running| running.id == *id)
    }

    /// Ends the running command as `ending`. The front end is sent what it
    /// had printed and then its end. A command that is still running is
    /// stopped by this.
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
            // The command may have been stopped in the middle of a word.
            running.transcript.push_piece(&line.text(), true);
        }
        let mut last = running.pace.rest();
        last.extend(unended);
        let transcript = std::mem::take(&mut running.transcript);
        let secrets = running.secrets.clone();
        let mut ended = CommandEnded {
            id: running.id.clone(),
            command: running.command.clone(),
            shared: transcript.shared(),
            printed: transcript.text(),
            note: None,
            ending,
        };
        let hears = running.hears.clone();
        // Here the command stops, if it has not ended by itself.
        drop(running);
        Reply::pending(async move {
            if !last.is_empty() {
                let printed = CommandPrinted {
                    id: ended.id.clone(),
                    lines: last,
                    partial: None,
                };
                hears.front_end.send(printed).await;
            }
            let secrets = secrets.now().await;
            let command = secrets.taken_out_of(&ended.command);
            let command = command.as_ref().unwrap_or(&ended.command);
            ended.note = note(command, &transcript.without(&secrets), &ended.ending);
            hears.end(ended).await;
        })
    }
}

/// Reports a command that never ran.
fn refused(hears: Hears, run: RunCommand, ending: Ending) -> BoxFuture<'static, ()> {
    let ended = CommandEnded {
        id: run.id,
        command: run.command,
        ending,
        shared: Shared::default(),
        printed: String::new(),
        note: None,
    };
    Reply::pending(async move { hears.end(ended).await })
}

/// The note about a command that ran and was stopped with whoever followed
/// it, so that nobody can say what it printed.
pub(crate) fn note_of_a_lost(command: &str) -> Option<String> {
    let mut transcript = Transcript::default();
    transcript.push("(what it had printed was lost)");
    note(command, &transcript, &Ending::Stopped)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[cfg(unix)]
    mod commands {
        use std::path::Path;
        use std::time::Duration;

        use super::super::pace::WAITING_MOST;
        use super::super::running::CHUNK;
        use super::*;
        use crate::actor_host::ActorHost;
        use crate::secrets::Secrets;

        /// Stands where a front end does and passes on what it is sent.
        #[acton_actor]
        struct Watcher {
            seen: Option<mpsc::UnboundedSender<String>>,
            /// Whether it never says it has shown what it was sent.
            busy: bool,
            /// Where each command's end goes, whole.
            ends: Option<mpsc::UnboundedSender<CommandEnded>>,
        }

        impl Watcher {
            fn saw(&self, what: String) {
                if let Some(seen) = &self.seen {
                    let _ = seen.send(what);
                }
            }
        }

        async fn started_in(
            runtime: &mut ActorRuntime,
            busy: bool,
            interpreter: Interpreter,
        ) -> Started {
            let (seen, saw) = mpsc::unbounded_channel();
            let (ends, ended) = mpsc::unbounded_channel();
            let mut watcher = runtime.new_actor::<Watcher>();
            watcher.model.seen = Some(seen);
            watcher.model.busy = busy;
            watcher.model.ends = Some(ends);
            watcher.mutate_on_sync::<CommandStarted>(|actor, ctx| {
                actor
                    .model
                    .saw(format!("started {}", ctx.message().command));
            });
            watcher.mutate_on::<CommandPrinted>(|actor, ctx| {
                let printed = ctx.message();
                for line in &printed.lines {
                    actor.model.saw(format!("line {}", line.text()));
                }
                // A screen that is busy says nothing yet.
                if actor.model.busy {
                    actor.model.saw("printed".to_string());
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
                if let Some(ends) = &actor.model.ends {
                    let _ = ends.send(ctx.message().clone());
                }
            });
            let dir = tempfile::tempdir().expect("a directory");
            let options = ShellOptions::new().dir(dir.path()).interpreter(interpreter);
            Started {
                front_end: watcher.start().await,
                shell: Shell::start(runtime, options).await,
                saw,
                ended,
                dir,
            }
        }

        struct Started {
            front_end: ActorHandle,
            shell: ActorHandle,
            ended: mpsc::UnboundedReceiver<CommandEnded>,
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

        impl Started {
            async fn run(&self, command: &str) -> CommandId {
                let run = RunCommand::new(command, &self.front_end);
                let id = run.id().clone();
                self.shell.send(run).await;
                id
            }

            async fn stop(&self, id: CommandId) {
                self.shell.send(StopCommand { id }).await;
            }

            /// How the next command to end did, and the note about it.
            async fn end(&mut self) -> (Ending, String) {
                let ended = self.ended.recv().await.expect("an outcome");
                (ended.ending, ended.note.unwrap_or_default())
            }

            /// Waits until the front end was sent `what`.
            async fn sees(&mut self, what: &str) {
                while let Some(seen) = self.saw.recv().await {
                    if seen == what {
                        return;
                    }
                }
                panic!("the front end was never sent {what:?}");
            }

            /// Runs a command that says "up" and is then silent for long,
            /// with something it started in the background, and returns
            /// the process ids of both.
            async fn run_two(&mut self) -> Vec<i32> {
                let pids = self.dir.path().join("pids");
                self.run(&format!(
                    "sleep 600 & echo $$ $! > {}; echo up; sleep 600",
                    pids.display()
                ))
                .await;
                self.sees("line up").await;
                std::fs::read_to_string(&pids)
                    .expect("the command wrote its process ids")
                    .split_whitespace()
                    .map(|pid| pid.parse().expect("a process id"))
                    .collect()
            }
        }

        /// Waits until none of `pids` runs. Killed processes are gone once
        /// the system has taken them away, which is not at once.
        async fn gone(pids: Vec<i32>) {
            let gone = async {
                for pid in pids {
                    while runs(pid) {
                        tokio::task::yield_now().await;
                    }
                }
            };
            tokio::time::timeout(Duration::from_secs(10), gone)
                .await
                .expect("the command and what it started are gone");
        }

        /// Whether the process `pid` is there and not just waiting to be
        /// taken away by whoever started it.
        fn runs(pid: i32) -> bool {
            if nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err() {
                return false;
            }
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .map_or(true, |stat| !stat.contains(") Z "))
        }

        #[tokio::test]
        async fn a_command_runs_where_the_chat_works_and_reports_its_exit_code() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            std::fs::write(started.dir.path().join("here.txt"), "x").expect("a file");

            started.run("ls; echo oops >&2; exit 3").await;
            let (ending, note) = started.end().await;

            assert_eq!(ending, Ending::Exited(Some(3)));
            assert!(note.starts_with(NOTE_OPENING), "{note}");
            assert!(note.contains("$ ls; echo oops >&2; exit 3\n"));
            assert!(note.contains("here.txt"), "{note}");
            assert!(note.contains("oops"), "{note}");
            assert!(note.ends_with("[exit code 3]"), "{note}");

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
                Some("started ls; echo oops >&2; exit 3")
            );
            assert!(seen.contains(&"line here.txt".to_string()), "{seen:?}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn the_command_writes_to_a_terminal_so_it_keeps_its_colours() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            started
                .run(
                    "test -t 1 && test -t 2 && echo a-terminal; test -t 0 || echo no-keys; \
                     echo $PAGER",
                )
                .await;
            let (_, note) = started.end().await;

            assert!(note.contains("a-terminal"), "{note}");
            assert!(note.contains("no-keys"), "{note}");
            assert!(note.contains("\ncat\n"), "{note}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn stopping_ends_a_command_that_would_run_on() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            let id = started.run("echo started; sleep 600").await;
            while let Some(what) = started.saw.recv().await {
                if what == "line started" {
                    break;
                }
            }
            started.stop(id).await;
            let (ending, note) = started.end().await;

            assert_eq!(ending, Ending::Stopped);
            assert!(note.contains("started\n[I stopped it"), "{note}");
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
            let mut started = started_in(
                &mut runtime,
                false,
                interpreter(&zsh, &[("ZDOTDIR", &zdotdir)]),
            )
            .await;

            started.run(AS_TYPED).await;
            let (ending, note) = started.end().await;

            assert!(note.contains("\ncat-cat-cat-cat\n"), "{note}");
            // And the command ran as it was typed.
            assert!(note.contains("\ntwo  spaces\n"), "{note}");
            assert_eq!(ending, Ending::Exited(Some(3)));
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
                let mut started = started_in(&mut runtime, false, interpreter(&shell, &[])).await;
                started.run(AS_TYPED).await;
                let (ending, note) = started.end().await;
                assert!(note.contains("\ncat-cat-cat-cat\n"), "{name}: {note}");
                // What the command starts is not handed the command.
                assert!(note.contains("\ncat-cat-cat-cat\n0\n"), "{name}: {note}");
                assert!(note.contains("\ntwo  spaces\n"), "{name}: {note}");
                assert_eq!(ending, Ending::Exited(Some(3)), "{name}");
            }
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_shell_that_is_not_known_is_given_the_command_alone() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            // `echo` stands for a shell of another kind: it is asked to run
            // `-c` and the command, and says so.
            let mut started = started_in(&mut runtime, false, interpreter("/bin/echo", &[])).await;
            started.run("ls 'a b'").await;
            let (_, note) = started.end().await;
            assert!(note.contains("\n-c ls 'a b'\n"), "{note}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_long_output_reaches_the_screen_whole_and_in_order() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            started.run("seq 1 20000").await;
            let (ending, _) = started.end().await;
            assert_eq!(ending, Ending::Exited(Some(0)));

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

            let id = started.run("yes").await;
            // Which need not hold a whole line: the first read can end before
            // the first line does.
            started.sees("printed").await;
            started.stop(id).await;
            let (ending, _) = started.end().await;
            assert_eq!(ending, Ending::Stopped);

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

        /// A key as long as a sign-in token.
        fn long_key() -> String {
            (0..300).map(|n| format!("K{n:04}")).collect()
        }

        #[tokio::test]
        async fn no_part_of_a_key_is_in_the_note_wherever_the_output_is_cut() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            let key = long_key();
            let held = started.dir.path().join("key");
            std::fs::write(&held, &key).expect("it is written");
            let fill = |length: usize| format!("head -c {length} /dev/zero | tr '\\0' .");
            let commands = [
                // Longer than a line may be.
                "cat key; echo".to_string(),
                // Across the end of what is kept of a line.
                format!("{}; cat key; echo", fill(900)),
                // Across two reads of the output.
                format!("{}; cat key; echo", fill(CHUNK - 600)),
                // Over before it was written whole.
                "head -c 700 key".to_string(),
            ];
            for command in commands {
                for window in [None, Some(4_000)] {
                    let run = RunCommand::new(&command, &started.front_end).window(window);
                    let run = run.secrets(Secrets::new([key.as_str()]).into());
                    started.shell.send(run).await;
                    let ended = started.ended.recv().await.expect("an outcome");
                    let note = ended.note.expect("it ran");
                    assert!(ended.printed.len() > 200, "{}", ended.printed);
                    for part in ["K0000K0001", "K0150K0151", "K0298K0299"] {
                        assert!(!note.contains(part), "{command}: {note}");
                    }
                }
            }
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_request_to_stop_another_command_stops_nothing() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            started.run("echo still here").await;
            started.stop(CommandId::new()).await;
            let (ending, _) = started.end().await;

            assert_eq!(ending, Ending::Exited(Some(0)));
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_program_that_takes_the_whole_screen_is_stopped_and_named() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            started
                .run("printf 'x\\033[?1049h\\033[Hmenu'; sleep 600")
                .await;
            let (ending, note) = started.end().await;

            assert_eq!(ending, Ending::NeedsTerminal);
            // What it drew on its way there is not kept as its output.
            assert!(note.contains("\n(no output)\n"), "{note}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn what_a_command_leaves_in_the_background_does_not_keep_it_from_ending() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            started.run("sleep 20 & echo foreground done").await;
            let (ending, note) = tokio::time::timeout(Duration::from_secs(10), started.end())
                .await
                .expect("the command ends without its background process");

            assert_eq!(ending, Ending::Exited(Some(0)));
            assert!(note.contains("foreground done"), "{note}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_second_command_is_refused_under_its_own_name_and_the_first_runs_on() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            let go = started.dir.path().join("go");

            // The first ends by itself, and only after the second was
            // refused.
            let waits = "echo first; while [ ! -e go ]; do sleep 0.05; done; echo still first";
            let first = started.run(waits).await;
            started.sees("line first").await;
            let second = started.run("echo second").await;

            let refused = started.ended.recv().await.expect("an outcome");
            assert_eq!(refused.id, second);
            assert_eq!(refused.command, "echo second");
            assert_eq!(refused.ending, Ending::Busy);
            assert_eq!(refused.note, None);

            std::fs::write(go, "").expect("a file");
            let ended = started.ended.recv().await.expect("an outcome");
            assert_eq!(ended.id, first);
            assert_eq!(ended.ending, Ending::Exited(Some(0)));
            let note = ended.note.expect("a note");
            assert!(note.contains("\nfirst\nstill first\n"), "{note}");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_command_that_cannot_start_says_why_and_leaves_no_note() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let missing = interpreter("/no/such/shell", &[]);
            let mut started = started_in(&mut runtime, false, missing).await;

            let id = started.run("ls").await;
            let ended = started.ended.recv().await.expect("an outcome");

            assert_eq!(ended.id, id);
            assert!(matches!(ended.ending, Ending::Failed(_)), "{ended:?}");
            assert_eq!(ended.note, None);
            // It never started, so nothing said that it did.
            assert_eq!(started.saw.recv().await.as_deref(), Some("read 0"));
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn stopping_a_command_that_is_over_does_nothing() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;

            let first = started.run("echo one").await;
            assert_eq!(started.end().await.0, Ending::Exited(Some(0)));
            started.stop(first.clone()).await;
            // Nor does it reach the command that runs next.
            let second = started.run("echo two; sleep 0.2; echo three").await;
            started.stop(first).await;
            let ended = started.ended.recv().await.expect("an outcome");

            assert_eq!(ended.id, second);
            assert_eq!(ended.ending, Ending::Exited(Some(0)));
            assert!(ended.note.expect("a note").contains("\ntwo\nthree\n"));
            started.shell.stop().await.expect("the shell stops");
            assert!(started.ended.try_recv().is_err(), "one end for each");
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_shell_that_stops_takes_its_command_and_what_it_started_with_it() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            let pids = started.run_two().await;

            started.shell.stop().await.expect("the shell stops");

            gone(pids).await;
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_silent_command_stops_when_its_front_end_does() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut started = started(&mut runtime).await;
            let pids = started.run_two().await;

            started.front_end.stop().await.expect("the front end stops");

            gone(pids).await;
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_command_nobody_reads_stops_when_its_front_end_or_its_shell_does() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            for front_end_stops in [true, false] {
                // This front end never says that it showed anything, so the
                // command is soon read no further and waits to write.
                let mut started = started_with(&mut runtime, true).await;
                started.run("echo $$ > pid; yes").await;
                // Not "line y": the first read can end before the first line
                // does, and a front end this busy is sent nothing more.
                started.sees("printed").await;
                let pid = std::fs::read_to_string(started.dir.path().join("pid"))
                    .expect("the command wrote its process id")
                    .trim()
                    .parse()
                    .expect("a process id");

                let stops = if front_end_stops {
                    &started.front_end
                } else {
                    &started.shell
                };
                stops.stop().await.expect("it stops");

                gone(vec![pid]).await;
            }
            runtime.shutdown_all().await.expect("a clean shutdown");
        }

        #[tokio::test]
        async fn a_shell_whose_front_end_stopped_runs_commands_for_another() {
            let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let mut first = started(&mut runtime).await;
            let mut second = started(&mut runtime).await;
            let pids = first.run_two().await;
            first.front_end.stop().await.expect("the front end stops");
            gone(pids).await;

            // The shell lets go of the command as it hears of it, which can
            // be just after the command is gone. Until then it is busy.
            loop {
                let run = RunCommand::new("echo hello", &second.front_end);
                first.shell.send(run).await;
                match second.end().await {
                    (Ending::Busy, _) => tokio::task::yield_now().await,
                    (ending, note) => {
                        assert_eq!(ending, Ending::Exited(Some(0)));
                        assert!(note.contains("\nhello\n"), "{note}");
                        break;
                    }
                }
            }
            runtime.shutdown_all().await.expect("a clean shutdown");
        }
    }
}
