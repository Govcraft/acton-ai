//! Ending the program on a signal without leaving commands behind.
//!
//! A command the model started runs in a process group of its own, so the
//! terminal's signals do not reach it. A program that a signal simply ended
//! would leave it running. Here the signal lets the program end the ordinary
//! way instead, through [`stop_commands`].

use super::error::{CliError, CliErrorKind};
use super::Cli;
#[cfg(unix)]
use super::{output::OutputWriter, Commands};
#[cfg(unix)]
use crate::ending::{EndSignal, EndSignals};
use crate::error::ActonAIError;
use acton_reactive::prelude::runtime::sync::CancellationToken;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// How long the program may take to end after a signal. It ends at once
/// unless the main thread is blocked, for example reading its input.
#[cfg(unix)]
const GRACE: Duration = Duration::from_secs(1);

/// How long a chat may take to save the answer so far, and
/// let go of the chat, once a signal ends it.
pub(crate) const CHAT_SAVES_WITHIN: Duration = Duration::from_secs(4);

/// How long the program may take to end after a signal in a chat, or while
/// a message is answered. The [chat is closed](CHAT_SAVES_WITHIN) first.
#[cfg(unix)]
const CHAT_GRACE: Duration = Duration::from_secs(5);

/// How long a job's run or an evaluation may take to end after a signal: a
/// tool that is slow to let go has five seconds, and what the command keeps
/// is written after that. A second signal ends the program at once.
#[cfg(unix)]
const RUNS_GRACE: Duration = Duration::from_secs(8);

/// Runs the command line and returns the exit code: the command's own, or
/// 128 plus the signal's number if one ended it first. A signal the program
/// was started to ignore, as `nohup` does with a hangup, stays ignored.
pub async fn run(cli: Cli) -> i32 {
    #[cfg(unix)]
    {
        let is_chat = is_interactive_chat(&cli.command, OutputWriter::stdin_is_tty());
        let has_runs = match &cli.command {
            Commands::RunJob(_) | Commands::Eval(_) => true,
            Commands::Task(args) => args.runs(),
            Commands::Project(args) => args.runs(),
            _ => false,
        };
        let is_message = !is_chat && matches!(cli.command, Commands::Chat(_));
        let says_so = is_message && !cli.quiet && !cli.json;
        let (signals, grace) = match (is_chat, has_runs) {
            (true, _) => (ENDING_A_CHAT, CHAT_GRACE),
            (_, true) => (ENDING_A_COMMAND, RUNS_GRACE),
            _ => (ENDING_A_COMMAND, GRACE),
        };
        let (ended, mut end) = tokio::sync::mpsc::channel(1);
        listen(signals, grace, has_runs || is_message, ended);
        let mut command = super::on_heap(|| super::run(cli));
        let code = tokio::select! {
            code = &mut command => return end.try_recv().unwrap_or(code),
            Some(code) = end.recv() => code,
        };
        if is_chat || has_runs || ANSWERS.load(Ordering::Relaxed) {
            // It heard the signal too, and ends by itself once it has saved
            // what it keeps. One that takes too long is ended by `listen`.
            command.await;
        } else if says_so {
            eprintln!("Stopped before the message was sent.");
        }
        code
    }
    #[cfg(not(unix))]
    super::on_heap(|| super::run(cli)).await
}

/// Stops the commands that are still running, before the program exits.
///
/// A turn that was stopped has its commands stopped by the actors that run
/// them, on threads that exiting does not wait for.
pub fn stop_commands() {
    acton_sandbox::stop_all();
}

/// The signals that end a command: Ctrl+C, closing the terminal, and a
/// second `SIGTERM`. The runtime answers the first by finishing the turns it
/// has.
#[cfg(unix)]
const ENDING_A_COMMAND: &[EndSignal] = &[
    EndSignal::Interrupt,
    EndSignal::HangUp,
    EndSignal::TerminateAgain,
];

/// The signals that end the interactive chat, where Ctrl+C stops the turn.
/// A person may be long gone when the system asks it to end, so it does not
/// wait for them. Asked again, it still saves first.
#[cfg(unix)]
const ENDING_A_CHAT: &[EndSignal] = &[
    EndSignal::HangUp,
    EndSignal::Terminate,
    EndSignal::TerminateAgain,
];

#[cfg(unix)]
fn is_interactive_chat(command: &Commands, stdin_is_tty: bool) -> bool {
    let is_chat = match command {
        Commands::Chat(args) => args.message.is_none(),
        Commands::Task(args) => args.opens_a_chat(),
        Commands::Project(args) => args.opens_a_chat(),
        _ => false,
    };
    is_chat && stdin_is_tty
}

/// Comes back once the interactive chat is to end because of a signal. A
/// signal the program was started to ignore stays ignored.
///
/// It listens from the call on, not from the first poll. Call it where Tokio
/// runs. An actor's task can wait for what it gives back, but cannot call it.
pub(crate) fn chat_is_ended() -> impl std::future::Future<Output = ()> + Send + 'static {
    #[cfg(unix)]
    {
        let mut signals = EndSignals::listen(ENDING_A_CHAT);
        async move {
            signals.next().await;
        }
    }
    #[cfg(not(unix))]
    std::future::pending()
}

/// A signal that ends a command that has runs of a job, for the command to
/// stop them and keep what they came to.
pub(crate) struct RunsEnded {
    /// Is cancelled once the signal is there.
    pub(crate) token: CancellationToken,
    /// The exit code the signal gives, known before the token is cancelled.
    code: Arc<OnceLock<i32>>,
}

impl RunsEnded {
    /// The error of a run that was stopped: the signal's, when one did it.
    pub(crate) fn error(&self) -> CliError {
        self.code.get().map_or_else(
            || ActonAIError::turn_cancelled().into(),
            |code| CliError {
                kind: CliErrorKind::Interrupted { code: *code },
            },
        )
    }
}

/// Listens from the call on for a signal that ends the runs of a job. Call
/// it where Tokio runs.
pub(crate) fn runs_end() -> RunsEnded {
    let ended = RunsEnded {
        token: CancellationToken::new(),
        code: Arc::default(),
    };
    #[cfg(unix)]
    {
        let (mut signals, token) = (EndSignals::listen(ENDING_A_COMMAND), ended.token.clone());
        let code = ended.code.clone();
        // Until the program ends: the command looks at the token between
        // its steps, and nothing would ask the signal itself then.
        tokio::spawn(async move {
            let _ = code.set(signals.next().await.exit_code());
            token.cancel();
        });
    }
    ended
}

/// Whether a message is being answered whose answer is kept as far as it got.
static ANSWERS: AtomicBool = AtomicBool::new(false);

/// Listens from the call on for a signal that ends a message's answer. The
/// program then waits for the command, which keeps what there is of it.
pub(crate) fn answer_ends() -> RunsEnded {
    let ended = runs_end();
    // After it listens: a command that is waited for has heard the signal.
    ANSWERS.store(true, Ordering::Relaxed);
    ended
}

/// Is cancelled once a signal ends the runs, as [`runs_end`] says it.
pub(crate) fn runs_are_ended() -> CancellationToken {
    runs_end().token
}

/// What `work` comes to, or `None` when `ended` was cancelled first. The
/// work is let go of then.
pub(crate) async fn unless<T>(
    ended: &CancellationToken,
    work: impl std::future::Future<Output = T>,
) -> Option<T> {
    tokio::select! {
        biased;
        () = ended.cancelled() => None,
        done = work => Some(done),
    }
}

/// Sends the exit code to `ended` when one of `signals` arrives, and ends the
/// program `grace` later, or as soon as one arrives `again` where that is
/// asked for. A signal that cannot be listened for keeps its default effect.
#[cfg(unix)]
fn listen(
    signals: &[EndSignal],
    grace: Duration,
    again: bool,
    ended: tokio::sync::mpsc::Sender<i32>,
) {
    let mut signals = EndSignals::listen(signals);
    // A task of its own, because the command may be blocking the main one,
    // for example while it reads its input.
    tokio::spawn(async move {
        let code = signals.next().await.exit_code();
        let end_now = move || {
            stop_commands();
            std::process::exit(code);
        };
        std::thread::spawn(move || {
            std::thread::sleep(grace);
            // An answer that is being kept has as long as a chat has.
            if ANSWERS.load(Ordering::Relaxed) {
                std::thread::sleep(CHAT_GRACE.saturating_sub(grace));
            }
            end_now();
        });
        let _ = ended.send(code).await;
        // It goes on listening either way: a second SIGTERM that nobody
        // listens for ends the program in the middle of its saving.
        loop {
            signals.next().await;
            if again {
                end_now();
            }
        }
    });
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn only_a_chat_with_a_person_at_the_terminal_is_interactive() {
        let is_chat = |line: &[&str], stdin_is_tty| {
            let cli = Cli::try_parse_from(line).expect("the command line parses");
            is_interactive_chat(&cli.command, stdin_is_tty)
        };
        assert!(is_chat(&["acton-ai", "chat"], true));
        assert!(!is_chat(&["acton-ai", "chat"], false));
        assert!(!is_chat(&["acton-ai", "chat", "--message", "hi"], true));
        assert!(!is_chat(&["acton-ai", "run-job", "x"], true));
    }
}
