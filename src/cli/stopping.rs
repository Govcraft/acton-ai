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
use crate::error::ActonAIError;
use acton_reactive::prelude::runtime::sync::CancellationToken;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
#[cfg(unix)]
use tokio::signal::unix::SignalKind;

/// How long the program may take to end after a signal. It ends at once
/// unless the main thread is blocked, for example reading its input.
#[cfg(unix)]
const GRACE: Duration = Duration::from_secs(1);

/// How long the interactive chat may take to save the answer so far, and
/// let go of the chat, once a signal ends it.
pub(crate) const CHAT_SAVES_WITHIN: Duration = Duration::from_secs(4);

/// How long the program may take to end after a signal in the interactive
/// chat, which [closes the chat](CHAT_SAVES_WITHIN) first.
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
        let has_runs = matches!(cli.command, Commands::RunJob(_) | Commands::Eval(_));
        let (signals, grace) = match (is_chat, has_runs) {
            (true, _) => (ENDING_A_CHAT, CHAT_GRACE),
            (_, true) => (ENDING_A_COMMAND, RUNS_GRACE),
            _ => (ENDING_A_COMMAND, GRACE),
        };
        let (ended, mut end) = tokio::sync::mpsc::channel(1);
        for signal in signals.iter().filter(|signal| !ignored::at_start(**signal)) {
            listen(*signal, grace, has_runs, ended.clone());
        }
        drop(ended);
        let mut command = super::on_heap(|| super::run(cli));
        let code = tokio::select! {
            code = &mut command => return end.try_recv().unwrap_or(code),
            Some(code) = end.recv() => code,
        };
        if is_chat || has_runs {
            // It heard the signal too, and ends by itself once it has saved
            // what it keeps. One that takes too long is ended by `listen`.
            command.await;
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

/// The signals that end a command: Ctrl+C and closing the terminal.
/// `SIGTERM` is not here because the runtime answers it by finishing the
/// turns it has.
#[cfg(unix)]
const ENDING_A_COMMAND: &[SignalKind] = &[SignalKind::interrupt(), SignalKind::hangup()];

/// The signals that end the interactive chat, where Ctrl+C stops the turn.
/// A person may be long gone when the system asks it to end, so it does not
/// wait for them.
#[cfg(unix)]
const ENDING_A_CHAT: &[SignalKind] = &[SignalKind::hangup(), SignalKind::terminate()];

#[cfg(unix)]
fn is_interactive_chat(command: &Commands, stdin_is_tty: bool) -> bool {
    matches!(command, Commands::Chat(args) if args.message.is_none() && stdin_is_tty)
}

/// Comes back once the interactive chat is to end because of a signal. A
/// signal the program was started to ignore stays ignored.
///
/// It listens from the call on, not from the first poll. Call it where Tokio
/// runs. An actor's task can wait for what it gives back, but cannot call it.
pub(crate) fn chat_is_ended() -> impl std::future::Future<Output = ()> + Send + 'static {
    #[cfg(unix)]
    return futures::FutureExt::map(heard(ENDING_A_CHAT), drop);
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
        let (signal, token) = (heard(ENDING_A_COMMAND), ended.token.clone());
        let code = ended.code.clone();
        // Until the program ends: the command looks at the token between
        // its steps, and nothing would ask the signal itself then.
        tokio::spawn(async move {
            let _ = code.set(128 + signal.await.as_raw_value());
            token.cancel();
        });
    }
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

/// The first of `signals` that arrives, listening from the call on.
#[cfg(unix)]
fn heard(signals: &[SignalKind]) -> impl std::future::Future<Output = SignalKind> + Send + 'static {
    let mut heard: futures::stream::FuturesUnordered<_> = signals
        .iter()
        .filter(|signal| !ignored::at_start(**signal))
        .filter_map(|signal| Some((*signal, tokio::signal::unix::signal(*signal).ok()?)))
        .map(|(kind, mut signals)| async move { signals.recv().await.map(|()| kind) })
        .collect();
    async move {
        while let Some(heard) = futures::StreamExt::next(&mut heard).await {
            if let Some(kind) = heard {
                return kind;
            }
        }
        std::future::pending().await
    }
}

/// Sends the exit code to `ended` when `signal` arrives, and ends the
/// program `grace` later, or as soon as it arrives `again` where that is
/// asked for. A signal that cannot be listened for keeps its default effect.
#[cfg(unix)]
fn listen(signal: SignalKind, grace: Duration, again: bool, ended: tokio::sync::mpsc::Sender<i32>) {
    let Ok(mut signals) = tokio::signal::unix::signal(signal) else {
        return;
    };
    let code = 128 + signal.as_raw_value();
    // A task of its own, because the command may be blocking the main one,
    // for example while it reads its input.
    tokio::spawn(async move {
        if signals.recv().await.is_none() {
            return;
        }
        let end_now = move || {
            stop_commands();
            std::process::exit(code);
        };
        std::thread::spawn(move || {
            std::thread::sleep(grace);
            end_now();
        });
        let _ = ended.send(code).await;
        if again && signals.recv().await.is_some() {
            end_now();
        }
    });
}

/// Which signals the program was started to ignore.
///
/// `nohup` starts a program with `SIGHUP` ignored so that it outlives its
/// terminal, and a script's `&` does the same with `SIGINT`. Listening for
/// such a signal would undo that.
#[cfg(unix)]
mod ignored {
    use super::SignalKind;

    /// Whether `signal` is ignored. Only meaningful before anything listens
    /// for it, because listening replaces how it is handled.
    #[cfg(target_os = "linux")]
    pub(super) fn at_start(signal: SignalKind) -> bool {
        std::fs::read_to_string("/proc/self/status").is_ok_and(|status| in_status(&status, signal))
    }

    /// Reads the mask of ignored signals, in which signal 1 is the lowest bit.
    #[cfg(target_os = "linux")]
    pub(super) fn in_status(status: &str, signal: SignalKind) -> bool {
        status
            .lines()
            .find_map(|line| line.strip_prefix("SigIgn:"))
            .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
            .is_some_and(|mask| mask >> (signal.as_raw_value() - 1) & 1 == 1)
    }

    /// Whether `signal` is ignored. A program inherits which signals are, so
    /// a shell that sends itself this one lives on only if it is.
    #[cfg(not(target_os = "linux"))]
    pub(super) fn at_start(signal: SignalKind) -> bool {
        std::process::Command::new("/bin/sh")
            .args(["-c", &format!("kill -{} $$", signal.as_raw_value())])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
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

    #[cfg(target_os = "linux")]
    #[test]
    fn an_ignored_signal_is_read_from_the_mask() {
        let status = "Name:\tacton-ai\nSigBlk:\t0000000000000002\nSigIgn:\t0000000000001001\n";
        assert!(ignored::in_status(status, SignalKind::hangup()));
        assert!(!ignored::in_status(status, SignalKind::interrupt()));
        assert!(!ignored::in_status(
            "Name:\tacton-ai\n",
            SignalKind::hangup()
        ));
    }
}
