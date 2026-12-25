//! Ending the program on a signal without leaving commands behind.
//!
//! A command the model started runs in a process group of its own, so the
//! terminal's signals do not reach it. A program that a signal simply ended
//! would leave it running. Here the signal lets the program end the ordinary
//! way instead, through [`stop_commands`].

use super::Cli;
#[cfg(unix)]
use super::{output::OutputWriter, Commands};
#[cfg(unix)]
use std::time::Duration;
#[cfg(unix)]
use tokio::signal::unix::SignalKind;

/// How long the program may take to end after a signal. It ends at once
/// unless the main thread is blocked, for example reading its input.
#[cfg(unix)]
const GRACE: Duration = Duration::from_secs(1);

/// Runs the command line and returns the exit code: the command's own, or
/// 128 plus the signal's number if one ended it first. A signal the program
/// was started to ignore, as `nohup` does with a hangup, stays ignored.
pub async fn run(cli: Cli) -> i32 {
    #[cfg(unix)]
    {
        let signals = ending_signals(&cli.command, OutputWriter::stdin_is_tty());
        let (ended, mut end) = tokio::sync::mpsc::channel(1);
        for signal in signals.iter().filter(|signal| !ignored::at_start(**signal)) {
            listen(*signal, ended.clone());
        }
        drop(ended);
        let mut command = super::on_heap(|| super::run(cli));
        tokio::select! {
            code = &mut command => code,
            Some(code) = end.recv() => code,
        }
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

/// The signals that end this command.
///
/// Ctrl+C and closing the terminal, except that in the interactive chat
/// Ctrl+C stops the turn. `SIGTERM` is not here because the runtime answers
/// it by finishing the turns it has.
#[cfg(unix)]
fn ending_signals(command: &Commands, stdin_is_tty: bool) -> &'static [SignalKind] {
    const HANGUP: SignalKind = SignalKind::hangup();
    const INTERRUPT: SignalKind = SignalKind::interrupt();

    match command {
        Commands::Chat(args) if args.message.is_none() && stdin_is_tty => &[HANGUP],
        _ => &[INTERRUPT, HANGUP],
    }
}

/// Sends the exit code to `ended` when `signal` arrives. A signal that
/// cannot be listened for keeps its default effect.
#[cfg(unix)]
fn listen(signal: SignalKind, ended: tokio::sync::mpsc::Sender<i32>) {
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
        std::thread::spawn(move || {
            std::thread::sleep(GRACE);
            stop_commands();
            std::process::exit(code);
        });
        let _ = ended.send(code).await;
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

    fn signals_for(line: &[&str], stdin_is_tty: bool) -> &'static [SignalKind] {
        let cli = Cli::try_parse_from(line).expect("the command line parses");
        ending_signals(&cli.command, stdin_is_tty)
    }

    #[test]
    fn ctrl_c_ends_every_command_but_the_interactive_chat_and_a_hangup_ends_all() {
        let both = [SignalKind::interrupt(), SignalKind::hangup()];
        assert_eq!(signals_for(&["acton-ai", "run-job", "x"], true), both);
        assert_eq!(
            signals_for(&["acton-ai", "chat", "--message", "hi"], true),
            both
        );
        assert_eq!(signals_for(&["acton-ai", "chat"], false), both);
        assert_eq!(
            signals_for(&["acton-ai", "chat"], true),
            [SignalKind::hangup()]
        );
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
