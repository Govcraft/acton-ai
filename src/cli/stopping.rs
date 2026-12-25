//! Ending the program on a signal without leaving commands behind.
//!
//! A command the model started runs in a process group of its own, so the
//! terminal's signals do not reach it. A program that a signal simply ended
//! would leave it running. Here the signal ends the program the ordinary
//! way instead: the runtime is shut down, which drops what its tasks were
//! waiting for, and with it every command.

use super::Cli;
#[cfg(unix)]
use super::{output::OutputWriter, Commands};
use std::time::Duration;

/// How long shutting the runtime down may take.
///
/// Tasks end at once. What can take longer is a thread blocked on something
/// that cannot be interrupted, such as a read from the terminal.
const SHUTDOWN_LIMIT: Duration = Duration::from_millis(500);

/// Runs the command line and returns the exit code: the command's own, or
/// 128 plus the signal's number if one ended it first.
pub async fn run(cli: Cli) -> i32 {
    #[cfg(unix)]
    {
        let signal = ending_signal(&cli.command, OutputWriter::stdin_is_tty());
        if let Some(ended) = listen(signal) {
            return tokio::select! {
                code = super::run(cli) => code,
                Ok(code) = ended => code,
            };
        }
    }
    super::run(cli).await
}

/// Shuts the runtime down, which stops the commands its tasks still run.
pub fn shut_down(runtime: tokio::runtime::Runtime) {
    runtime.shutdown_timeout(SHUTDOWN_LIMIT);
}

/// The signal that ends this command.
///
/// Ctrl+C, except in the interactive chat: there it stops the turn, and
/// closing the terminal ends the chat. `SIGTERM` is not here because the
/// runtime answers it by finishing the turns it has.
#[cfg(unix)]
fn ending_signal(command: &Commands, stdin_is_tty: bool) -> tokio::signal::unix::SignalKind {
    use tokio::signal::unix::SignalKind;

    match command {
        Commands::Chat(args) if args.message.is_none() && stdin_is_tty => SignalKind::hangup(),
        _ => SignalKind::interrupt(),
    }
}

/// Resolves to the exit code when `signal` arrives, or `None` if it cannot
/// be listened for and keeps its default effect.
#[cfg(unix)]
fn listen(signal: tokio::signal::unix::SignalKind) -> Option<tokio::task::JoinHandle<i32>> {
    let mut signals = tokio::signal::unix::signal(signal).ok()?;
    let code = 128 + signal.as_raw_value();
    // A task of its own, because the command may be blocking the main one,
    // for example while it reads its input.
    Some(tokio::spawn(async move {
        if signals.recv().await.is_none() {
            return std::future::pending().await;
        }
        std::thread::spawn(move || {
            std::thread::sleep(2 * SHUTDOWN_LIMIT);
            std::process::exit(code);
        });
        code
    }))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use clap::Parser;
    use tokio::signal::unix::SignalKind;

    fn signal_for(line: &[&str], stdin_is_tty: bool) -> SignalKind {
        let cli = Cli::try_parse_from(line).expect("the command line parses");
        ending_signal(&cli.command, stdin_is_tty)
    }

    #[test]
    fn ctrl_c_ends_every_command_but_the_interactive_chat() {
        let interrupt = SignalKind::interrupt();
        assert_eq!(signal_for(&["acton-ai", "run-job", "x"], true), interrupt);
        assert_eq!(
            signal_for(&["acton-ai", "chat", "--message", "hi"], true),
            interrupt
        );
        assert_eq!(signal_for(&["acton-ai", "chat"], false), interrupt);
        assert_eq!(
            signal_for(&["acton-ai", "chat"], true),
            SignalKind::hangup()
        );
    }
}
