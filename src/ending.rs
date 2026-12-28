//! The signals that end a program, for one that has something to save first.
//!
//! A terminal that is closed, a system that shuts down and Ctrl+C all end a
//! program with a signal. One that has a chat open listens for them, saves,
//! and ends itself with [`EndSignal::exit_code`].
//!
//! A program can be started to ignore some of them. `nohup` does that with a
//! hangup, so that the program outlives its terminal, and a script's `&` does
//! it with Ctrl+C. Listening for such a signal would undo that, so
//! [`EndSignals`] leaves it ignored.
//!
//! ```no_run
//! use acton_ai::ending::{EndSignal, EndSignals};
//!
//! # async fn save_all() {}
//! # async fn example() {
//! let mut signals = EndSignals::listen(&[EndSignal::HangUp, EndSignal::Terminate]);
//! let signal = signals.next().await;
//! save_all().await;
//! std::process::exit(signal.exit_code());
//! # }
//! ```

/// A signal that ends a program unless it does something else with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EndSignal {
    /// Ctrl+C at a terminal: `SIGINT`. The only one there is on Windows.
    Interrupt,
    /// The terminal was closed: `SIGHUP`.
    HangUp,
    /// The system or another program asks it to end: `SIGTERM`.
    Terminate,
}

impl EndSignal {
    /// The number the signal has on Unix.
    const fn number(self) -> i32 {
        match self {
            Self::HangUp => 1,
            Self::Interrupt => 2,
            Self::Terminate => 15,
        }
    }

    /// The code a program exits with when this signal ended it: 128 and the
    /// signal's number, as a shell reports it.
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        128 + self.number()
    }
}

/// The signals a program listens for, from [`listen`](Self::listen) on.
#[derive(Debug)]
pub struct EndSignals {
    heard: Vec<(EndSignal, system::Listener)>,
}

impl EndSignals {
    /// Listens for `signals` from this call on, not from the first
    /// [`next`](Self::next).
    ///
    /// One that the program was started to ignore stays ignored. One that
    /// the system does not know, or does not let the program listen for,
    /// keeps its usual effect.
    ///
    /// Call it before anything else in the program listens for the same
    /// signals: that alone ends their being ignored. On a Unix system other
    /// than Linux it starts a shell for each signal, for a moment, to learn
    /// what is ignored.
    ///
    /// # Panics
    ///
    /// Outside a Tokio runtime.
    #[must_use]
    pub fn listen(signals: &[EndSignal]) -> Self {
        let listening = |signal: &EndSignal| Some((*signal, system::listen(*signal)?));
        Self {
            heard: signals.iter().filter_map(listening).collect(),
        }
    }

    /// Waits for the next of the signals. It never ends when there is none
    /// to listen for.
    ///
    /// Letting go of it before it ends loses no signal.
    pub async fn next(&mut self) -> EndSignal {
        std::future::poll_fn(|cx| {
            let mut heard = self.heard.iter_mut();
            heard
                .find_map(|(signal, listener)| listener.poll(cx).then_some(*signal))
                .map_or(std::task::Poll::Pending, std::task::Poll::Ready)
        })
        .await
    }
}

#[cfg(unix)]
mod system {
    use super::EndSignal;
    use std::task::{Context, Poll};
    use tokio::signal::unix::{signal, Signal, SignalKind};

    #[derive(Debug)]
    pub(super) struct Listener(Signal);

    impl Listener {
        pub(super) fn poll(&mut self, cx: &mut Context<'_>) -> bool {
            matches!(self.0.poll_recv(cx), Poll::Ready(Some(())))
        }
    }

    pub(super) fn listen(wanted: EndSignal) -> Option<Listener> {
        if is_ignored(wanted) {
            return None;
        }
        match signal(SignalKind::from_raw(wanted.number())) {
            Ok(signal) => Some(Listener(signal)),
            Err(error) => {
                tracing::warn!(signal = ?wanted, %error, "Cannot listen for a signal");
                None
            }
        }
    }

    /// Whether the program was started to ignore it. Only meaningful before
    /// anything listens for it, because listening replaces how it is handled.
    #[cfg(target_os = "linux")]
    fn is_ignored(signal: EndSignal) -> bool {
        std::fs::read_to_string("/proc/self/status").is_ok_and(|status| in_status(&status, signal))
    }

    /// Reads the mask of ignored signals, in which signal 1 is the lowest bit.
    #[cfg(target_os = "linux")]
    pub(super) fn in_status(status: &str, signal: EndSignal) -> bool {
        status
            .lines()
            .find_map(|line| line.strip_prefix("SigIgn:"))
            .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
            .is_some_and(|mask| mask >> (signal.number() - 1) & 1 == 1)
    }

    /// Whether the program was started to ignore it. A program inherits which
    /// signals are, so a shell that sends itself this one lives on only if it
    /// is.
    #[cfg(not(target_os = "linux"))]
    fn is_ignored(signal: EndSignal) -> bool {
        std::process::Command::new("/bin/sh")
            .args(["-c", &format!("kill -{} $$", signal.number())])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
}

/// Here only Ctrl+C in a console is known.
#[cfg(windows)]
mod system {
    use super::EndSignal;
    use std::task::{Context, Poll};

    #[derive(Debug)]
    pub(super) struct Listener(tokio::signal::windows::CtrlC);

    impl Listener {
        pub(super) fn poll(&mut self, cx: &mut Context<'_>) -> bool {
            matches!(self.0.poll_recv(cx), Poll::Ready(Some(())))
        }
    }

    pub(super) fn listen(wanted: EndSignal) -> Option<Listener> {
        let is_known = wanted == EndSignal::Interrupt;
        is_known
            .then(|| tokio::signal::windows::ctrl_c().ok().map(Listener))
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_ended_by_a_signal_says_which() {
        assert_eq!(EndSignal::HangUp.exit_code(), 129);
        assert_eq!(EndSignal::Interrupt.exit_code(), 130);
        assert_eq!(EndSignal::Terminate.exit_code(), 143);
    }

    #[cfg(unix)]
    #[test]
    fn the_numbers_are_the_systems() {
        use tokio::signal::unix::SignalKind;
        for (signal, kind) in [
            (EndSignal::HangUp, SignalKind::hangup()),
            (EndSignal::Interrupt, SignalKind::interrupt()),
            (EndSignal::Terminate, SignalKind::terminate()),
        ] {
            assert_eq!(signal.number(), kind.as_raw_value());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_signal_that_came_before_somebody_asked_is_still_heard() {
        let mut signals = EndSignals::listen(&[EndSignal::Terminate, EndSignal::HangUp]);
        let sent = tokio::process::Command::new("/bin/sh")
            .args(["-c", &format!("kill -HUP {}", std::process::id())])
            .status()
            .await;
        assert!(sent.is_ok_and(|status| status.success()));
        assert_eq!(signals.next().await, EndSignal::HangUp);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_ignored_signal_is_read_from_the_mask() {
        let status = "Name:\tacton-ai\nSigBlk:\t0000000000000002\nSigIgn:\t0000000000001001\n";
        assert!(system::in_status(status, EndSignal::HangUp));
        assert!(!system::in_status(status, EndSignal::Interrupt));
        assert!(!system::in_status("Name:\tacton-ai\n", EndSignal::HangUp));
    }
}
