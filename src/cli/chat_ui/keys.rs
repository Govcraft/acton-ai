//! What the person types, read with crossterm.
//!
//! crossterm has a stream of events of its own, and this is instead of it.
//! That stream reads the terminal in a thread that is only told to stop when
//! the stream is dropped. Nobody can tell when it has, and it may miss that
//! it was told and go on reading. Whoever reads the terminal next then gets
//! a part of what comes, and the thread the rest.
//!
//! [`Keys`] reads in a thread as well. That one reads when it is told to,
//! and answers when it is told to stop, after it has.

use std::io;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use acton_reactive::prelude::runtime::sync::CancellationToken;
use crossterm::event::Event;
use tokio::sync::{mpsc, oneshot};

/// The most events that are handed over at once.
const AT_ONCE: usize = 4096;

/// How long a thread that waits for a key takes at most to see that it is
/// told to stop.
const LOOKS_UP: Duration = Duration::from_millis(50);

/// How long the end of the reading is waited for. The library may not return
/// from a terminal that is gone, and leaving does not depend on it.
const ENDS_WITHIN: Duration = Duration::from_secs(2);

/// Where the keys come from.
pub(super) trait Source: Send + 'static {
    /// Whether there is an event to read, which may take `within` to come.
    fn has_more(&mut self, within: Duration) -> io::Result<bool>;

    /// Reads one. Only after [`has_more`](Self::has_more) has said so.
    fn read(&mut self) -> io::Result<Event>;
}

/// The terminal the program runs in.
struct TheTerminal;

impl Source for TheTerminal {
    fn has_more(&mut self, within: Duration) -> io::Result<bool> {
        crossterm::event::poll(within)
    }

    fn read(&mut self) -> io::Result<Event> {
        crossterm::event::read()
    }
}

/// What was typed.
#[derive(Debug, Default)]
pub(super) struct Typed {
    /// Each with when it was read. When a key arrived is what decides
    /// whether it answers a question.
    pub(super) events: Vec<(Event, Instant)>,
    /// Whether the terminal can't be read any more.
    pub(super) is_lost: bool,
}

impl Typed {
    fn lost() -> Self {
        Self {
            events: Vec::new(),
            is_lost: true,
        }
    }
}

/// Reads the keys, and nothing while it has let go of the terminal.
pub(super) struct Keys {
    /// Has the thread read once, until this is cancelled.
    begin: Sender<CancellationToken>,
    typed: mpsc::UnboundedReceiver<Typed>,
    /// Stops the thread. `None` while it does not read.
    reading: Option<CancellationToken>,
    /// Nothing is ever sent on it: it closes when the thread has ended.
    ended: Option<oneshot::Receiver<()>>,
}

impl Keys {
    pub(super) fn of_the_terminal() -> Self {
        Self::of(TheTerminal)
    }

    pub(super) fn of(source: impl Source) -> Self {
        let (begin, begun) = std::sync::mpsc::channel();
        let (hands_over, typed) = mpsc::unbounded_channel();
        // Not one of the runtime's threads: it would wait for this one when
        // it ends, and the library may not return from a terminal that is
        // gone.
        let thread = std::thread::Builder::new().name("keys".to_string());
        let (ends, ended) = oneshot::channel::<()>();
        let thread = thread.spawn(move || {
            let _ends = ends;
            reads(source, &begun, &hands_over);
        });
        if let Err(error) = thread {
            tracing::warn!(%error, "the keys can't be read");
        }
        Self {
            begin,
            typed,
            reading: None,
            ended: Some(ended),
        }
    }

    /// What is typed next. It can be given up at any time and asked again,
    /// and nothing is lost by that.
    pub(super) async fn next(&mut self) -> Typed {
        if self.reading.is_none() {
            let reading = CancellationToken::new();
            if self.begin.send(reading.clone()).is_err() {
                return Typed::lost();
            }
            self.reading = Some(reading);
        }
        let typed = self.typed.recv().await;
        self.reading = None;
        typed.unwrap_or_else(Typed::lost)
    }

    /// Stops reading. Once this returns, nothing here reads the terminal
    /// until [`next`](Self::next) is asked again, and what it gives is all
    /// that was read and not handed over. That takes a moment, or until the
    /// rest of a key comes that the library has the start of.
    pub(super) async fn let_go(&mut self) -> Typed {
        let mut typed = Typed::default();
        if let Some(reading) = &self.reading {
            reading.cancel();
            typed = self.next().await;
        }
        // The library may have read more than it has told of.
        while !typed.is_lost {
            let stopped = CancellationToken::new();
            stopped.cancel();
            if self.begin.send(stopped.clone()).is_err() {
                return Typed::lost();
            }
            self.reading = Some(stopped);
            let more = self.next().await;
            typed.is_lost = more.is_lost;
            if more.events.is_empty() {
                break;
            }
            typed.events.extend(more.events);
        }
        typed
    }
}

impl Keys {
    /// Ends the reading for good. Once this returns, nothing here takes what
    /// is typed from whoever reads the terminal next.
    pub(super) async fn end(mut self) {
        let ended = self.ended.take();
        drop(self);
        let Some(ended) = ended else { return };
        if tokio::time::timeout(ENDS_WITHIN, ended).await.is_err() {
            tracing::warn!("the terminal is still being read");
        }
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        // First, so that the thread knows that nobody would get what it reads.
        self.typed.close();
        if let Some(reading) = &self.reading {
            reading.cancel();
        }
    }
}

/// Reads whenever it is told to, until nobody is left who would.
fn reads(
    mut source: impl Source,
    begun: &Receiver<CancellationToken>,
    hands_over: &mpsc::UnboundedSender<Typed>,
) {
    while let Ok(stopped) = begun.recv() {
        let mut waits = Ok(false);
        while matches!(waits, Ok(false)) && !stopped.is_cancelled() {
            waits = source.has_more(LOOKS_UP);
        }
        // What nobody would get stays where it is, for whoever reads the
        // terminal after this.
        if hands_over.is_closed() {
            return;
        }
        let typed = match waits {
            Ok(_) => all_there_is(&mut source),
            Err(error) => {
                tracing::warn!(%error, "the keys can't be read any more");
                Typed::lost()
            }
        };
        let _ = hands_over.send(typed);
    }
}

/// Reads what is there already.
fn all_there_is(source: &mut impl Source) -> Typed {
    let mut typed = Typed::default();
    while typed.events.len() < AT_ONCE && matches!(source.has_more(Duration::ZERO), Ok(true)) {
        match source.read() {
            Ok(event) => typed.events.push((event, Instant::now())),
            Err(error) => {
                tracing::warn!(%error, "a key can't be read");
                typed.is_lost = true;
                break;
            }
        }
    }
    typed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use futures::FutureExt as _;
    use std::pin::pin;

    /// A terminal that says when it is waited for, and that ends the waiting
    /// when the test says so and with what the test says.
    struct Told {
        waits: mpsc::UnboundedSender<()>,
        comes: Receiver<Option<char>>,
        there: Vec<char>,
    }

    impl Source for Told {
        fn has_more(&mut self, within: Duration) -> io::Result<bool> {
            if !within.is_zero() {
                let _ = self.waits.send(());
                let came = self.comes.recv();
                self.there
                    .extend(came.map_err(|_| io::ErrorKind::UnexpectedEof)?);
            }
            Ok(!self.there.is_empty())
        }

        fn read(&mut self) -> io::Result<Event> {
            Ok(press(self.there.remove(0)))
        }
    }

    fn press(letter: char) -> Event {
        Event::Key(KeyEvent::new(KeyCode::Char(letter), KeyModifiers::NONE))
    }

    fn told() -> (Keys, mpsc::UnboundedReceiver<()>, Sender<Option<char>>) {
        let (waits, waited) = mpsc::unbounded_channel();
        let (come, comes) = std::sync::mpsc::channel();
        let there = Vec::new();
        let keys = Keys::of(Told {
            waits,
            comes,
            there,
        });
        (keys, waited, come)
    }

    fn events(typed: Typed) -> Vec<Event> {
        typed.events.into_iter().map(|(event, _)| event).collect()
    }

    #[tokio::test]
    async fn it_has_let_go_only_when_nothing_reads_any_more() {
        let (mut keys, mut waited, come) = told();
        assert!(keys.next().now_or_never().is_none());
        waited.recv().await.expect("the thread reads");
        {
            let mut lets_go = pin!(keys.let_go());
            for _ in 0..100 {
                tokio::task::yield_now().await;
                assert!(lets_go.as_mut().now_or_never().is_none(), "it reads still");
            }
            come.send(Some('y')).expect("the thread waits for it");
            assert_eq!(events(lets_go.await), [press('y')], "what it read last");
        }
        assert!(waited.try_recv().is_err(), "it has not read again");

        assert!(keys.next().now_or_never().is_none());
        waited.recv().await.expect("it reads when it is asked");
    }

    #[tokio::test]
    async fn no_key_is_lost_when_nobody_waits_for_it() {
        let (mut keys, mut waited, come) = told();
        assert!(keys.next().now_or_never().is_none());
        waited.recv().await.expect("the thread reads");
        come.send(Some('a')).expect("the thread waits for it");
        assert_eq!(events(keys.next().await), [press('a')]);
    }

    #[tokio::test]
    async fn it_has_ended_only_when_nothing_reads_any_more() {
        let (mut keys, mut waited, come) = told();
        assert!(keys.next().now_or_never().is_none());
        waited.recv().await.expect("the thread reads");
        let mut ends = pin!(keys.end());
        for _ in 0..100 {
            tokio::task::yield_now().await;
            assert!(ends.as_mut().now_or_never().is_none(), "it reads still");
        }
        come.send(None).expect("the thread waits for it");
        ends.await;
        assert!(waited.recv().await.is_none(), "the thread is gone");
    }

    #[tokio::test]
    async fn a_terminal_that_is_gone_is_said() {
        let (mut keys, _waited, come) = told();
        drop(come);
        assert!(keys.next().await.is_lost);
        assert!(keys.next().await.is_lost, "however often it is asked");
    }
}
