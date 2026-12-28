//! The task that reads the terminal and tells the screen what the person
//! does.

use std::time::{Duration, Instant};

use acton_reactive::prelude::*;
use crossterm::event::{Event, EventStream};
use futures::StreamExt;
use tokio::sync::{mpsc, watch};

use super::live::{Input, TerminalLost};

#[cfg(all(unix, feature = "pictures"))]
use answers::Late;
#[cfg(not(all(unix, feature = "pictures")))]
use nothing::Late;

/// The most events sent to the screen as one change.
const INPUT_BATCH: usize = 4096;

/// Turns what the terminal reports into messages for the screen, until the
/// chat is over or the terminal is gone.
/// `wanted` says what else is to be done with the terminal. A front end that
/// wants nothing drops the other end.
pub(super) fn read_terminal(
    screen: &ActorHandle,
    closed: watch::Receiver<()>,
    wanted: mpsc::UnboundedReceiver<Wanted>,
) {
    let handle = screen.clone();
    screen.tracker().spawn(async move {
        let mut terminal = EventStream::new();
        let mut reads = Reads {
            closed,
            wanted,
            late: Late::default(),
            picture: false,
        };
        loop {
            let first = tokio::select! {
                _ = reads.closed.changed() => break,
                Some(what) = reads.wanted.recv() => {
                    // The stream has a thread that waits on the terminal.
                    drop(terminal);
                    let Some(back) = reads.does(what, &handle).await else {
                        break;
                    };
                    reads = back;
                    terminal = EventStream::new();
                    continue;
                }
                event = terminal.next() => event,
            };
            let Some(Ok(first)) = first else {
                handle.send(TerminalLost).await;
                break;
            };
            // Everything already waiting goes with it, each stamped as it
            // is read: when a key arrived is what decides whether it
            // answers a question. The rest is taken with the calls that
            // do not wait. Polling the stream for it instead would leave
            // the stream holding a waker that wakes nobody.
            let mut events = vec![(first, Instant::now())];
            let mut lost = false;
            while events.len() < INPUT_BATCH
                && matches!(crossterm::event::poll(Duration::ZERO), Ok(true))
            {
                match crossterm::event::read() {
                    Ok(event) => events.push((event, Instant::now())),
                    Err(_) => {
                        lost = true;
                        break;
                    }
                }
            }
            // Nothing is waiting on the terminal's reader here, so the
            // terminal can be asked a question and its answer read.
            let begun = reads.late.take_out(&mut events);
            let resized = events
                .iter()
                .any(|(event, _)| matches!(event, Event::Resize(..)));
            let cursor_row = if resized && !lost && begun.is_none() {
                crossterm::cursor::position().ok().map(|(_, row)| row)
            } else {
                None
            };
            handle.send(Input { events, cursor_row }).await;
            if lost {
                handle.send(TerminalLost).await;
                break;
            }
            if let Some(begun) = begun {
                let Some(back) = reads.drops(begun, &handle).await else {
                    break;
                };
                reads = back;
            }
        }
    });
}

/// What the task that reads the terminal is asked to do.
#[cfg_attr(not(all(unix, feature = "pictures")), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(super) enum Wanted {
    /// Ask the terminal for the copied picture.
    Picture,
    /// Throw away what was typed up to now, and say so with
    /// this number. A picture that is on its way is not cut by that.
    Fresh(u64),
}

/// What the task that reads the terminal has at hand.
#[cfg_attr(not(all(unix, feature = "pictures")), allow(dead_code))]
struct Reads {
    closed: watch::Receiver<()>,
    wanted: mpsc::UnboundedReceiver<Wanted>,
    late: Late,
    /// Whether a picture was asked for while something else was done.
    picture: bool,
}

/// What the terminal answers when it is asked for a picture.
#[cfg(all(unix, feature = "pictures"))]
mod answers {
    use super::*;
    use crate::cli::chat_ui::clipboard::{handed_over, CopiedRead, NoPicture};
    use crate::cli::chat_ui::live::{ToTerminal, TypedIsFresh};
    pub(super) use crate::cli::chat_ui::terminal_clipboard::Late;
    use crate::cli::chat_ui::terminal_clipboard::{bytes_of, listen, Asked, Heard, Terminal, Told};
    use acton_reactive::runtime;

    /// How long the library for the keys has to let go of the terminal.
    const LETS_GO: Duration = Duration::from_millis(50);

    impl Reads {
        /// Does what is wanted, and tells the screen what came of it and
        /// what the person did meanwhile. `None` when there is no more to
        /// read.
        pub(super) async fn does(self, what: Wanted, screen: &ActorHandle) -> Option<Self> {
            let reads = match what {
                Wanted::Picture => {
                    let asked = Some(Asked::new());
                    self.listens(screen, asked, None, Vec::new()).await?
                }
                Wanted::Fresh(which) => {
                    let fresh = Some(which);
                    self.listens(screen, None, fresh, Vec::new()).await?
                }
            };
            reads.asks_what_waits(screen).await
        }

        /// Throws away an answer that nobody waits for any more, of which
        /// `begun` has come.
        pub(super) async fn drops(self, begun: Vec<u8>, screen: &ActorHandle) -> Option<Self> {
            let reads = self.listens(screen, None, None, begun).await?;
            reads.asks_what_waits(screen).await
        }

        async fn asks_what_waits(mut self, screen: &ActorHandle) -> Option<Self> {
            while std::mem::take(&mut self.picture) {
                let asked = Some(Asked::new());
                self = self.listens(screen, asked, None, Vec::new()).await?;
            }
            Some(self)
        }

        fn told(&mut self) -> Told {
            if self.closed.has_changed().is_err() {
                return Told::Closed;
            }
            match self.wanted.try_recv() {
                Ok(Wanted::Fresh(which)) => Told::Fresh(which),
                Ok(Wanted::Picture) => {
                    self.picture = true;
                    Told::Nothing
                }
                Err(_) => Told::Nothing,
            }
        }

        async fn listens(
            mut self,
            screen: &ActorHandle,
            asked: Option<Asked>,
            mut fresh: Option<u64>,
            mut begun: Vec<u8>,
        ) -> Option<Self> {
            let (hears, mut heard) = mpsc::unbounded_channel();
            let reading = runtime::task::spawn_blocking(move || {
                let hear = |what| {
                    // The other end goes away only with the chat.
                    let _ = hears.send(what);
                };
                let mut events = Vec::new();
                while matches!(crossterm::event::poll(LETS_GO), Ok(true)) {
                    events.extend(crossterm::event::read().ok());
                }
                // More of a late answer may be among them.
                if self.late.is_expected() {
                    begun.extend(events.iter().flat_map(bytes_of));
                } else if !events.is_empty() {
                    hear(Heard::Events(events));
                }
                let mut late = std::mem::take(&mut self.late);
                match Terminal::open() {
                    Ok(terminal) => listen(
                        asked,
                        &begun,
                        &mut late,
                        |within| terminal.read(within),
                        || fresh.take().map_or_else(|| self.told(), Told::Fresh),
                        hear,
                    ),
                    Err(_) => {
                        if asked.is_some() {
                            hear(Heard::Over(Err(NoPicture::NoClipboard)));
                        }
                        hear(Heard::Lost);
                    }
                }
                self.late = late;
                self
            });
            let mut lost = false;
            while let Some(what) = heard.recv().await {
                match what {
                    Heard::Events(events) => {
                        let now = Instant::now();
                        let input = Input {
                            events: events.into_iter().map(|event| (event, now)).collect(),
                            cursor_row: None,
                        };
                        screen.send(input).await;
                    }
                    Heard::Ask(code) => screen.send(ToTerminal(code)).await,
                    Heard::Over(Ok(data)) => {
                        let read = runtime::task::spawn_blocking(move || handed_over(&data)).await;
                        let read = read.unwrap_or(Err(NoPicture::Unreadable));
                        screen.send(CopiedRead(read)).await;
                    }
                    Heard::Over(Err(why)) => screen.send(CopiedRead(Err(why))).await,
                    Heard::Fresh(which) => screen.send(TypedIsFresh(which)).await,
                    Heard::Lost => lost = true,
                }
            }
            let reads = reading.await.ok().filter(|_| !lost);
            if reads.is_none() {
                screen.send(TerminalLost).await;
            }
            reads
        }
    }
}

/// The same where the terminal is never asked.
#[cfg(not(all(unix, feature = "pictures")))]
mod nothing {
    use super::*;

    #[derive(Default)]
    pub(super) struct Late {}

    impl Late {
        pub(super) const fn take_out(
            &mut self,
            _events: &mut Vec<(Event, Instant)>,
        ) -> Option<Vec<u8>> {
            None
        }
    }

    impl Reads {
        pub(super) async fn does(self, _what: Wanted, _screen: &ActorHandle) -> Option<Self> {
            Some(self)
        }

        pub(super) async fn drops(self, _begun: Vec<u8>, _screen: &ActorHandle) -> Option<Self> {
            Some(self)
        }
    }
}
