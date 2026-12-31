//! The task that reads the terminal and tells the screen what the person
//! does.
//!
//! Only one part of the program reads the terminal at any time. Mostly that
//! is [`Keys`]. For a picture the terminal is read here, and then `Keys` has
//! [let go](Keys::let_go) of it before.

use acton_reactive::prelude::*;
use crossterm::event::Event;
use tokio::sync::{mpsc, watch};

use super::keys::{Keys, Typed};
use super::live::{Input, TerminalLost};

#[cfg(all(unix, feature = "pictures"))]
use super::terminal_clipboard::{Late, Terminal};
#[cfg(not(all(unix, feature = "pictures")))]
use nothing::Late;

/// Turns what the terminal reports into messages for the screen, until the
/// chat is over or the terminal is gone.
/// `wanted` says what else is to be done with the terminal. A front end that
/// wants nothing drops the other end.
pub(super) fn read_terminal(
    screen: &ActorHandle,
    closed: watch::Receiver<()>,
    wanted: mpsc::UnboundedReceiver<Wanted>,
) {
    let reads = Reads {
        closed,
        wanted,
        late: Late::default(),
        picture: false,
        #[cfg(all(unix, feature = "pictures"))]
        open: Box::new(Terminal::open),
    };
    reads_with(Keys::of_the_terminal(), reads, screen);
}

fn reads_with(mut keys: Keys, mut reads: Reads, screen: &ActorHandle) {
    let handle = screen.clone();
    screen.tracker().spawn(async move {
        loop {
            let typed = tokio::select! {
                _ = reads.closed.changed() => break,
                Some(what) = reads.wanted.recv() => {
                    let typed = tokio::select! {
                        _ = reads.closed.changed() => break,
                        typed = keys.let_go() => typed,
                    };
                    let lost = typed.is_lost;
                    let does = if lost { None } else { reads.does(what, typed, &handle).await };
                    let Some(back) = does else {
                        if lost {
                            handle.send(TerminalLost).await;
                        }
                        break;
                    };
                    reads = back;
                    continue;
                }
                typed = keys.next() => typed,
            };
            let Typed {
                mut events,
                is_lost,
            } = typed;
            // Nothing is waiting on the terminal's reader here, so the
            // terminal can be asked a question and its answer read.
            let begun = reads.late.take_out(&mut events);
            let resized = events
                .iter()
                .any(|(event, _)| matches!(event, Event::Resize(..)));
            let cursor_row = if resized && !is_lost && begun.is_none() {
                crossterm::cursor::position().ok().map(|(_, row)| row)
            } else {
                None
            };
            handle.send(Input { events, cursor_row }).await;
            if is_lost {
                handle.send(TerminalLost).await;
                break;
            }
            if let Some(begun) = begun {
                // The library may hold more of the answer.
                let more = tokio::select! {
                    _ = reads.closed.changed() => break,
                    more = keys.let_go() => more,
                };
                if more.is_lost {
                    handle.send(TerminalLost).await;
                    break;
                }
                let Some(back) = reads.drops(begun, &more, &handle).await else {
                    break;
                };
                reads = back;
            }
        }
        // The screen's end waits for this task, so the next question on the
        // terminal gets all that is typed.
        keys.end().await;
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
    /// Opens the terminal, to read it past the library for the keys.
    #[cfg(all(unix, feature = "pictures"))]
    open: Box<dyn Fn() -> std::io::Result<Terminal> + Send>,
}

/// What the terminal answers when it is asked for a picture.
#[cfg(all(unix, feature = "pictures"))]
mod answers {
    use super::*;
    use crate::cli::chat_ui::clipboard::{handed_over, CopiedRead, NoPicture};
    use crate::cli::chat_ui::live::{ToTerminal, TypedIsFresh};
    use crate::cli::chat_ui::terminal_clipboard::{bytes_of, listen, Asked, Heard, Told};
    use acton_reactive::runtime;
    use std::time::Instant;

    impl Reads {
        /// Does what is wanted, and tells the screen what came of it and
        /// what the person did meanwhile. `typed` came before that. `None`
        /// when there is no more to read.
        pub(super) async fn does(
            self,
            what: Wanted,
            typed: Typed,
            screen: &ActorHandle,
        ) -> Option<Self> {
            // More of a late answer may be among it.
            let mut begun = Vec::new();
            if self.late.is_expected() {
                begun.extend(typed.events.iter().flat_map(|(event, _)| bytes_of(event)));
            } else if !typed.events.is_empty() {
                // Ahead of all that is said from here on. So what was typed
                // before a question is never taken for typed after it.
                let input = Input {
                    events: typed.events,
                    cursor_row: None,
                };
                screen.send(input).await;
            }
            let reads = match what {
                Wanted::Picture => {
                    let asked = Some(Asked::new());
                    self.listens(screen, asked, None, begun).await?
                }
                Wanted::Fresh(which) => {
                    let fresh = Some(which);
                    self.listens(screen, None, fresh, begun).await?
                }
            };
            reads.asks_what_waits(screen).await
        }

        /// Throws away an answer that nobody waits for any more, of which
        /// `begun` has come and then `more`.
        pub(super) async fn drops(
            self,
            mut begun: Vec<u8>,
            more: &Typed,
            screen: &ActorHandle,
        ) -> Option<Self> {
            begun.extend(more.events.iter().flat_map(|(event, _)| bytes_of(event)));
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
            begun: Vec<u8>,
        ) -> Option<Self> {
            let (hears, mut heard) = mpsc::unbounded_channel();
            let reading = runtime::task::spawn_blocking(move || {
                let hear = |what| {
                    // The other end goes away only with the chat.
                    let _ = hears.send(what);
                };
                let mut late = std::mem::take(&mut self.late);
                match (self.open)() {
                    Ok(terminal) => listen(
                        asked,
                        &begun,
                        &mut late,
                        |within| terminal.read(within),
                        || fresh.take().map_or_else(|| self.told(), Told::Fresh),
                        hear,
                    ),
                    Err(error) => {
                        tracing::warn!(%error, "the terminal can't be opened to read it");
                        if asked.is_some() {
                            hear(Heard::Over(Err(NoPicture::NoClipboard)));
                        }
                        // All that was typed before is read already.
                        if let Some(which) = fresh {
                            hear(Heard::Fresh(which));
                        }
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
    use std::time::Instant;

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
        pub(super) async fn does(
            self,
            _what: Wanted,
            typed: Typed,
            screen: &ActorHandle,
        ) -> Option<Self> {
            let input = Input {
                events: typed.events,
                cursor_row: None,
            };
            screen.send(input).await;
            Some(self)
        }

        pub(super) async fn drops(
            self,
            _begun: Vec<u8>,
            _more: &Typed,
            _screen: &ActorHandle,
        ) -> Option<Self> {
            Some(self)
        }
    }
}

#[cfg(all(test, unix, feature = "pictures"))]
mod tests {
    use super::*;
    use crate::cli::chat_ui::live::TypedIsFresh;
    use crate::cli::chat_ui::terminal_clipboard::raw_pty;
    use crossterm::event::{KeyCode, KeyModifiers};
    use std::collections::VecDeque;
    use std::time::Duration;

    /// A terminal whose keys are seen only by who looks once more after it
    /// was told to stop.
    struct SeenLate(Vec<Event>);

    impl super::super::keys::Source for SeenLate {
        fn has_more(&mut self, within: Duration) -> std::io::Result<bool> {
            std::thread::yield_now();
            Ok(within.is_zero() && !self.0.is_empty())
        }

        fn read(&mut self) -> std::io::Result<Event> {
            Ok(self.0.remove(0))
        }
    }

    /// A terminal that has all of its keys there from the start.
    struct AllThere(VecDeque<Event>);

    impl super::super::keys::Source for AllThere {
        fn has_more(&mut self, _within: Duration) -> std::io::Result<bool> {
            std::thread::yield_now();
            Ok(!self.0.is_empty())
        }

        fn read(&mut self) -> std::io::Result<Event> {
            self.0
                .pop_front()
                .ok_or(std::io::ErrorKind::UnexpectedEof.into())
        }
    }

    /// The keys the library makes of an answer: the escape character and
    /// what follows it are one.
    fn as_keys(answer: &str) -> VecDeque<Event> {
        let mut after_esc = false;
        let keys = answer.chars().filter_map(|letter| {
            if letter == '\x1b' {
                after_esc = true;
                return None;
            }
            let alt = std::mem::take(&mut after_esc);
            let with = if alt {
                KeyModifiers::ALT
            } else {
                KeyModifiers::NONE
            };
            let key = crossterm::event::KeyEvent::new(KeyCode::Char(letter), with);
            Some(Event::Key(key))
        });
        keys.collect()
    }

    fn press(letter: char) -> Event {
        Event::Key(crossterm::event::KeyEvent::new(
            KeyCode::Char(letter),
            KeyModifiers::NONE,
        ))
    }

    #[derive(Debug, PartialEq)]
    enum Told {
        Typed(Vec<Event>),
        Fresh(u64),
        Lost,
    }

    /// Stands in for the screen and passes on what it is told.
    #[acton_actor]
    struct Screen {
        tells: Option<mpsc::UnboundedSender<Told>>,
    }

    impl Screen {
        fn hears(&self, told: Told) {
            if let Some(tells) = &self.tells {
                let _ = tells.send(told);
            }
        }
    }

    async fn screen(runtime: &mut ActorRuntime) -> (ActorHandle, mpsc::UnboundedReceiver<Told>) {
        let (tells, told) = mpsc::unbounded_channel();
        let mut screen = runtime.new_actor::<Screen>();
        screen.model.tells = Some(tells);
        screen.mutate_on_sync::<Input>(|actor, ctx| {
            let events = ctx.message().events.iter();
            let events: Vec<_> = events.map(|(event, _)| event.clone()).collect();
            if !events.is_empty() {
                actor.model.hears(Told::Typed(events));
            }
        });
        screen.mutate_on_sync::<TypedIsFresh>(|actor, ctx| {
            actor.model.hears(Told::Fresh(ctx.message().0));
        });
        screen.mutate_on_sync::<TerminalLost>(|actor, _ctx| actor.model.hears(Told::Lost));
        (screen.start().await, told)
    }

    async fn next(told: &mut mpsc::UnboundedReceiver<Told>) -> Option<Told> {
        let told = tokio::time::timeout(Duration::from_secs(10), told.recv()).await;
        told.expect("the screen is told something")
    }

    /// The screen lets no key answer a question before it is told that what
    /// comes is new. So an old key must not come after that, however late it
    /// is found.
    #[tokio::test]
    async fn a_key_from_before_a_question_never_comes_as_a_new_one() {
        let mut runtime = ActonApp::launch_async().await;
        let (screen, mut told) = screen(&mut runtime).await;
        let (pty, path) = raw_pty();
        // One key is still in the terminal, and one was read by the library.
        assert_eq!(nix::unistd::write(&pty.master, b"a"), Ok(1));
        let (over, closed) = watch::channel(());
        let (asks, wanted) = mpsc::unbounded_channel();
        let reads = Reads {
            closed,
            wanted,
            late: Late::default(),
            picture: false,
            open: Box::new(move || Terminal::at(&path)),
        };
        reads_with(Keys::of(SeenLate(vec![press('y')])), reads, &screen);

        asks.send(Wanted::Fresh(1)).expect("it is read");
        assert_eq!(next(&mut told).await, Some(Told::Typed(vec![press('y')])));
        assert_eq!(next(&mut told).await, Some(Told::Fresh(1)), "and no `a`");

        // The next question finds nothing left of either.
        asks.send(Wanted::Fresh(2)).expect("it is read");
        assert_eq!(next(&mut told).await, Some(Told::Fresh(2)));
        drop(over);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// More of it than is read at once, and none of it is typed.
    #[tokio::test]
    async fn a_long_answer_that_comes_late_is_not_typed() {
        let mut runtime = ActonApp::launch_async().await;
        let (screen, mut told) = screen(&mut runtime).await;
        let (_pty, path) = raw_pty();
        let (over, closed) = watch::channel(());
        let (_asks, wanted) = mpsc::unbounded_channel();
        let reads = Reads {
            closed,
            wanted,
            late: Late::owed_one(),
            picture: false,
            open: Box::new(move || Terminal::at(&path)),
        };
        let part = "y".repeat(6000);
        let packet = |about: &str| format!("\x1b]5522;type=read:status={about}\x1b\\");
        let answer = packet(&format!("DATA:mime=aW1hZ2UvcG5n;{part}")) + &packet("DONE") + "h";
        reads_with(Keys::of(AllThere(as_keys(&answer))), reads, &screen);

        assert_eq!(next(&mut told).await, Some(Told::Typed(vec![press('h')])));
        drop(over);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The chat goes on without the picture, and a question can be answered.
    #[tokio::test]
    async fn a_terminal_that_opens_no_second_time_ends_no_chat() {
        let mut runtime = ActonApp::launch_async().await;
        let (screen, mut told) = screen(&mut runtime).await;
        let (over, closed) = watch::channel(());
        let (asks, wanted) = mpsc::unbounded_channel();
        let reads = Reads {
            closed,
            wanted,
            late: Late::default(),
            picture: false,
            open: Box::new(|| Err(std::io::ErrorKind::PermissionDenied.into())),
        };
        reads_with(Keys::of(SeenLate(Vec::new())), reads, &screen);

        for which in 1..=2 {
            asks.send(Wanted::Fresh(which)).expect("it is read");
            assert_eq!(next(&mut told).await, Some(Told::Fresh(which)));
        }
        drop(over);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
