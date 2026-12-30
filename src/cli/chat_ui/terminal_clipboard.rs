//! Asks the terminal for the picture on the person's clipboard, which works
//! over SSH too: the question and the answer travel with the text.
//!
//! This is kitty's escape code 5522
//! (<https://sw.kovidgoyal.net/kitty/clipboard/>). The answer comes in
//! between the keys the person types. The library that reads the keys does
//! not know it and would hand it on as typed letters, so for as long as an
//! answer is awaited the bytes are read here.
//!
//! [`Bytes`] tells keys from packets and [`Asked`] makes a picture out of
//! packets. Neither reads anything itself. [`listen`] does.

use std::time::{Duration, Instant};

use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig, STANDARD};
use base64::engine::DecodePaddingMode;
use base64::Engine as _;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use mti::prelude::*;

use super::clipboard::{best_kind, NoPicture};
use crate::mention::MAX_PICTURE_BYTES;

/// What starts every packet.
const START: &str = "\x1b]5522;";

/// The most one packet may have. A terminal sends 4 KB in each, which are
/// about 5.5 KB as they travel.
const PACKET: usize = 64 * 1024;

/// How the parts of an answer are read. Not every program fills them up.
const LENIENT: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// One packet of an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Packet {
    id: Option<String>,
    status: String,
    kind: String,
    data: Vec<u8>,
}

impl Packet {
    /// Reads what stands between the start of a packet and its end. `None`
    /// for one that answers something else.
    fn read(text: &[u8]) -> Option<Self> {
        let text = std::str::from_utf8(text).ok()?;
        let (about, data) = text.split_once(';').unwrap_or((text, ""));
        let value = |name: &str| {
            let mut pairs = about.split(':').filter_map(|pair| pair.split_once('='));
            pairs.find(|(key, _)| *key == name).map(|(_, value)| value)
        };
        if value("type") != Some("read") {
            return None;
        }
        let kind = LENIENT.decode(value("mime").unwrap_or_default());
        Some(Self {
            id: value("id").map(ToString::to_string),
            status: value("status")?.to_string(),
            kind: String::from_utf8(kind.ok()?).ok()?,
            data: LENIENT.decode(data).ok()?,
        })
    }

    /// Whether the answer goes on after this one.
    fn goes_on(&self) -> bool {
        matches!(self.status.as_str(), "OK" | "DATA")
    }
}

/// What came from the terminal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Piece {
    /// Something the person did.
    Event(Event),
    /// Part of an answer. `None` for one that can't be read.
    Packet(Option<Packet>),
}

/// Where in the bytes the reading is.
#[derive(Debug, Default, PartialEq, Eq)]
enum At {
    /// At a key, or at the first bytes of a letter.
    #[default]
    Keys,
    /// After an escape character.
    Escape,
    /// In a key that is written as `ESC [` and more.
    Sequence,
    /// After `ESC O`.
    Function,
    /// In a paste.
    Paste,
    /// In `ESC ]` and what follows, and after an escape character in it.
    Packet { ending: bool },
    /// In one that is thrown away up to its end.
    Broken { ending: bool },
    /// After an escape character that stood alone for a while, and was taken
    /// for the key. On a slow line it can still be the start of a packet, so
    /// what looks like the rest of one is not typed.
    AfterEsc,
}

/// Tells keys and packets apart, however the bytes are cut.
#[derive(Debug, Default)]
pub(super) struct Bytes {
    at: At,
    kept: Vec<u8>,
}

fn key(code: KeyCode, modifiers: KeyModifiers) -> Piece {
    Piece::Event(Event::Key(KeyEvent::new(code, modifiers)))
}

impl Bytes {
    /// Whether nothing is begun, so that somebody else can read on.
    pub(super) fn is_between(&self) -> bool {
        matches!(self.at, At::Keys | At::AfterEsc) && self.kept.is_empty()
    }

    pub(super) fn read(&mut self, bytes: &[u8]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        for byte in bytes {
            if self.at == At::AfterEsc {
                self.after_esc(*byte, &mut pieces);
            } else {
                pieces.extend(self.next(*byte));
            }
        }
        pieces
    }

    fn after_esc(&mut self, byte: u8, pieces: &mut Vec<Piece>) {
        self.kept.push(byte);
        let rest = &START.as_bytes()[1..];
        if self.kept == rest {
            self.kept.remove(0);
            self.at = At::Packet { ending: false };
        } else if !rest.starts_with(&self.kept) {
            let typed = std::mem::take(&mut self.kept);
            self.at = At::Keys;
            pieces.extend(self.read(&typed));
        }
    }

    /// Whether the last that came is the Esc key, unless more follows.
    const fn may_end_in_esc(&self) -> bool {
        matches!(self.at, At::Escape | At::Packet { ending: true })
    }

    /// Nothing has followed for `silent`. An escape character that stands
    /// alone is the key.
    pub(super) fn quiet(&mut self, silent: Duration) -> Option<Piece> {
        match self.at {
            At::Escape => {
                self.begin(At::AfterEsc);
                Some(key(KeyCode::Esc, KeyModifiers::NONE))
            }
            At::Sequence | At::Function => {
                self.begin(At::Keys);
                None
            }
            // The rest is on its way. Whoever left here would have it typed
            // into the box, or taken for an answer to a question. The
            // person's Esc gets out, once the rest had time to come.
            At::Packet { ending: true } => {
                self.begin(At::Broken { ending: true });
                Some(key(KeyCode::Esc, KeyModifiers::NONE))
            }
            At::Broken { .. } if silent >= GOES_ON_WITHIN => {
                self.begin(At::Keys);
                None
            }
            At::Keys | At::Paste | At::Packet { .. } | At::Broken { .. } | At::AfterEsc => None,
        }
    }

    fn begin(&mut self, at: At) {
        self.at = at;
        self.kept.clear();
    }

    fn next(&mut self, byte: u8) -> Option<Piece> {
        const ESCAPE: u8 = 0x1b;
        const BELL: u8 = 0x07;
        match self.at {
            At::Keys if byte == ESCAPE => self.begin(At::Escape),
            At::Keys => return self.typed(byte),
            At::Escape => match byte {
                b'[' => self.begin(At::Sequence),
                b'O' => self.begin(At::Function),
                b']' => self.begin(At::Packet { ending: false }),
                ESCAPE => return Some(key(KeyCode::Esc, KeyModifiers::NONE)),
                // Alt with a key, which nothing here is waiting for.
                _ => self.begin(At::Keys),
            },
            At::Sequence => {
                self.kept.push(byte);
                if (0x40..=0x7e).contains(&byte) && byte != b'[' {
                    let sequence = std::mem::take(&mut self.kept);
                    self.at = At::Keys;
                    return self.sequence(&sequence);
                }
            }
            At::Function => {
                self.at = At::Keys;
                return arrow(byte);
            }
            At::Paste => {
                const END: &[u8] = b"\x1b[201~";
                self.kept.push(byte);
                if self.kept.ends_with(END) {
                    self.kept.truncate(self.kept.len() - END.len());
                    let pasted = String::from_utf8_lossy(&self.kept).into_owned();
                    self.begin(At::Keys);
                    return Some(Piece::Event(Event::Paste(pasted)));
                }
            }
            At::Packet { ending } => match byte {
                BELL => return self.packet(),
                b'\\' if ending => return self.packet(),
                // Nothing but its end may follow an escape character.
                _ if ending => self.begin(At::Broken { ending: false }),
                ESCAPE => self.at = At::Packet { ending: true },
                _ if self.kept.len() >= PACKET => self.begin(At::Broken { ending: false }),
                _ => self.kept.push(byte),
            },
            At::Broken { ending } => match byte {
                BELL => {
                    self.begin(At::Keys);
                    return Some(Piece::Packet(None));
                }
                b'\\' if ending => {
                    self.begin(At::Keys);
                    return Some(Piece::Packet(None));
                }
                _ => {
                    self.at = At::Broken {
                        ending: byte == ESCAPE,
                    }
                }
            },
            // Its bytes go to `after_esc`.
            At::AfterEsc => {}
        }
        None
    }

    /// The packet is whole. Codes of other kinds are dropped.
    fn packet(&mut self) -> Option<Piece> {
        let text = std::mem::take(&mut self.kept);
        self.at = At::Keys;
        // Its first two characters are gone already.
        let packet = text.strip_prefix(&START.as_bytes()[2..])?;
        Some(Piece::Packet(Packet::read(packet)))
    }

    fn typed(&mut self, byte: u8) -> Option<Piece> {
        if self.kept.is_empty() && byte < 0x80 {
            let (code, modifiers) = match byte {
                b'\r' => (KeyCode::Enter, KeyModifiers::NONE),
                b'\t' => (KeyCode::Tab, KeyModifiers::NONE),
                0x7f | 0x08 => (KeyCode::Backspace, KeyModifiers::NONE),
                1..=26 => (
                    KeyCode::Char(char::from(byte - 1 + b'a')),
                    KeyModifiers::CONTROL,
                ),
                0 | 0x1b..=0x1f => return None,
                _ => {
                    let letter = char::from(byte);
                    let shift = if letter.is_ascii_uppercase() {
                        KeyModifiers::SHIFT
                    } else {
                        KeyModifiers::NONE
                    };
                    (KeyCode::Char(letter), shift)
                }
            };
            return Some(key(code, modifiers));
        }
        self.kept.push(byte);
        match std::str::from_utf8(&self.kept) {
            Ok(text) => {
                let letter = text.chars().next();
                self.kept.clear();
                letter.map(|letter| key(KeyCode::Char(letter), KeyModifiers::NONE))
            }
            // More of the letter is to come.
            Err(error) if error.error_len().is_none() => None,
            Err(_) => {
                self.kept.clear();
                None
            }
        }
    }

    fn sequence(&mut self, sequence: &[u8]) -> Option<Piece> {
        match sequence {
            b"200~" => {
                self.begin(At::Paste);
                None
            }
            b"I" => Some(Piece::Event(Event::FocusGained)),
            b"O" => Some(Piece::Event(Event::FocusLost)),
            b"3~" => Some(key(KeyCode::Delete, KeyModifiers::NONE)),
            b"Z" => Some(key(KeyCode::BackTab, KeyModifiers::SHIFT)),
            [last] => arrow(*last),
            _ => None,
        }
    }
}

fn arrow(byte: u8) -> Option<Piece> {
    let code = match byte {
        b'A' => KeyCode::Up,
        b'B' => KeyCode::Down,
        b'C' => KeyCode::Right,
        b'D' => KeyCode::Left,
        b'H' => KeyCode::Home,
        b'F' => KeyCode::End,
        _ => return None,
    };
    Some(key(code, KeyModifiers::NONE))
}

/// What to do after a packet.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Wait,
    /// The terminal is to be sent this.
    Ask(String),
    Over(Result<Vec<u8>, NoPicture>),
}

/// One question for a picture: first which kinds there are, which no
/// terminal asks the person about, then for the best of them.
#[derive(Debug)]
pub(super) struct Asked {
    /// Given back with each answer, so that a late one is not taken for the
    /// answer to a later question.
    id: String,
    /// The kind asked for, once it is known.
    kind: Option<&'static str>,
    data: Vec<u8>,
    /// How much came, when it is more than a picture may have. It is not
    /// kept then.
    too_much: Option<u64>,
}

impl Asked {
    pub(super) fn new() -> Self {
        Self {
            id: "paste".create_type_id::<V7>().to_string(),
            kind: None,
            data: Vec::new(),
            too_much: None,
        }
    }

    fn wanting(&self, what: &str) -> String {
        let what = STANDARD.encode(what);
        format!("{START}type=read:id={};{what}\x1b\\", self.id)
    }

    /// What the terminal is asked first.
    pub(super) fn first(&self) -> String {
        self.wanting(".")
    }

    /// Whether `packet` answers this. A terminal that names no question
    /// means the last one.
    fn is_answered_by(&self, packet: &Packet) -> bool {
        packet.id.as_ref().is_none_or(|id| *id == self.id)
    }

    fn take(&mut self, packet: Option<Packet>) -> Step {
        let Some(packet) = packet else {
            return Step::Over(Err(NoPicture::Unreadable));
        };
        if !self.is_answered_by(&packet) {
            return Step::Wait;
        }
        match packet.status.as_str() {
            "OK" => Step::Wait,
            "DATA" => {
                if self.kind.is_none() || self.kind == Some(packet.kind.as_str()) {
                    self.keep(&packet.data);
                }
                Step::Wait
            }
            "DONE" => self.whole(),
            // It said no, or the person did.
            "EPERM" => Step::Over(Err(NoPicture::NotHandedOver)),
            _ => Step::Over(Err(NoPicture::TookTooLong)),
        }
    }

    fn keep(&mut self, data: &[u8]) {
        let bytes = self.too_much.unwrap_or(self.data.len() as u64) + data.len() as u64;
        if bytes > MAX_PICTURE_BYTES {
            self.too_much = Some(bytes);
            self.data = Vec::new();
        } else {
            self.data.extend_from_slice(data);
        }
    }

    fn whole(&mut self) -> Step {
        if let Some(bytes) = self.too_much {
            return Step::Over(Err(NoPicture::TooLarge { bytes }));
        }
        let data = std::mem::take(&mut self.data);
        if self.kind.is_some() {
            return Step::Over(if data.is_empty() {
                Err(NoPicture::NoneThere)
            } else {
                Ok(data)
            });
        }
        let there = String::from_utf8_lossy(&data);
        match best_kind(there.split_ascii_whitespace()) {
            Ok(kind) => {
                self.kind = Some(kind);
                Step::Ask(self.wanting(kind))
            }
            Err(why) => Step::Over(Err(why)),
        }
    }
}

/// The answers to questions that are over. They may still come: the terminal
/// can have a window open that asks the person, for as long as it likes.
#[derive(Debug, Default)]
pub(super) struct Late {
    /// How many are owed.
    owed: usize,
    /// The start of a packet that the last keys may have been. They were
    /// passed on, because nothing followed them.
    begun: Vec<u8>,
}

impl Late {
    pub(super) const fn is_expected(&self) -> bool {
        self.owed > 0
    }

    #[cfg(test)]
    pub(super) const fn owed_one() -> Self {
        Self {
            owed: 1,
            begun: Vec::new(),
        }
    }

    /// Takes a late answer out of what the library for the keys read, and
    /// returns as much of it as came.
    pub(super) fn take_out(&mut self, events: &mut Vec<(Event, Instant)>) -> Option<Vec<u8>> {
        if !self.is_expected() {
            return None;
        }
        let begun = std::mem::take(&mut self.begun);
        let mut found = packet_in(&begun, events);
        while matches!(found, Found::Perhaps(_))
            && matches!(crossterm::event::poll(QUIET), Ok(true))
        {
            events.push((crossterm::event::read().ok()?, Instant::now()));
            found = packet_in(&begun, events);
        }
        match found {
            Found::Packet { at, bytes } => {
                events.truncate(at);
                Some(bytes)
            }
            Found::Perhaps(begun) => {
                self.begun = begun;
                None
            }
            Found::Nothing => None,
        }
    }
}

/// What the keys may be that the library for the keys read.
enum Found {
    Nothing,
    /// The last of them are the start of a packet, or keys.
    Perhaps(Vec<u8>),
    /// A packet starts at the event with this number. These are its bytes
    /// so far.
    Packet {
        at: usize,
        bytes: Vec<u8>,
    },
}

/// Looks for a packet in `events`, which came after `begun`. A line can cut
/// it anywhere, and right behind the escape character the library for the
/// keys then tells of two keys where it would have told of one.
fn packet_in(begun: &[u8], events: &[(Event, Instant)]) -> Found {
    let start = START.as_bytes();
    let mut bytes = begun.to_vec();
    // Where the bytes of each event start.
    let mut starts = Vec::with_capacity(events.len());
    for (event, _) in events {
        starts.push(bytes.len());
        bytes.extend(bytes_of(event));
    }
    if let Some(from) = bytes.windows(start.len()).position(|some| some == start) {
        return Found::Packet {
            at: starts.partition_point(|at| *at < from),
            bytes: bytes.split_off(from),
        };
    }
    let perhaps = (1..start.len())
        .rev()
        .find(|length| bytes.ends_with(&start[..*length]));
    perhaps.map_or(Found::Nothing, |length| {
        Found::Perhaps(start[..length].to_vec())
    })
}

/// The bytes the library for the keys made `event` of, as far as an answer
/// and plain typing need them.
pub(super) fn bytes_of(event: &Event) -> Vec<u8> {
    let Event::Key(key) = event else {
        return Vec::new();
    };
    let mut bytes = Vec::new();
    if key.modifiers.contains(KeyModifiers::ALT) {
        bytes.push(0x1b);
    }
    match key.code {
        KeyCode::Char(letter @ 'a'..='z') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            bytes.push(letter as u8 - b'a' + 1);
        }
        KeyCode::Char(letter) => bytes.extend(letter.to_string().into_bytes()),
        KeyCode::Esc => bytes.push(0x1b),
        KeyCode::Enter => bytes.push(b'\r'),
        KeyCode::Tab => bytes.push(b'\t'),
        KeyCode::Backspace => bytes.push(0x7f),
        _ => {}
    }
    bytes
}

/// What [`listen`] hears.
#[derive(Debug)]
pub(super) enum Heard {
    /// What the person did meanwhile.
    Events(Vec<Event>),
    /// This is to be sent to the terminal.
    Ask(String),
    /// The question is over.
    Over(Result<Vec<u8>, NoPicture>),
    /// What was typed before this was asked for is thrown away, and all
    /// that was heard after it is new.
    Fresh(u64),
    /// The terminal can no longer be read.
    Lost,
}

/// What the one who listens is told from outside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Told {
    Nothing,
    /// A question to the person is up. Keys from before it are not for it.
    Fresh(u64),
    /// The chat is over.
    Closed,
}

/// How long a terminal has to say which kinds there are. One that says
/// nothing doesn't know the question.
const KINDS_WITHIN: Duration = Duration::from_secs(2);

/// How long the person has to say yes to their terminal.
const YES_WITHIN: Duration = Duration::from_secs(120);

/// How long nothing may come in the middle of a picture.
const GOES_ON_WITHIN: Duration = Duration::from_secs(10);

/// How long nothing has to come before what did is taken for all of it.
const QUIET: Duration = Duration::from_millis(50);

/// How long an escape character stands alone before it is the key. A slow
/// line can cut a packet right behind one.
const ALONE: Duration = Duration::from_millis(300);

/// Reads the terminal until `asked` is answered and nothing more comes, or
/// until `told` says to stop. `read` waits at most as long as it is told
/// and returns no bytes when none came. Without a question, a late answer is
/// thrown away, of which `begun` has come already.
pub(super) fn listen(
    mut asked: Option<Asked>,
    begun: &[u8],
    late: &mut Late,
    mut read: impl FnMut(Duration) -> std::io::Result<Option<Vec<u8>>>,
    mut told: impl FnMut() -> Told,
    mut hear: impl FnMut(Heard),
) {
    let mut bytes = Bytes::default();
    let mut pieces = bytes.read(begun);
    // Whether keys are thrown away, and who wants to know when that is over.
    let mut fresh = None;
    let mut since = Instant::now();
    let mut last = since;
    let mut came = false;
    if let Some(asked) = &asked {
        hear(Heard::Ask(asked.first()));
    }
    loop {
        let mut events = Vec::new();
        for piece in pieces.drain(..) {
            match (piece, asked.as_mut()) {
                (Piece::Event(Event::Key(_)), _) if fresh.is_some() => {}
                (Piece::Event(Event::Key(key)), Some(_)) if key.code == KeyCode::Esc => {
                    late.owed += 1;
                    asked = None;
                    hear(Heard::Over(Err(NoPicture::Stopped)));
                }
                (Piece::Event(event), _) => events.push(event),
                (Piece::Packet(packet), Some(open)) => {
                    let other = packet
                        .as_ref()
                        .is_some_and(|packet| !open.is_answered_by(packet) && !packet.goes_on());
                    if other {
                        late.owed = late.owed.saturating_sub(1);
                    }
                    came = true;
                    match open.take(packet) {
                        Step::Wait => {}
                        Step::Ask(next) => {
                            since = Instant::now();
                            came = false;
                            hear(Heard::Ask(next));
                        }
                        Step::Over(outcome) => {
                            if outcome == Err(NoPicture::Unreadable) {
                                late.owed += 1;
                            }
                            asked = None;
                            hear(Heard::Over(outcome));
                        }
                    }
                }
                (Piece::Packet(packet), None) => {
                    if packet.is_some_and(|packet| !packet.goes_on()) {
                        late.owed = late.owed.saturating_sub(1);
                    }
                }
            }
        }
        if !events.is_empty() {
            hear(Heard::Events(events));
        }
        match told() {
            Told::Nothing => {}
            Told::Fresh(which) => fresh = Some(which),
            Told::Closed => return,
        }
        let silent = last.elapsed();
        if let Some(open) = &asked {
            let why = if came {
                (silent >= GOES_ON_WITHIN).then_some(NoPicture::TookTooLong)
            } else if open.kind.is_some() {
                (since.elapsed() >= YES_WITHIN).then_some(NoPicture::TookTooLong)
            } else {
                (since.elapsed() >= KINDS_WITHIN).then_some(NoPicture::NotAnswered)
            };
            if let Some(why) = why {
                late.owed += 1;
                asked = None;
                hear(Heard::Over(Err(why)));
            }
        } else if bytes.is_between() && silent >= QUIET && fresh.is_none() {
            if bytes.at == At::AfterEsc {
                late.begun = START.as_bytes()[..1].to_vec();
            }
            return;
        }
        // An Esc from before must not be told of as a key from after.
        let is_read = fresh.is_some() && !bytes.may_end_in_esc();
        let within = if is_read { Duration::ZERO } else { QUIET };
        match read(within) {
            Ok(Some(more)) => {
                last = Instant::now();
                pieces = bytes.read(&more);
            }
            // All that was typed before is read now, but for a key that is
            // not whole yet.
            Ok(None) if is_read => {
                hear(Heard::Fresh(fresh.take().unwrap_or_default()));
            }
            Ok(None) if last.elapsed() >= ALONE => pieces.extend(bytes.quiet(last.elapsed())),
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(%error, "the terminal can't be read");
                if asked.is_some() {
                    hear(Heard::Over(Err(NoPicture::TookTooLong)));
                }
                hear(Heard::Lost);
                return;
            }
        }
    }
}

/// The terminal that the library for the keys reads as well, opened once
/// more. Reading it that way never waits longer than it is told, also when
/// somebody else reads the terminal and is faster. Standard input would wait
/// then until the next key.
#[cfg(unix)]
pub(super) struct Terminal {
    tty: std::os::fd::OwnedFd,
}

#[cfg(unix)]
impl Terminal {
    pub(super) fn open() -> std::io::Result<Self> {
        // By its name first: macOS can't wait for `/dev/tty`. A terminal
        // that belongs to another user, as after `su`, opens only as that.
        let named = nix::unistd::ttyname(std::io::stdin()).ok();
        named
            .and_then(|name| Self::at(&name).ok())
            .map_or_else(|| Self::at(std::path::Path::new("/dev/tty")), Ok)
    }

    pub(super) fn at(path: &std::path::Path) -> std::io::Result<Self> {
        use nix::fcntl::OFlag;

        let how = OFlag::O_RDONLY | OFlag::O_NONBLOCK | OFlag::O_NOCTTY | OFlag::O_CLOEXEC;
        let tty = nix::fcntl::open(path, how, nix::sys::stat::Mode::empty())?;
        Ok(Self { tty })
    }

    /// What comes within `within`.
    pub(super) fn read(&self, within: Duration) -> std::io::Result<Option<Vec<u8>>> {
        use nix::errno::Errno;
        use nix::poll::{poll, PollFd, PollFlags, PollTimeout};
        use std::os::fd::AsFd as _;

        let within = PollTimeout::try_from(within).unwrap_or(PollTimeout::ZERO);
        match poll(
            &mut [PollFd::new(self.tty.as_fd(), PollFlags::POLLIN)],
            within,
        ) {
            Ok(0) | Err(Errno::EINTR) => Ok(None),
            Ok(_) => self.take(),
            Err(error) => Err(error.into()),
        }
    }

    /// What is there now.
    fn take(&self) -> std::io::Result<Option<Vec<u8>>> {
        use nix::errno::Errno;

        let mut bytes = vec![0; PACKET];
        match nix::unistd::read(&self.tty, &mut bytes) {
            Ok(0) => Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(count) => {
                bytes.truncate(count);
                Ok(Some(bytes))
            }
            Err(Errno::EINTR | Errno::EAGAIN) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

/// A terminal nobody types in, in the mode the chat has it in, and where it
/// can be opened.
#[cfg(all(test, unix))]
pub(super) fn raw_pty() -> (nix::pty::OpenptyResult, std::path::PathBuf) {
    use nix::sys::termios::{cfmakeraw, tcgetattr, tcsetattr, SetArg};

    let pty = nix::pty::openpty(None, None).expect("a pseudo-terminal opens");
    let mut mode = tcgetattr(&pty.slave).expect("the terminal has a mode");
    cfmakeraw(&mut mode);
    tcsetattr(&pty.slave, SetArg::TCSANOW, &mode).expect("the mode is set");
    let path = nix::unistd::ttyname(&pty.slave).expect("the terminal has a name");
    (pty, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Somebody else can read what [`Terminal::read`] was just told is
    /// there. Waiting for the next key then would hold up the whole chat.
    #[cfg(unix)]
    #[test]
    fn reading_ends_in_time_when_somebody_else_was_faster() {
        let (pty, path) = raw_pty();
        let terminal = Terminal::at(&path).expect("it opens once more");
        assert_eq!(nix::unistd::write(&pty.master, b"ab"), Ok(2));
        let more = terminal.read(QUIET).expect("it can be read");
        assert_eq!(more.as_deref(), Some(&b"ab"[..]));

        let (says, said) = std::sync::mpsc::channel();
        std::thread::spawn(move || says.send(terminal.take()));
        let took = said.recv_timeout(Duration::from_secs(10));
        let took = took.expect("it does not wait for a key");
        assert_eq!(took.expect("that is no fault"), None);
    }

    /// An escape character may be the start of more, so it is not known to
    /// be the key at once.
    #[test]
    fn an_esc_from_before_a_question_is_not_told_of_after_it() {
        let mut typed = std::collections::VecDeque::from([b"\x1b".to_vec()]);
        let mut fresh = Some(Told::Fresh(1));
        let mut said = Vec::new();
        listen(
            None,
            &[],
            &mut Late::default(),
            |within| {
                let more = typed.pop_front();
                if more.is_none() {
                    std::thread::sleep(within);
                }
                Ok(more)
            },
            || fresh.take().unwrap_or(Told::Nothing),
            |what| said.push(format!("{what:?}")),
        );
        assert_eq!(said, ["Fresh(1)"]);
    }

    fn packet(about: &str, data: &[u8]) -> Vec<u8> {
        let data = STANDARD.encode(data);
        format!("{START}type=read:{about};{data}\x1b\\").into_bytes()
    }

    fn data(id: &str, kind: &str, data: &[u8]) -> Vec<u8> {
        let kind = STANDARD.encode(kind);
        packet(&format!("status=DATA:id={id}:mime={kind}"), data)
    }

    fn typed(letter: char) -> Piece {
        key(KeyCode::Char(letter), KeyModifiers::NONE)
    }

    /// What the terminal sends after a question with this ID.
    type Turn<'a> = &'a dyn Fn(&str) -> Vec<Vec<u8>>;

    /// What was heard, in words, when `turns` are what the terminal sends
    /// after each question. `ID` in them is the question's.
    fn heard(turns: &[Turn<'_>], late: &mut Late) -> Vec<String> {
        let asked = Asked::new();
        let id = asked.id.clone();
        let waits = std::cell::RefCell::new(std::collections::VecDeque::new());
        let mut turns = turns.iter();
        let mut said = Vec::new();
        listen(
            Some(asked),
            &[],
            late,
            |_| Ok(waits.borrow_mut().pop_front()),
            || Told::Nothing,
            |what| match what {
                Heard::Ask(_) => {
                    let next = turns.next().map(|turn| turn(&id)).unwrap_or_default();
                    waits.borrow_mut().extend(next);
                    said.push("ask".to_string());
                }
                Heard::Events(events) => said.push(format!("{} events", events.len())),
                Heard::Over(Ok(data)) => said.push(format!("{} bytes", data.len())),
                Heard::Over(Err(why)) => said.push(format!("{why:?}")),
                Heard::Fresh(_) | Heard::Lost => said.push(format!("{what:?}")),
            },
        );
        said
    }

    fn kinds(id: &str) -> Vec<Vec<u8>> {
        vec![
            packet(&format!("status=OK:id={id}"), b""),
            data(id, ".", b"text/plain image/jpeg image/png"),
            packet(&format!("status=DONE:id={id}"), b""),
        ]
    }

    #[test]
    fn keys_and_packets_are_told_apart_wherever_they_are_cut() {
        let mut stream = "aß".as_bytes().to_vec();
        stream.extend(packet("status=OK", b""));
        stream.extend(b"b\x1b[A\x1b[200~x\ry\x1b[201~\r");
        stream.extend(data("q", "image/png", &[0, 7, 27, 92]));
        stream.extend(b"\x1b]11;rgb:0000/0000/0000\x07c\x03");
        let whole = Bytes::default().read(&stream);
        assert_eq!(whole.len(), 10, "{whole:?}");
        assert_eq!(whole[0], typed('a'));
        assert_eq!(whole[1], typed('ß'));
        assert_eq!(whole[3], typed('b'));
        assert_eq!(whole[5], Piece::Event(Event::Paste("x\ry".to_string())));
        let Piece::Packet(Some(second)) = &whole[7] else {
            panic!("{whole:?}")
        };
        assert_eq!(second.data, [0, 7, 27, 92]);
        assert_eq!(second.kind, "image/png");
        for cut in 0..=stream.len() {
            let mut bytes = Bytes::default();
            let mut pieces = bytes.read(&stream[..cut]);
            pieces.extend(bytes.read(&stream[cut..]));
            assert_eq!(pieces, whole, "cut at {cut}");
            assert!(bytes.is_between());
        }
    }

    #[test]
    fn a_packet_that_is_cut_off_types_nothing() {
        let mut bytes = Bytes::default();
        let cut = &data("q", "image/png", &[1; 300])[..200];
        assert_eq!(bytes.read(cut), []);
        assert_eq!(bytes.quiet(ALONE), None);
        assert!(!bytes.is_between(), "the rest may come");
        // The person's Esc gets out, and what comes then up to the end of
        // the packet is no answer to anything.
        assert_eq!(bytes.read(b"\x1b"), []);
        assert_eq!(
            bytes.quiet(ALONE),
            Some(key(KeyCode::Esc, KeyModifiers::NONE))
        );
        assert_eq!(bytes.read(b"yyyy\x1b\\"), [Piece::Packet(None)]);
        assert_eq!(bytes.read(b"z"), [typed('z')]);
    }

    #[test]
    fn a_packet_that_stalls_behind_its_first_character_is_still_one() {
        let mut bytes = Bytes::default();
        let stream = packet("status=OK", b"");
        assert_eq!(bytes.read(&stream[..1]), []);
        let esc = key(KeyCode::Esc, KeyModifiers::NONE);
        assert_eq!(bytes.quiet(ALONE), Some(esc.clone()));
        assert!(bytes.is_between());
        assert_eq!(bytes.read(&stream[1..3]), []);
        assert_eq!(bytes.quiet(ALONE), None, "it is not over");
        let pieces = bytes.read(&stream[3..]);
        assert!(matches!(pieces[..], [Piece::Packet(Some(_))]), "{pieces:?}");

        // What only looks like one for a while was typed.
        bytes.read(b"\x1b");
        assert_eq!(bytes.quiet(ALONE), Some(esc));
        assert_eq!(bytes.read(b"]5"), []);
        assert_eq!(bytes.read(b"a"), [typed(']'), typed('5'), typed('a')]);
        assert!(bytes.is_between());
    }

    #[test]
    fn a_packet_that_stalls_before_its_end_types_nothing() {
        let mut bytes = Bytes::default();
        let stream = packet("status=OK", b"");
        let last = stream.len() - 1;
        assert_eq!(bytes.read(&stream[..last]), []);
        assert_eq!(
            bytes.quiet(ALONE),
            Some(key(KeyCode::Esc, KeyModifiers::NONE))
        );
        assert_eq!(bytes.quiet(ALONE), None);
        assert_eq!(bytes.read(&stream[last..]), [Piece::Packet(None)]);
        assert_eq!(bytes.read(b"y"), [typed('y')]);
    }

    /// Why the terminal's input is never emptied from outside while an
    /// answer may come.
    #[test]
    fn a_packet_without_its_start_would_be_typed() {
        let stream = packet("status=OK", b"");
        let pieces = Bytes::default().read(&stream[START.len()..]);
        assert!(pieces.contains(&typed('y')), "{pieces:?}");
    }

    #[test]
    fn what_was_typed_before_a_question_is_thrown_away_and_no_packet_is_cut() {
        let stream = data("q", "image/png", &[3; 100]);
        let (first, second) = stream.split_at(30);
        let mut before = b"y".to_vec();
        before.extend(first);
        let mut reads = std::collections::VecDeque::from([
            Some(before),
            None,
            Some(second.to_vec()),
            Some(b"n".to_vec()),
        ]);
        let mut fresh = Some(Told::Fresh(4));
        let mut said = Vec::new();
        let mut late = Late {
            owed: 1,
            ..Late::default()
        };
        listen(
            None,
            &[],
            &mut late,
            |_| Ok(reads.pop_front().flatten()),
            || fresh.take().unwrap_or(Told::Nothing),
            |what| {
                said.push(match what {
                    Heard::Events(events) => format!("{} events", events.len()),
                    what => format!("{what:?}"),
                });
            },
        );
        assert_eq!(said, ["Fresh(4)", "1 events"]);
    }

    #[test]
    fn an_answer_is_known_wherever_the_line_cuts_its_start() {
        let now = Instant::now();
        let press = |code, modifiers| (Event::Key(KeyEvent::new(code, modifiers)), now);
        let plain = |byte: u8| press(KeyCode::Char(char::from(byte)), KeyModifiers::NONE);
        let stream = packet("status=OK", b"");
        for cut in 1..START.len() {
            // As the library for the keys tells of each part on its own.
            let mut first = vec![plain(b'x')];
            if cut == 1 {
                first.push(press(KeyCode::Esc, KeyModifiers::NONE));
            } else {
                first.push(press(KeyCode::Char(']'), KeyModifiers::ALT));
                first.extend(stream[2..cut].iter().copied().map(plain));
            }
            let Found::Perhaps(begun) = packet_in(&[], &first) else {
                panic!("cut at {cut}");
            };
            let last = stream.len() - 2;
            let rest: Vec<_> = stream[cut..last].iter().copied().map(plain).collect();
            let Found::Packet { at, bytes } = packet_in(&begun, &rest) else {
                panic!("cut at {cut}");
            };
            assert_eq!((at, &bytes[..]), (0, &stream[..last]), "cut at {cut}");
        }
        assert!(matches!(packet_in(&[], &[plain(b']')]), Found::Nothing));
        let typed = [plain(b']'), plain(b'a')];
        assert!(matches!(packet_in(b"\x1b", &typed), Found::Nothing));
    }

    #[test]
    fn an_endless_packet_is_not_kept() {
        let mut bytes = Bytes::default();
        let mut stream = b"\x1b]5522;type=read:status=DATA;".to_vec();
        stream.resize(PACKET * 3, b'A');
        assert_eq!(bytes.read(&stream), []);
        assert!(bytes.kept.len() <= PACKET);
        assert_eq!(bytes.read(b"\x07"), [Piece::Packet(None)]);
    }

    #[test]
    fn a_picture_comes_with_what_was_typed_meanwhile() {
        let picture = |id: &str| {
            let first = data(id, "image/png", &[1; 4096]);
            let mut second = b"hi".to_vec();
            second.extend(data(id, "image/png", &[2; 5]));
            let done = packet(&format!("status=DONE:id={id}"), b"");
            vec![first, second, done]
        };
        let mut late = Late::default();
        let said = heard(&[&kinds, &picture], &mut late);
        assert_eq!(said, ["ask", "ask", "2 events", "4101 bytes"]);
        assert!(!late.is_expected());
    }

    #[test]
    fn why_there_is_no_picture_is_said() {
        let mut late = Late::default();
        let text = |id: &str| {
            let there = data(id, ".", b"text/plain text/html");
            vec![there, packet(&format!("status=DONE:id={id}"), b"")]
        };
        assert_eq!(heard(&[&text], &mut late), ["ask", "NoneThere"]);
        let no = |id: &str| vec![packet(&format!("status=EPERM:id={id}"), b"")];
        assert_eq!(
            heard(&[&kinds, &no], &mut late),
            ["ask", "ask", "NotHandedOver"]
        );
        assert!(!late.is_expected());
        let large = |id: &str| {
            let some = data(id, "image/png", &[1; 4096]);
            let count = usize::try_from(MAX_PICTURE_BYTES / 4096).expect("it fits") + 1;
            let mut all = vec![some; count];
            all.push(packet(&format!("status=DONE:id={id}"), b""));
            all
        };
        let said = heard(&[&kinds, &large], &mut late);
        assert!(said[2].starts_with("TooLarge"), "{said:?}");
        let garbled = |_: &str| vec![b"\x1b]5522;type=read:status=DATA;???\x07".to_vec()];
        assert_eq!(heard(&[&garbled], &mut late), ["ask", "Unreadable"]);
    }

    #[test]
    fn a_terminal_that_says_nothing_is_not_waited_for() {
        let mut late = Late::default();
        assert_eq!(heard(&[], &mut late), ["ask", "NotAnswered"]);
        assert!(late.is_expected(), "it may be slow");
    }

    #[test]
    fn after_esc_a_late_answer_is_thrown_away() {
        let mut late = Late::default();
        let esc = |_: &str| vec![b"\x1b".to_vec()];
        assert_eq!(heard(&[&kinds, &esc], &mut late), ["ask", "ask", "Stopped"]);
        assert!(late.is_expected());

        // As the library for the keys reads it.
        let mut stream = b"ok".to_vec();
        stream.extend(data("q", "image/png", &[3; 100]));
        let now = Instant::now();
        let press = |code, modifiers| (Event::Key(KeyEvent::new(code, modifiers)), now);
        let mut events = vec![
            press(KeyCode::Char('o'), KeyModifiers::NONE),
            press(KeyCode::Char('k'), KeyModifiers::NONE),
            press(KeyCode::Char(']'), KeyModifiers::ALT),
        ];
        events.extend(stream[4..].iter().map(|byte| match byte {
            0x1b => press(KeyCode::Esc, KeyModifiers::NONE),
            byte => press(KeyCode::Char(char::from(*byte)), KeyModifiers::NONE),
        }));
        let begun = late.take_out(&mut events).expect("it is seen");
        assert_eq!(events.len(), 2, "what was typed stays");
        assert_eq!(begun, stream[2..]);

        let mut rest = std::collections::VecDeque::from([packet("status=DONE:id=q", b"")]);
        let mut said = Vec::new();
        listen(
            None,
            &begun,
            &mut late,
            |_| Ok(rest.pop_front()),
            || Told::Nothing,
            |what| said.push(format!("{what:?}")),
        );
        assert_eq!(said, Vec::<String>::new());
        assert!(!late.is_expected(), "that was all of it");
    }
}
