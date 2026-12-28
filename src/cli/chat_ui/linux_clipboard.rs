//! Copied pictures on a Linux desktop.
//!
//! The program a picture was copied in offers it as one or more kinds of file.
//! Many offer a PNG, some a JPEG alone. So the kinds are looked up first, and
//! the best is read as the file it is.

use std::os::fd::AsFd as _;
use std::time::{Duration, Instant};

use nix::errno::Errno;
use nix::poll::{poll, PollFd, PollFlags, PollTimeout};
use wl_clipboard_rs::paste::{self, ClipboardType, MimeType, Seat};
use x11rb::connection::Connection;
use x11rb::protocol::xproto::{
    Atom, AtomEnum, ConnectionExt, CreateWindowAux, EventMask, Property, Window, WindowClass,
};
use x11rb::protocol::Event;
use x11rb::rust_connection::RustConnection;

use super::clipboard::{best_kind, NoPicture};
use crate::mention::MAX_PICTURE_BYTES;

/// How long the program that has the picture may take over each part.
const ANSWERS: Duration = Duration::from_secs(2);

/// The bytes of the best picture on the clipboard.
pub(super) fn picture() -> Result<Vec<u8>, NoPicture> {
    let set = |name: &str| std::env::var_os(name).is_some_and(|value| !value.is_empty());
    if set("WAYLAND_DISPLAY") {
        match on_wayland() {
            // The compositor may not let programs read it, and X11 may.
            Err(NoPicture::NoClipboard) if set("DISPLAY") => {}
            found => return found,
        }
    }
    on_x11()
}

fn on_wayland() -> Result<Vec<u8>, NoPicture> {
    use std::io::Read as _;

    let why = |error| match error {
        paste::Error::ClipboardEmpty | paste::Error::NoMimeType => NoPicture::NoneThere,
        error => {
            tracing::debug!(%error, "the clipboard can't be read on Wayland");
            NoPicture::NoClipboard
        }
    };
    let there = paste::get_mime_types(ClipboardType::Regular, Seat::Unspecified).map_err(why)?;
    let kind = best_kind(there.iter().map(String::as_str))?;
    let kind = MimeType::Specific(kind);
    let opened = paste::get_contents(ClipboardType::Regular, Seat::Unspecified, kind);
    let (pipe, _) = opened.map_err(why)?;
    let mut data = Vec::new();
    pipe.take(MAX_PICTURE_BYTES + 1)
        .read_to_end(&mut data)
        .map_err(|_| NoPicture::Unreadable)?;
    whole(data)
}

/// `data`, unless the picture is larger than one may be. How much larger is
/// not known, because the rest is not read.
fn whole(data: Vec<u8>) -> Result<Vec<u8>, NoPicture> {
    let bytes = data.len() as u64;
    if bytes > MAX_PICTURE_BYTES {
        Err(NoPicture::TooLarge { bytes })
    } else if data.is_empty() {
        Err(NoPicture::NoneThere)
    } else {
        Ok(data)
    }
}

type Failed = Box<dyn std::error::Error>;

fn on_x11() -> Result<Vec<u8>, NoPicture> {
    let asks = Asks::new().map_err(|error| {
        tracing::debug!(%error, "there is no clipboard on X11");
        NoPicture::NoClipboard
    })?;
    asks.picture().unwrap_or_else(|error| {
        tracing::debug!(%error, "the clipboard can't be read on X11");
        Err(NoPicture::Unreadable)
    })
}

/// Asks the program that owns the clipboard on X11. It puts its answers at a
/// property of a window, which is never shown.
struct Asks {
    server: RustConnection,
    window: Window,
    clipboard: Atom,
    answer: Atom,
    /// The kind of an answer that comes in parts.
    in_parts: Atom,
}

impl Asks {
    fn new() -> Result<Self, Failed> {
        let (server, screen) = x11rb::connect(None)?;
        let window = server.generate_id()?;
        let root = server.setup().roots[screen].root;
        let events = CreateWindowAux::new().event_mask(EventMask::PROPERTY_CHANGE);
        let kind = WindowClass::INPUT_ONLY;
        server.create_window(0, window, root, 0, 0, 1, 1, 0, kind, 0, &events)?;
        let named = |name: &str| -> Result<Atom, Failed> {
            Ok(server.intern_atom(false, name.as_bytes())?.reply()?.atom)
        };
        let (clipboard, answer) = (named("CLIPBOARD")?, named("ACTON_AI_PICTURE")?);
        let in_parts = named("INCR")?;
        Ok(Self {
            window,
            clipboard,
            answer,
            in_parts,
            server,
        })
    }

    fn picture(&self) -> Result<Result<Vec<u8>, NoPicture>, Failed> {
        let owner = self.server.get_selection_owner(self.clipboard)?.reply()?;
        if owner.owner == x11rb::NONE {
            return Ok(Err(NoPicture::NoneThere));
        }
        let targets = self.server.intern_atom(false, b"TARGETS")?.reply()?.atom;
        let there = match self.asked_for(targets)? {
            Ok(there) => there,
            Err(why) => return Ok(Err(why)),
        };
        // Each is a number of four bytes, as this machine writes them.
        let atoms = there
            .as_chunks()
            .0
            .iter()
            .map(|atom| Atom::from_ne_bytes(*atom));
        let mut kinds = Vec::new();
        for atom in atoms {
            let name = self.server.get_atom_name(atom)?.reply();
            let name = name.map(|name| String::from_utf8_lossy(&name.name).into_owned());
            kinds.extend(name.map(|name| (name, atom)));
        }
        let kind = match best_kind(kinds.iter().map(|(name, _)| name.as_str())) {
            Ok(kind) => kind,
            Err(why) => return Ok(Err(why)),
        };
        let atom = kinds.iter().find(|(name, _)| name == kind);
        let atom = atom.map_or(x11rb::NONE, |(_, atom)| *atom);
        Ok(self.asked_for(atom)?.and_then(whole))
    }

    /// What the owner hands over when it is asked for `kind`.
    fn asked_for(&self, kind: Atom) -> Result<Result<Vec<u8>, NoPicture>, Failed> {
        let now = x11rb::CURRENT_TIME;
        self.server.delete_property(self.window, self.answer)?;
        self.server
            .convert_selection(self.window, self.clipboard, kind, self.answer, now)?;
        let answered = self.next(|event| match event {
            Event::SelectionNotify(event) if event.target == kind => Some(event.property),
            _ => None,
        })?;
        match answered {
            None => return Ok(Err(NoPicture::TookTooLong)),
            Some(x11rb::NONE) => return Ok(Err(NoPicture::NoneThere)),
            Some(_) => {}
        }
        let (type_, mut data) = self.taken()?;
        if type_ != self.in_parts {
            return Ok(Ok(data));
        }
        data.clear();
        // Taking each part asks for the next. An empty one is the end.
        loop {
            let more = self.next(|event| match event {
                Event::PropertyNotify(event)
                    if event.atom == self.answer && event.state == Property::NEW_VALUE =>
                {
                    Some(())
                }
                _ => None,
            })?;
            if more.is_none() {
                return Ok(Err(NoPicture::TookTooLong));
            }
            let (_, part) = self.taken()?;
            data.extend_from_slice(&part);
            if part.is_empty() || data.len() as u64 > MAX_PICTURE_BYTES {
                return Ok(Ok(data));
            }
        }
    }

    /// Takes what lies at the property, and what kind it is.
    fn taken(&self) -> Result<(Atom, Vec<u8>), Failed> {
        let any = AtomEnum::ANY;
        let most = u32::MAX / 4;
        let taken = self
            .server
            .get_property(true, self.window, self.answer, any, 0, most)?
            .reply()?;
        Ok((taken.type_, taken.value))
    }

    /// Waits for an event that `is` finds something in. `None` when none
    /// comes in time.
    fn next<T>(&self, is: impl Fn(&Event) -> Option<T>) -> Result<Option<T>, Failed> {
        let until = Instant::now() + ANSWERS;
        self.server.flush()?;
        loop {
            while let Some(event) = self.server.poll_for_event()? {
                if let Some(found) = is(&event) {
                    return Ok(Some(found));
                }
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            let more = PollFd::new(self.server.stream().as_fd(), PollFlags::POLLIN);
            match poll(&mut [more], PollTimeout::try_from(left)?) {
                Ok(_) | Err(Errno::EINTR) => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
}
