//! What a command printed, as data: text and how it asked to look.
//!
//! A command's output is bytes meant for a terminal, and some of them are
//! instructions: move the cursor, clear the screen, set the window's title,
//! make this text red. A front end carries out none of them. They are read
//! here: the ones that only colour or stress text become a [`Paint`], and
//! every other is left out whole, so nothing of it shows as stray
//! characters either.
//!
//! What a front end is given is therefore never a byte the command wrote
//! as an instruction. The worst a command can do is choose a colour.

/// One of a terminal's colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Color {
    /// A colour of the terminal's own palette. The first sixteen follow the
    /// person's theme.
    Indexed(u8),
    /// A colour given as red, green and blue.
    Rgb(u8, u8, u8),
}

/// How a command asked for a run of its text to look. This is all a command
/// can ask for: colours and a few ways to stress text. The default is text
/// that looks like any other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Paint {
    /// The colour of the letters. `None` is the usual one.
    pub ink: Option<Color>,
    /// The colour behind them. `None` is the usual one.
    pub ground: Option<Color>,
    /// Heavier than other text.
    pub bold: bool,
    /// Fainter than other text.
    pub faint: bool,
    /// Slanted.
    pub italic: bool,
    /// With a line under it.
    pub underline: bool,
    /// With the colours of the letters and what is behind them exchanged.
    pub inverse: bool,
    /// With a line through it.
    pub struck: bool,
}

/// A run of a command's output that looks one way.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputSpan {
    /// Its text. Nothing in it is an instruction to a terminal, and a tab
    /// is four spaces.
    pub text: String,
    /// How the command asked for it to look.
    pub paint: Paint,
}

/// One line of a command's output.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct OutputLine {
    /// The line's text in order, cut where its look changes. An empty line
    /// has none.
    pub spans: Vec<OutputSpan>,
}

impl OutputLine {
    /// The line's text, whatever it looks like.
    #[must_use]
    pub fn text(&self) -> String {
        self.spans.iter().map(|span| span.text.as_str()).collect()
    }

    /// A line with no look of its own.
    #[cfg(test)]
    pub(super) fn plain(text: impl Into<String>) -> Self {
        let mut line = Self::default();
        line.push(Paint::default(), text.into());
        line
    }

    fn push(&mut self, paint: Paint, text: String) {
        let text = printable(&text);
        if text.is_empty() {
            return;
        }
        match self.spans.last_mut() {
            Some(last) if last.paint == paint => last.text.push_str(&text),
            _ => self.spans.push(OutputSpan { text, paint }),
        }
    }
}

/// Text with nothing in it a terminal would act on.
///
/// What is shown here comes from the model and from tools, and a carriage
/// return or an escape sequence in it could redraw a line to show a command
/// other than the one that ran. Control characters and the Unicode
/// direction overrides become U+FFFD; a tab becomes spaces, since its width
/// depends on where it lands.
pub(crate) fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\t' => out.push_str("    "),
            c if c.is_control() => out.push(char::REPLACEMENT_CHARACTER),
            '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => {
                out.push(char::REPLACEMENT_CHARACTER);
            }
            c => out.push(c),
        }
    }
    out
}
/// The characters an instruction to the terminal begins with: the escape
/// character, and the single characters some terminals take for an escape
/// and the character after it.
pub(crate) fn begins_an_instruction(c: char) -> bool {
    matches!(
        c,
        '\u{1b}' | '\u{9b}' | '\u{9d}' | '\u{90}' | '\u{98}' | '\u{9e}' | '\u{9f}'
    )
}

/// The look text has at some point of what is read. What a line turned on
/// holds in the next until it is turned off.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Look {
    paint: Paint,
}

impl Look {
    /// The look in force.
    pub(crate) fn paint(&self) -> Paint {
        self.paint
    }

    /// One line a program printed.
    pub(super) fn line(&mut self, raw: &str) -> OutputLine {
        self.read(raw, true)
    }

    /// One line of `raw` as spans. A carriage return starts the line over
    /// when it `returns`.
    pub(crate) fn read(&mut self, raw: &str, returns: bool) -> OutputLine {
        let mut line = OutputLine::default();
        let mut run = String::new();
        // Whether the command has gone back to the start of the line. What
        // it writes next goes over what is there, as a progress bar does,
        // and what it wrote last is what a terminal would be showing. A
        // return with no text after it changes nothing a person can see.
        let mut returned = false;
        let mut chars = raw.chars();
        while let Some(c) = chars.next() {
            match c {
                c if begins_an_instruction(c) => {
                    line.push(self.paint, std::mem::take(&mut run));
                    self.sequence(c, &mut chars);
                }
                '\r' => returned = returns,
                c if c.is_control() && c != '\t' => {}
                c => {
                    if std::mem::take(&mut returned) {
                        run.clear();
                        line = OutputLine::default();
                    }
                    run.push(c);
                }
            }
        }
        line.push(self.paint, run);
        line
    }

    /// Takes one instruction off `chars`, whose first character was `first`,
    /// and carries it out if all it does is change how text looks. Returns
    /// whether the instruction ended, and `false` when the text did first.
    pub(crate) fn sequence(&mut self, first: char, chars: &mut impl Iterator<Item = char>) -> bool {
        // The two-character forms and the single characters some terminals
        // take for the same thing.
        let kind = match first {
            '\u{1b}' => chars.next(),
            '\u{9b}' => Some('['),
            '\u{9d}' => Some(']'),
            _ => Some('P'),
        };
        match kind {
            Some('[') => match control(chars) {
                Control::Look(codes) => {
                    self.look(&codes);
                    true
                }
                Control::Other => true,
                Control::Cut => false,
            },
            // Titles, links, clipboard writes and other strings addressed
            // to the terminal: they end at a bell or a string terminator.
            Some(']' | 'P' | 'X' | '^' | '_') => {
                let mut escaped = false;
                for c in chars.by_ref() {
                    if matches!(c, '\u{7}' | '\u{9c}') || (escaped && c == '\\') {
                        return true;
                    }
                    escaped = c == '\u{1b}';
                }
                false
            }
            // A sequence with intermediates, such as choosing a character
            // set: it ends at the first character that is not one.
            Some(' '..='/') => {
                for c in chars.by_ref() {
                    if !(' '..='/').contains(&c) {
                        return true;
                    }
                }
                false
            }
            // Any other is two characters long, and both are taken.
            Some(_) => true,
            None => false,
        }
    }

    /// Carries out "select graphic rendition", the one instruction that
    /// only changes how text looks.
    fn look(&mut self, codes: &str) {
        let items: Vec<Vec<u16>> = codes
            .split(';')
            .map(|item| item.split(':').map(number).collect())
            .collect();
        let mut at = 0;
        while let Some(item) = items.get(at) {
            at += 1;
            let code = item.first().copied().unwrap_or(0);
            match code {
                0 => self.paint = Paint::default(),
                1 => self.paint.bold = true,
                2 => self.paint.faint = true,
                3 => self.paint.italic = true,
                4 => self.paint.underline = item.get(1) != Some(&0),
                7 => self.paint.inverse = true,
                9 => self.paint.struck = true,
                21 => self.paint.underline = true,
                22 => (self.paint.bold, self.paint.faint) = (false, false),
                23 => self.paint.italic = false,
                24 => self.paint.underline = false,
                27 => self.paint.inverse = false,
                29 => self.paint.struck = false,
                30..=37 => self.paint.ink = Some(Color::Indexed(low(code - 30))),
                39 => self.paint.ink = None,
                40..=47 => self.paint.ground = Some(Color::Indexed(low(code - 40))),
                49 => self.paint.ground = None,
                90..=97 => self.paint.ink = Some(Color::Indexed(low(code - 90 + 8))),
                100..=107 => self.paint.ground = Some(Color::Indexed(low(code - 100 + 8))),
                38 | 48 => {
                    // `38:2::r:g:b` keeps its numbers to itself; `38;2;r;g;b`
                    // spends the items that follow.
                    let own = item.len() > 1;
                    let numbers: Vec<u16> = if own {
                        item[1..].to_vec()
                    } else {
                        let wanted = match items.get(at).and_then(|next| next.first()) {
                            Some(5) => 2,
                            Some(2) => 4,
                            // Not a colour this reads. What follows cannot
                            // be told apart from its numbers, so it is left.
                            _ => return,
                        };
                        let taken: Vec<u16> = items
                            .iter()
                            .skip(at)
                            .take(wanted)
                            .map(|next| next.first().copied().unwrap_or(0))
                            .collect();
                        at += wanted;
                        taken
                    };
                    let colour = match numbers.as_slice() {
                        [5, n, ..] => Some(Color::Indexed(low(*n))),
                        [2, rest @ ..] if rest.len() >= 3 => {
                            // The colon form may name a colour space first.
                            let rgb = &rest[rest.len() - 3..];
                            Some(Color::Rgb(low(rgb[0]), low(rgb[1]), low(rgb[2])))
                        }
                        _ => None,
                    };
                    let Some(colour) = colour else { return };
                    if code == 38 {
                        self.paint.ink = Some(colour);
                    } else {
                        self.paint.ground = Some(colour);
                    }
                }
                // Blinking, hidden text, fonts and the rest change nothing
                // here. Hidden text in particular stays readable.
                _ => {}
            }
        }
    }
}

/// One number of an instruction. A missing one counts as zero, and one too
/// long to hold is as large as a number gets.
fn number(digits: &str) -> u16 {
    match digits.parse() {
        Ok(n) => n,
        Err(_) if digits.is_empty() => 0,
        Err(_) => u16::MAX,
    }
}

/// A number of a colour, which a command may have written larger than any
/// colour is.
fn low(n: u16) -> u8 {
    u8::try_from(n).unwrap_or(u8::MAX)
}

/// A control sequence, as far as this reader tells them apart.
enum Control {
    /// The one that changes how text looks, with its numbers.
    Look(String),
    /// Every other: cursor moves, clears, scrolling, modes, reports.
    Other,
    /// The text ended before the sequence did.
    Cut,
}

/// Takes a control sequence off `chars`, after its introducer.
fn control(chars: &mut impl Iterator<Item = char>) -> Control {
    let mut codes = String::new();
    let mut plain = true;
    for c in chars.by_ref() {
        match c {
            '0'..='9' | ';' | ':' => codes.push(c),
            // A private marker or an intermediate makes it another
            // instruction, whatever its last character.
            ' '..='?' => plain = false,
            'm' if plain => return Control::Look(codes),
            _ => return Control::Other,
        }
    }
    Control::Cut
}
