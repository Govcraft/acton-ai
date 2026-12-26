//! The colours a command printed, and nothing else it asked the terminal for.
//!
//! A command's output is bytes meant for a terminal, and some of them are
//! instructions: move the cursor, clear the screen, set the window's title,
//! make this text red. The chat owns its terminal, so it carries out none of
//! them. It reads the output itself, keeps the instructions that only colour
//! or stress text, and turns those into spans the painter writes in its own
//! words. Every other instruction is left out whole, so nothing of it shows
//! as stray characters either.
//!
//! What reaches the terminal is therefore never a byte the command wrote as
//! an instruction. The worst a command can do is choose a colour.
//!
//! A model's answer is read the same way. Asked for colour, a model writes
//! the same instructions into its answer, and what it writes is trusted no
//! further than a command's output is.

use super::text::{Color, Line, Paint, Tone};

/// Reads a command's output a line at a time. The look a command turned on
/// in one line holds in the next until the command turns it off.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Shown {
    paint: Paint,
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

/// Whether `raw` holds an instruction to the terminal.
pub(crate) fn instructs(raw: &str) -> bool {
    raw.chars().any(begins_an_instruction)
}

/// `raw` up to an instruction its end cuts short. A line still arriving
/// is shown this far: what the instruction is, and whether any of it is
/// text, cannot be told before it ends.
pub(crate) fn settled(raw: &str) -> &str {
    let mut reader = Shown::default();
    let mut rest = raw;
    while let Some(at) = rest.find(begins_an_instruction) {
        let begun = raw.len() - rest.len() + at;
        let mut chars = rest[at..].chars();
        let Some(first) = chars.next() else { break };
        if !reader.sequence(first, &mut chars) {
            return &raw[..begun];
        }
        rest = chars.as_str();
    }
    raw
}

/// `raw` with its instructions to the terminal left out, for where there
/// are no colours to show.
pub(crate) fn text_of(raw: &str) -> String {
    Shown::default().written(raw, Tone::Plain).text()
}

/// An answer as it arrives in pieces, with its instructions to the
/// terminal left out, for a prompt that prints what a model writes as it
/// is written. A piece can end inside an instruction, so the end of one
/// is held back until the next piece shows what it was.
#[derive(Debug, Default)]
pub(crate) struct Unstyled {
    held: String,
}

impl Unstyled {
    /// The most bytes of an unfinished instruction that are held back.
    const LONGEST: usize = 256;

    /// The text of `piece`, and of anything held back before it, that is
    /// safe to print now.
    pub(crate) fn take(&mut self, piece: &str) -> String {
        self.held.push_str(piece);
        let mut text = String::new();
        loop {
            let ready = settled(&self.held).len();
            text.push_str(&plain(&self.held[..ready]));
            self.held.drain(..ready);
            if !self.never_ends() {
                return text;
            }
            // Only the character that began it is left out: what came
            // after it is read again, as the text it most likely is.
            let began = self.held.chars().next().map_or(0, char::len_utf8);
            self.held.drain(..began);
        }
    }

    /// Whether what is held back is an instruction that will not end: no
    /// instruction a terminal knows runs over a line break or this long,
    /// and waiting for its end would keep the rest of the answer from
    /// the person.
    fn never_ends(&self) -> bool {
        self.held.contains('\n') || self.held.len() > Self::LONGEST
    }

    /// The answer is over. An instruction it never finished is dropped.
    pub(crate) fn end(&mut self) {
        self.held.clear();
    }
}

/// `raw` over as many lines as it has, without its instructions to the
/// terminal.
pub(crate) fn plain(raw: &str) -> String {
    raw.split('\n').map(text_of).collect::<Vec<_>>().join("\n")
}

impl Shown {
    /// Whether text read now has a look of its own.
    pub(crate) fn painted(&self) -> bool {
        self.paint != Paint::default()
    }

    /// The look in force, when there is one.
    pub(crate) fn paint(&self) -> Option<Paint> {
        self.painted().then_some(self.paint)
    }

    /// One line of output as spans. Text the command gave no look of its own
    /// takes `base`.
    pub(crate) fn line(&mut self, raw: &str, base: Tone) -> Line {
        self.read(raw, base, true)
    }

    /// One line of something written to be read, not printed by a program:
    /// a model's answer. A carriage return in it starts nothing over. A
    /// line of an answer is shown while it arrives, and what has been shown
    /// is not taken back.
    pub(crate) fn written(&mut self, raw: &str, base: Tone) -> Line {
        self.read(raw, base, false)
    }

    fn read(&mut self, raw: &str, base: Tone, returns: bool) -> Line {
        let mut line = Line::new();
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
                    let tone = self.tone(base);
                    line.push(tone, std::mem::take(&mut run));
                    self.sequence(c, &mut chars);
                }
                '\r' => returned = returns,
                c if c.is_control() && c != '\t' => {}
                c => {
                    if std::mem::take(&mut returned) {
                        run.clear();
                        line = Line::new();
                    }
                    run.push(c);
                }
            }
        }
        line.push(self.tone(base), run);
        line
    }

    fn tone(&self, base: Tone) -> Tone {
        if self.paint == Paint::default() {
            base
        } else {
            Tone::Shown(self.paint)
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(line: &Line) -> Vec<(Tone, &str)> {
        line.0
            .iter()
            .map(|span| (span.tone, span.text.as_str()))
            .collect()
    }

    fn ink(n: u8) -> Tone {
        Tone::Shown(Paint {
            ink: Some(Color::Indexed(n)),
            ..Paint::default()
        })
    }

    #[test]
    fn the_colours_a_command_printed_become_spans() {
        let line = Shown::default().line(
            "\u{1b}[31mRed\u{1b}[0m \u{1b}[32mGreen\u{1b}[0m plain",
            Tone::Dim,
        );
        assert_eq!(
            spans(&line),
            [
                (ink(1), "Red"),
                (Tone::Dim, " "),
                (ink(2), "Green"),
                (Tone::Dim, " plain"),
            ]
        );
    }

    #[test]
    fn a_colour_holds_until_the_command_turns_it_off() {
        let mut shown = Shown::default();
        let first = shown.line("\u{1b}[1;33mwarning", Tone::Dim);
        let second = shown.line("continues\u{1b}[m done", Tone::Dim);
        let bold_yellow = Tone::Shown(Paint {
            ink: Some(Color::Indexed(3)),
            bold: true,
            ..Paint::default()
        });
        assert_eq!(spans(&first), [(bold_yellow, "warning")]);
        assert_eq!(
            spans(&second),
            [(bold_yellow, "continues"), (Tone::Dim, " done")]
        );
    }

    #[test]
    fn bright_indexed_and_exact_colours_are_read_in_both_spellings() {
        let mut shown = Shown::default();
        let line = shown.line(
            "\u{1b}[91ma\u{1b}[38;5;208mb\u{1b}[38;2;1;2;3mc\u{1b}[38:2::4:5:6md\u{1b}[39;48:5:17me",
            Tone::Plain,
        );
        let ground = Tone::Shown(Paint {
            ground: Some(Color::Indexed(17)),
            ..Paint::default()
        });
        let exact = |r, g, b| {
            Tone::Shown(Paint {
                ink: Some(Color::Rgb(r, g, b)),
                ..Paint::default()
            })
        };
        assert_eq!(
            spans(&line),
            [
                (ink(9), "a"),
                (ink(208), "b"),
                (exact(1, 2, 3), "c"),
                (exact(4, 5, 6), "d"),
                (ground, "e"),
            ]
        );
    }

    #[test]
    fn everything_else_a_command_asks_of_the_terminal_is_left_out_whole() {
        for (what, raw) in [
            ("cursor up", "be\u{1b}[2Afore"),
            ("clear the screen", "be\u{1b}[2J\u{1b}[Hfore"),
            ("clear the line", "be\u{1b}[Kfore"),
            ("the other screen", "be\u{1b}[?1049hfore"),
            ("hide the cursor", "be\u{1b}[?25lfore"),
            ("window title", "be\u{1b}]0;rm -rf /\u{7}fore"),
            (
                "title ended by a terminator",
                "be\u{1b}]2;title\u{1b}\\fore",
            ),
            ("clipboard", "be\u{1b}]52;c;aGk=\u{7}fore"),
            ("device control", "be\u{1b}Pq#0;2;0;0;0\u{1b}\\fore"),
            ("character set", "be\u{1b}(Bfore"),
            ("save and restore", "be\u{1b}7\u{1b}8fore"),
            ("reset the terminal", "be\u{1b}cfore"),
            ("one-character introducer", "be\u{9b}2Jfore"),
            ("a report request", "be\u{1b}[6nfore"),
            (
                "key reporting, which ends like a colour",
                "be\u{1b}[>4;2mfore",
            ),
            ("bell and backspace", "be\u{7}\u{8}fore"),
        ] {
            let line = Shown::default().line(raw, Tone::Dim);
            assert_eq!(spans(&line), [(Tone::Dim, "before")], "{what}");
        }
    }

    #[test]
    fn a_link_keeps_its_text_and_loses_its_address() {
        let line = Shown::default().line(
            "see \u{1b}]8;;https://example.com\u{1b}\\the docs\u{1b}]8;;\u{1b}\\ now",
            Tone::Dim,
        );
        assert_eq!(spans(&line), [(Tone::Dim, "see the docs now")]);
    }

    #[test]
    fn an_instruction_cut_off_at_the_end_shows_nothing() {
        for raw in [
            "text\u{1b}",
            "text\u{1b}[",
            "text\u{1b}[31",
            "text\u{1b}]0;ti",
        ] {
            let line = Shown::default().line(raw, Tone::Dim);
            assert_eq!(spans(&line), [(Tone::Dim, "text")], "{raw:?}");
        }
    }

    #[test]
    fn a_line_written_over_shows_what_was_written_last() {
        let line = Shown::default().line(" 10%\r 50%\r\u{1b}[32m100%\u{1b}[0m", Tone::Dim);
        assert_eq!(spans(&line), [(ink(2), "100%")]);
    }

    #[test]
    fn a_return_with_nothing_written_after_it_leaves_the_line_as_it_is() {
        let mut shown = Shown::default();
        let line = shown.line("\u{1b}[32mdone\r\u{1b}[0m", Tone::Dim);
        assert_eq!(spans(&line), [(ink(2), "done")]);
        let line = shown.line("kept\r\u{1b}[K\r", Tone::Dim);
        assert_eq!(spans(&line), [(Tone::Dim, "kept")]);
    }

    #[test]
    fn hidden_and_blinking_text_is_shown_as_any_other() {
        let line = Shown::default().line("\u{1b}[8msecret\u{1b}[5m blink", Tone::Dim);
        assert_eq!(spans(&line), [(Tone::Dim, "secret blink")]);
    }

    #[test]
    fn a_colour_number_too_large_is_no_way_out() {
        let line = Shown::default().line("\u{1b}[38;5;99999mx\u{1b}[38;7my", Tone::Dim);
        assert_eq!(spans(&line), [(ink(255), "xy")]);
    }

    #[test]
    fn what_the_painter_writes_is_the_chats_own_wording() {
        let paint = Paint {
            ink: Some(Color::Indexed(9)),
            ground: Some(Color::Rgb(1, 2, 3)),
            bold: true,
            underline: true,
            ..Paint::default()
        };
        assert_eq!(paint.codes(), "1;4;91;48;2;1;2;3");
        assert_eq!(Paint::default().codes(), "");
    }
    #[test]
    fn a_line_still_arriving_is_settled_up_to_an_instruction_cut_short() {
        for (raw, settled_part) in [
            ("text", "text"),
            ("text\u{1b}", "text"),
            ("text\u{1b}[", "text"),
            ("text\u{1b}[38;5", "text"),
            ("text\u{1b}[31m", "text\u{1b}[31m"),
            ("a\u{1b}[31mb\u{1b}[0", "a\u{1b}[31mb"),
            ("a\u{1b}]0;title", "a"),
            ("a\u{1b}]0;title\u{1b}", "a"),
            ("a\u{1b}]0;title\u{1b}\\b", "a\u{1b}]0;title\u{1b}\\b"),
            ("a\u{1b}(", "a"),
            ("a\u{1b}(B", "a\u{1b}(B"),
            ("a\u{9b}3", "a"),
            ("naïve\u{1b}[2", "naïve"),
        ] {
            assert_eq!(settled(raw), settled_part, "{raw:?}");
        }
    }

    #[test]
    fn written_text_does_not_start_over_at_a_carriage_return() {
        let line = Shown::default().written("one\rtwo\r", Tone::Plain);
        assert_eq!(spans(&line), [(Tone::Plain, "onetwo")]);
    }

    #[test]
    fn text_without_its_instructions_is_only_the_text() {
        assert_eq!(
            text_of("\u{1b}[1;31mred\u{1b}[0m \u{1b}[2Jand\u{7} plain"),
            "red and plain"
        );
        assert!(instructs("a\u{1b}[0m"));
        assert!(!instructs("\\033[0m"));
    }
    #[test]
    fn an_answer_in_pieces_loses_its_instructions_wherever_they_are_cut() {
        let answer = "one\n\u{1b}[34mblue\u{1b}[0m two\u{1b}[2J\u{1b}]0;title\u{7}\nthree\ttab\r\n";
        let whole = plain(answer);
        assert_eq!(whole, "one\nblue two\nthree    tab\n");
        // Cut at every character, the pieces print the same text.
        for cut in (0..=answer.len()).filter(|at| answer.is_char_boundary(*at)) {
            let mut reader = Unstyled::default();
            let mut printed = reader.take(&answer[..cut]);
            assert!(!instructs(&printed), "cut at {cut}: {printed:?}");
            printed.push_str(&reader.take(&answer[cut..]));
            assert_eq!(printed, whole, "cut at {cut}");
        }
        // One it never finishes is dropped with the answer.
        let mut reader = Unstyled::default();
        assert_eq!(reader.take("text\u{1b}[3"), "text");
        reader.end();
        assert_eq!(reader.take("4m next"), "4m next");
    }

    #[test]
    fn an_instruction_that_never_ends_does_not_take_the_answer_with_it() {
        // A title that is never closed ends at the line break: the lines
        // after it are still shown.
        let mut reader = Unstyled::default();
        assert_eq!(reader.take("before \u{1b}]0;never closed"), "before ");
        let rest = reader.take("\nthe next line\n");
        assert_eq!(rest, "]0;never closed\nthe next line\n");
        assert!(!instructs(&rest));

        // One that runs on without a line break is given up on too, and
        // one begun inside it is still left out.
        let mut reader = Unstyled::default();
        let long = "x".repeat(Unstyled::LONGEST);
        let printed = reader.take(&format!("\u{1b}]{long}\u{1b}[2J and on"));
        assert_eq!(printed, format!("]{long} and on"));
    }
}
