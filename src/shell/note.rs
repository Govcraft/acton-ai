//! What the conversation keeps of a command: a note the model reads with the
//! person's next message.

use std::collections::VecDeque;

use super::{Ending, OutputLine, RanCommand, Shared, NOTE_OPENING};
use crate::memory::note::NOTE_CUT;
use crate::secrets::{Cut, Secrets};

/// The most the model is given of a command's output, in bytes of whole
/// lines, however large its window is.
const NOTE_MOST: usize = 10_000;

/// The least the model is given of it, however small its window is: enough
/// for the lines that say how a build or a test run went.
const NOTE_LEAST: usize = 1_000;

/// The part of the model's window one command's output may take: one in
/// this many. A note stays in the conversation, so what it takes it takes
/// from every later turn.
const NOTE_SHARE: usize = 16;

/// Bytes of a command's output counted to one token. Paths, numbers and
/// symbols come to more tokens than prose of the same length does.
const NOTE_BYTES_A_TOKEN: usize = 3;

/// The part of the note given to the start of the output, where a command
/// says what it is doing: one in this many. The rest goes to the end,
/// where it says how it went.
const NOTE_HEAD_PART: usize = 5;

/// The most of one line the model is given.
const NOTE_LINE: usize = 1_000;

/// How many bytes of one command's output the model is given, when the
/// messages of a request may hold `window` tokens. A model whose window is
/// not known is given the most.
pub(super) fn note_room(window: Option<usize>) -> usize {
    window.map_or(NOTE_MOST, |tokens| {
        (tokens / NOTE_SHARE)
            .saturating_mul(NOTE_BYTES_A_TOKEN)
            .clamp(NOTE_LEAST, NOTE_MOST)
    })
}

/// A line of the output, or a piece of one.
#[derive(Clone, Debug)]
struct Row {
    /// As much of it as is kept.
    text: String,
    /// Where `text` was cut off, whoever cut it.
    cut: Cut,
    /// The line was too long to be given whole, and says so.
    too_long: bool,
}

impl Row {
    /// How many bytes of a note it takes.
    fn len(&self) -> usize {
        self.text.len() + if self.too_long { LINE_CUT.len() } else { 0 }
    }
}

impl std::fmt::Display for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)?;
        f.write_str(if self.too_long { LINE_CUT } else { "" })
    }
}

/// What the model is given of a command's output: its start and its end,
/// each within a size, and a count of what is left out between them.
#[derive(Debug)]
pub(super) struct Transcript {
    /// The most the start may hold, in bytes.
    head_most: usize,
    /// The most the end may hold.
    tail_most: usize,
    /// The most of one line that is kept.
    line_most: usize,
    head: Vec<Row>,
    head_bytes: usize,
    head_full: bool,
    tail: VecDeque<Row>,
    tail_bytes: usize,
    /// The last one pushed goes on with the next.
    mid_line: bool,
    lines: usize,
    left_out: usize,
}

impl Default for Transcript {
    fn default() -> Self {
        Self::sized(NOTE_MOST)
    }
}

impl Transcript {
    /// A record that gives the model `room` bytes of the output: see
    /// [`note_room`].
    pub(super) fn sized(room: usize) -> Self {
        let room = room.clamp(NOTE_LEAST, NOTE_MOST);
        let head_most = room / NOTE_HEAD_PART;
        Self {
            head_most,
            tail_most: room - head_most,
            line_most: NOTE_LINE.min(room / 4),
            head: Vec::new(),
            head_bytes: 0,
            head_full: false,
            tail: VecDeque::new(),
            tail_bytes: 0,
            mid_line: false,
            lines: 0,
            left_out: 0,
        }
    }

    pub(super) fn push(&mut self, line: &str) {
        self.push_piece(line, false);
    }

    /// Adds `lines`, the last of which `goes_on` when the command has not
    /// ended it there.
    pub(super) fn take(&mut self, lines: &[OutputLine], goes_on: bool) {
        for (left, line) in (0..lines.len()).rev().zip(lines) {
            self.push_piece(&line.text(), goes_on && left == 0);
        }
    }

    /// Adds `piece`, which `goes_on` when the command has not ended its line
    /// there.
    pub(super) fn push_piece(&mut self, piece: &str, goes_on: bool) {
        self.lines += 1;
        let piece = piece.trim_end();
        let text = clipped(piece, self.line_most);
        let too_long = text.len() < piece.len();
        let line = Row {
            text: text.to_string(),
            cut: Cut {
                before: std::mem::replace(&mut self.mid_line, goes_on),
                after: too_long || goes_on,
            },
            too_long,
        };
        if !self.head_full && self.head_bytes + line.len() <= self.head_most {
            self.head_bytes += line.len() + 1;
            self.head.push(line);
            return;
        }
        self.head_full = true;
        self.tail_bytes += line.len() + 1;
        self.tail.push_back(line);
        while self.tail_bytes > self.tail_most && self.tail.len() > 1 {
            if let Some(dropped) = self.tail.pop_front() {
                self.tail_bytes -= dropped.len() + 1;
                self.left_out += 1;
            }
        }
    }

    pub(super) fn shared(&self) -> Shared {
        Shared {
            lines: self.lines,
            left_out: self.left_out,
        }
    }

    /// The same without `secrets`, those a line was cut in included.
    pub(super) fn without(mut self, secrets: &Secrets) -> Self {
        for row in self.head.iter_mut().chain(&mut self.tail) {
            if let Some(cleaned) = secrets.taken_out_of_piece(&row.text, row.cut) {
                row.text = cleaned;
            }
        }
        self
    }

    pub(super) fn text(&self) -> String {
        let mut rows: Vec<String> = self.head.iter().map(Row::to_string).collect();
        if self.left_out > 0 {
            rows.push(format!(
                "[... {} {} left out ...]",
                self.left_out,
                if self.left_out == 1 { "line" } else { "lines" }
            ));
        }
        rows.extend(self.tail.iter().map(Row::to_string));
        // Blank lines at the end say nothing.
        while rows.last().is_some_and(|row| row.is_empty()) {
            rows.pop();
        }
        rows.join("\n")
    }
}

/// What stands at the end of a line that was cut.
const LINE_CUT: &str = " [... line cut ...]";

/// The first `most` bytes of a line, which is what the model is given of
/// one.
fn clipped(line: &str, most: usize) -> &str {
    let mut end = most.min(line.len());
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    &line[..end]
}

/// What stands for the output of a command that printed nothing.
const NO_OUTPUT: &str = "(no output)";

/// What stands before a command of several lines: how many. What it printed
/// starts right after it, and nothing else tells the two apart.
const LINES_BEFORE: &str = "[a command of ";
const LINES_AFTER: &str = " lines]";

/// How a command that ended by exiting is said to have, around its code.
const EXIT_BEFORE: &str = "[exit code ";
const SIGNAL: &str = "[ended by a signal]";
const STOPPED: &str = "[I stopped it before it finished]";
const NEEDS_TERMINAL: &str = "[stopped: it needs a whole terminal, which it does not have here]";

/// What the conversation keeps of a command, or `None` when it never ran.
/// [`read`] takes it apart again.
pub(super) fn note(command: &str, transcript: &Transcript, ending: &Ending) -> Option<String> {
    let ended = ended(ending)?;
    let shown = shown(command, &transcript.text(), &ended);
    let lines = command.split('\n').count();
    Some(if lines == 1 {
        format!("{NOTE_OPENING}\n{shown}")
    } else {
        format!("{NOTE_OPENING}\n{LINES_BEFORE}{lines}{LINES_AFTER}\n{shown}")
    })
}

/// A command as a terminal shows one, with how it ended below it.
fn shown(command: &str, printed: &str, ended: &str) -> String {
    let printed = if printed.is_empty() {
        NO_OUTPUT
    } else {
        printed
    };
    format!("$ {command}\n{printed}\n{ended}")
}

/// The line that says how a command ended. `None` when it never ran.
fn ended(ending: &Ending) -> Option<String> {
    Some(match ending {
        Ending::Exited(Some(code)) => format!("{EXIT_BEFORE}{code}]"),
        Ending::Exited(None) => SIGNAL.to_string(),
        Ending::Stopped => STOPPED.to_string(),
        Ending::NeedsTerminal => NEEDS_TERMINAL.to_string(),
        Ending::Busy | Ending::Failed(_) => return None,
    })
}

/// How a command ended, from the line that says so.
fn read_ending(line: &str) -> Option<Ending> {
    match line {
        SIGNAL => Some(Ending::Exited(None)),
        STOPPED => Some(Ending::Stopped),
        NEEDS_TERMINAL => Some(Ending::NeedsTerminal),
        other => {
            let code = other.strip_prefix(EXIT_BEFORE)?.strip_suffix(']')?;
            code.parse().ok().map(|code| Ending::Exited(Some(code)))
        }
    }
}

/// Reads back what [`note`] wrote. `None` when `noted` is about something
/// else.
pub(super) fn read(noted: &str) -> Option<RanCommand> {
    let rest = noted.strip_prefix(NOTE_OPENING)?.strip_prefix('\n')?;
    // A note longer than its conversation takes was cut from the end.
    let (rest, cut) = match rest.strip_suffix(NOTE_CUT) {
        Some(kept) => (kept.trim_end_matches('\n'), true),
        None => (rest, false),
    };
    let several = rest.split_once('\n').and_then(|(first, after)| {
        let count = first
            .strip_prefix(LINES_BEFORE)?
            .strip_suffix(LINES_AFTER)?;
        Some((count.parse::<usize>().ok()?, after))
    });
    let (count, rest) = several.unwrap_or((1, rest));
    let mut lines = rest.strip_prefix("$ ")?.split('\n');
    let command: Vec<&str> = lines.by_ref().take(count).collect();
    let mut printed: Vec<&str> = lines.collect();
    let ending = if cut {
        printed.push(NOTE_CUT);
        None
    } else {
        printed.last().copied().and_then(read_ending)
    };
    if ending.is_some() {
        printed.pop();
    }
    let printed = printed.join("\n");
    Some(RanCommand {
        command: command.join("\n"),
        printed: if printed == NO_OUTPUT {
            String::new()
        } else {
            printed
        },
        ending,
    })
}

impl std::fmt::Display for RanCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ended = self.ending.as_ref().and_then(ended).unwrap_or_default();
        f.write_str(shown(&self.command, &self.printed, &ended).trim_end())
    }
}

#[cfg(test)]
mod tests {
    use super::super::reader::Reader;
    use super::*;

    #[test]
    fn the_model_is_given_the_start_and_the_end_of_a_long_output() {
        let mut transcript = Transcript::default();
        for n in 0..5_000 {
            transcript.push(&format!("line {n:04} {}", "x".repeat(40)));
        }
        let text = transcript.text();
        assert!(text.len() <= NOTE_MOST + 100, "{}", text.len());
        assert!(text.starts_with("line 0000"), "{text}");
        assert!(text.ends_with(&format!("line 4999 {}", "x".repeat(40))));
        let shared = transcript.shared();
        assert_eq!(shared.lines, 5_000);
        assert!(text.contains(&format!("[... {} lines left out ...]", shared.left_out)));
        let given = text.lines().count() - 1;
        assert_eq!(given + shared.left_out, 5_000);
    }

    #[test]
    fn a_small_window_is_given_less_of_the_output_and_still_its_end() {
        // Sixteen commands at their largest would fill the window.
        assert_eq!(note_room(None), NOTE_MOST);
        assert_eq!(note_room(Some(200_000)), NOTE_MOST);
        assert_eq!(note_room(Some(32_000)), 6_000);
        assert_eq!(note_room(Some(4_000)), NOTE_LEAST);
        assert_eq!(note_room(Some(0)), NOTE_LEAST);

        let mut transcript = Transcript::sized(note_room(Some(8_000)));
        for n in 0..5_000 {
            transcript.push(&format!("line {n:04} {}", "x".repeat(40)));
        }
        transcript.push(&"y".repeat(5_000));
        transcript.push("test result: FAILED. 1 failed");
        let text = transcript.text();
        assert!(text.len() <= 1_500 + 100, "{}", text.len());
        assert!(text.starts_with("line 0000"), "{text}");
        assert!(text.ends_with("test result: FAILED. 1 failed"), "{text}");
        // One long line cannot take the whole of a small note.
        assert!(text.contains(&format!("{} [... line cut ...]", "y".repeat(375))));
        assert!(!text.contains(&"y".repeat(376)));
    }

    #[test]
    fn one_enormous_line_is_cut() {
        let mut transcript = Transcript::default();
        transcript.push(&"é".repeat(NOTE_LINE));
        let text = transcript.text();
        assert!(text.len() < NOTE_LINE + 40);
        assert!(text.ends_with("[... line cut ...]"));
    }

    #[test]
    fn a_key_across_two_pieces_of_a_line_is_in_neither() {
        let key: String = (0..100).map(|n| format!("K{n:04}")).collect();
        // The first piece ends in the key when it is given out.
        let start = format!("{}{}", ".".repeat(16_300), &key[..200]);
        let mut reader = Reader::default();
        let mut transcript = Transcript::default();
        for bytes in [start.as_str(), &key[200..], "!\nnext\n"] {
            let (lines, _) = reader.read(bytes.as_bytes());
            transcript.take(&lines, reader.is_mid_line());
        }
        assert_eq!(transcript.text().lines().count(), 3);
        assert!(transcript.text().contains("K0099!"));
        let text = transcript.without(&Secrets::new([key])).text();
        assert!(text.ends_with("\n[redacted]!\nnext"), "{text}");
        assert!(!text.contains('K'), "{text}");
    }

    #[test]
    fn the_note_says_what_ran_what_it_printed_and_how_it_ended() {
        let mut transcript = Transcript::default();
        transcript.push("error: nope");
        transcript.push("");
        let said = note("cargo test", &transcript, &Ending::Exited(Some(101)));
        assert_eq!(
            said,
            Some(format!(
                "{NOTE_OPENING}\n$ cargo test\nerror: nope\n[exit code 101]"
            ))
        );
        let silent = note("true", &Transcript::default(), &Ending::Stopped).unwrap_or_default();
        assert!(silent.contains("\n(no output)\n[I stopped it"), "{silent}");
        // A command that never ran leaves nothing to tell the model.
        let nothing = Transcript::default();
        assert_eq!(note("ls", &nothing, &Ending::Busy), None);
        assert_eq!(note("ls", &nothing, &Ending::Failed("no".into())), None);
    }

    fn transcript(printed: &str) -> Transcript {
        let mut transcript = Transcript::default();
        for line in printed.lines() {
            transcript.push(line);
        }
        transcript
    }

    #[test]
    fn a_note_reads_back_as_what_ran_what_it_printed_and_how_it_ended() {
        let endings = [
            Ending::Exited(Some(0)),
            Ending::Exited(Some(-1)),
            Ending::Exited(None),
            Ending::Stopped,
            Ending::NeedsTerminal,
        ];
        let commands = ["ls -la", "for x in a b; do\n  echo $x\ndone"];
        // Output can look like any part of the note.
        let outputs = [
            "",
            "one",
            "\nafter a blank\n\nline",
            "$ ls\n[a command of 2 lines]\n[exit code 7]",
        ];
        for ending in &endings {
            for command in commands {
                for printed in outputs {
                    let noted = note(command, &transcript(printed), ending).expect("a note");
                    let ran = read(&noted).expect("a command's note");
                    assert_eq!(ran.command, command, "{noted}");
                    assert_eq!(ran.printed, printed, "{noted}");
                    assert_eq!(ran.ending.as_ref(), Some(ending), "{noted}");
                }
            }
        }
        assert_eq!(read("I ran the tests myself."), None);
        assert_eq!(read(""), None);
    }

    #[test]
    fn a_note_that_was_cut_says_no_more_than_it_has() {
        let noted = note("cat log", &transcript("one\ntwo"), &Ending::Stopped).expect("a note");
        let kept = &noted[..noted.find("two").expect("the second line")];
        let ran = read(&format!("{kept}{NOTE_CUT}")).expect("a command's note");
        assert_eq!(ran.command, "cat log");
        assert_eq!(ran.printed, format!("one\n{NOTE_CUT}"));
        assert_eq!(ran.ending, None);
    }

    #[test]
    fn a_command_read_back_shows_as_a_terminal_does() {
        let noted = note("true", &transcript(""), &Ending::Exited(Some(0))).expect("a note");
        let ran = read(&noted).expect("a command's note");
        assert_eq!(ran.to_string(), "$ true\n(no output)\n[exit code 0]");
    }
}
