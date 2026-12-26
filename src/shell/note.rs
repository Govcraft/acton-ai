//! What the conversation keeps of a command: a note the model reads with the
//! person's next message.

use std::collections::VecDeque;

use super::{Ending, Shared, NOTE_OPENING};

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
    head: Vec<String>,
    head_bytes: usize,
    head_full: bool,
    tail: VecDeque<String>,
    tail_bytes: usize,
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
            lines: 0,
            left_out: 0,
        }
    }

    pub(super) fn push(&mut self, line: &str) {
        self.lines += 1;
        let line = clipped(line.trim_end(), self.line_most);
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

    fn text(&self) -> String {
        let mut rows: Vec<String> = self.head.clone();
        if self.left_out > 0 {
            rows.push(format!(
                "[... {} {} left out ...]",
                self.left_out,
                if self.left_out == 1 { "line" } else { "lines" }
            ));
        }
        rows.extend(self.tail.iter().cloned());
        // Blank lines at the end say nothing.
        while rows.last().is_some_and(|row| row.is_empty()) {
            rows.pop();
        }
        rows.join("\n")
    }
}

/// A line cut to `most` bytes, which is what the model is given of one.
fn clipped(line: &str, most: usize) -> String {
    if line.len() <= most {
        return line.to_string();
    }
    let mut end = most;
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} [... line cut ...]", &line[..end])
}

/// What the conversation keeps of a command, or `None` when it never ran.
pub(super) fn note(command: &str, transcript: &Transcript, ending: &Ending) -> Option<String> {
    let ended = match ending {
        Ending::Exited(Some(code)) => format!("[exit code {code}]"),
        Ending::Exited(None) => "[ended by a signal]".to_string(),
        Ending::Stopped => "[I stopped it before it finished]".to_string(),
        Ending::NeedsTerminal => {
            "[stopped: it needs a whole terminal, which it does not have here]".to_string()
        }
        Ending::Busy | Ending::Failed(_) => return None,
    };
    let printed = transcript.text();
    let printed = if printed.is_empty() {
        "(no output)"
    } else {
        printed.as_str()
    };
    Some(format!("{NOTE_OPENING}\n$ {command}\n{printed}\n{ended}"))
}

#[cfg(test)]
mod tests {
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
}
