//! What is kept of a command's output to be shown.

use crate::shell::OutputLine;
use std::sync::Arc;

/// The most lines of one command's output that are kept.
pub const LINES_MAX: usize = 2_000;

/// The most text of one command's output that is kept, in bytes.
pub const BYTES_MAX: usize = 256 * 1024;

/// What a command printed: its end, when there is more of it than is worth
/// keeping. Cheap to clone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Printed {
    /// The lines, oldest first.
    pub lines: Arc<[Arc<OutputLine>]>,
    /// How many lines before them were let go.
    pub dropped: usize,
}

impl Printed {
    /// The same output with `more` after it.
    ///
    /// The oldest lines go once there are more than [`LINES_MAX`], or more
    /// text than [`BYTES_MAX`]. The newest line always stays, however long
    /// it is.
    #[must_use]
    pub fn followed_by(&self, more: impl IntoIterator<Item = OutputLine>) -> Self {
        let all: Vec<Arc<OutputLine>> = self
            .lines
            .iter()
            .cloned()
            .chain(more.into_iter().map(Arc::new))
            .collect();
        let let_go = all.len() - worth_keeping(&all);
        Self {
            lines: all.into_iter().skip(let_go).collect(),
            dropped: self.dropped + let_go,
        }
    }

    /// Everything that is kept, as text without its looks.
    #[must_use]
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|line| line.text())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// How many of the last of these lines are kept.
fn worth_keeping(lines: &[Arc<OutputLine>]) -> usize {
    let length = |line: &OutputLine| line.spans.iter().map(|span| span.text.len()).sum::<usize>();
    lines
        .iter()
        .rev()
        .take(LINES_MAX)
        .scan(0, |bytes: &mut usize, line| {
            *bytes += length(line);
            Some(*bytes)
        })
        .enumerate()
        .take_while(|(place, bytes)| *place == 0 || *bytes <= BYTES_MAX)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(count: usize) -> impl Iterator<Item = OutputLine> {
        (0..count).map(|number| OutputLine::plain(number.to_string()))
    }

    #[test]
    fn the_oldest_lines_go_and_are_counted() {
        let printed = Printed::default().followed_by(lines(LINES_MAX));
        assert_eq!(printed.dropped, 0);

        let printed = printed.followed_by(lines(3));

        assert_eq!(printed.lines.len(), LINES_MAX);
        assert_eq!(printed.dropped, 3);
        assert_eq!(printed.lines[0].text(), "3");
        assert_eq!(printed.lines[LINES_MAX - 1].text(), "2");
    }

    #[test]
    fn a_line_longer_than_all_that_is_kept_stays_alone() {
        let long = OutputLine::plain("x".repeat(BYTES_MAX + 1));

        let printed = Printed::default().followed_by(lines(2).chain([long]));

        assert_eq!(printed.lines.len(), 1);
        assert_eq!(printed.dropped, 2);
        assert_eq!(printed.text().len(), BYTES_MAX + 1);
    }
}
