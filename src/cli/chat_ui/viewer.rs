//! A command's whole output, or a whole call, over the whole window.
//!
//! Under a command's line the chat shows the start and the end of what it
//! printed, so that a build or a test run does not push the conversation
//! off the screen. The rest is kept, and one key shows all of it: the
//! window is given over to the output, which scrolls under the keys a
//! pager has, and the same key or Esc gives the window back to the chat as
//! it was.
//!
//! A call too long for its approval question is opened the same way, so
//! that nobody has to allow what they could not read. So is a change the
//! model proposes to a setting.
//!
//! The chat's lines are ordinary lines of the terminal. Once written they
//! are the terminal's, to scroll, select and search, and the chat cannot
//! open one of them in place. So the output is shown on the terminal's
//! other screen, the one a pager or an editor draws on, and nothing in the
//! scrollback is touched.
//!
//! This is the view's state and what each key does to it, with no terminal
//! in it. The screen owns it, and the painter draws its rows.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::text::{Line, Tone};

/// Something the chat left partly unshown, kept for the person to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Kept {
    /// The line the chat printed for it: the tool and what it was given.
    pub title: Line,
    /// All of it, a line to a row.
    pub rows: Vec<Line>,
    /// The question this is all of. `None` for an output.
    pub asked: Option<AllOf>,
}

/// What a question that shows only part of itself can be opened to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllOf {
    /// The question's ticket.
    pub ticket: u64,
    /// What it is called on the screen.
    pub called: &'static str,
}

impl Kept {
    /// How much text it holds.
    pub(crate) fn bytes(&self) -> usize {
        self.rows
            .iter()
            .flat_map(|row| row.0.iter())
            .map(|span| span.text.len())
            .sum()
    }
}

/// What a key in the view asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Did {
    /// Nothing that ends the view.
    Stayed,
    /// Give the window back to the chat.
    Closed,
    /// Give it back, and add the output shown to the chat's own lines.
    Printed,
}

/// Which output is open and how far down it the window is.
#[derive(Debug, Default)]
pub(crate) struct Viewer {
    /// Which of the kept outputs, counted from the oldest.
    at: usize,
    /// The first row of it in the window.
    top: usize,
    /// Its rows wrapped to the window, and the output and width they were
    /// wrapped for.
    laid: Vec<Line>,
    laid_for: Option<(usize, usize)>,
}

impl Viewer {
    /// A view of the one at `at`.
    pub(crate) fn of(at: usize) -> Self {
        Self {
            at,
            ..Self::default()
        }
    }

    /// Which output is open.
    pub(crate) fn at(&self) -> usize {
        self.at
    }

    /// The one at `gone` was let go, and every later one is a place nearer
    /// the start. A view of the one let go shows the next.
    pub(crate) fn let_go(&mut self, gone: usize) {
        if gone < self.at {
            self.at -= 1;
            self.laid_for = self.laid_for.map(|(_, width)| (self.at, width));
        } else if gone == self.at {
            self.top = 0;
            self.laid_for = None;
        }
    }

    /// One key, in a window `width` by `height`.
    pub(crate) fn key(&mut self, key: KeyEvent, kept: &[Kept], width: usize, height: usize) -> Did {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let page = body_rows(height);
        self.lay(kept, text_room(width));
        let last = self.laid.len().saturating_sub(page);
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => return Did::Closed,
            KeyCode::Char('o' | 'c' | 'd') if control => return Did::Closed,
            KeyCode::Char('p') if !control => return Did::Printed,
            KeyCode::Up | KeyCode::Char('k') => self.top = self.top.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') | KeyCode::Enter => self.top += 1,
            KeyCode::PageUp | KeyCode::Char('b') => self.top = self.top.saturating_sub(page),
            KeyCode::PageDown | KeyCode::Char(' ' | 'f') => self.top += page,
            KeyCode::Home | KeyCode::Char('g') => self.top = 0,
            KeyCode::End | KeyCode::Char('G') => self.top = last,
            KeyCode::Left | KeyCode::Char('h' | '[') => self.turn_to(self.at.checked_sub(1)),
            KeyCode::Right | KeyCode::Char('l' | ']') => {
                self.turn_to((self.at + 1 < kept.len()).then_some(self.at + 1));
            }
            _ => {}
        }
        self.top = self.top.min(last);
        Did::Stayed
    }

    fn turn_to(&mut self, at: Option<usize>) {
        if let Some(at) = at {
            self.at = at;
            self.top = 0;
        }
    }

    /// Wraps the open output to `width` columns, unless that is done.
    fn lay(&mut self, kept: &[Kept], width: usize) {
        self.at = self.at.min(kept.len().saturating_sub(1));
        if self.laid_for == Some((self.at, width)) {
            return;
        }
        self.laid = kept
            .get(self.at)
            .map(|kept| {
                kept.rows
                    .iter()
                    .flat_map(|row| {
                        let rows = row.wrap_with_indent(width.max(1), 0);
                        // An empty line of output is an empty row.
                        if rows.is_empty() {
                            vec![Line::new()]
                        } else {
                            rows
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.laid_for = Some((self.at, width));
    }

    /// The window's rows, `height` of them: what is open, the part of it
    /// in view, and the keys.
    pub(crate) fn rows(&mut self, kept: &[Kept], width: usize, height: usize) -> Vec<Line> {
        let width = width.max(1);
        let room = width.saturating_sub(1).max(1);
        self.lay(kept, text_room(width));
        let page = body_rows(height);
        self.top = self.top.min(self.laid.len().saturating_sub(page));

        let mut rows = Vec::with_capacity(height);
        if height >= 3 {
            let asked = kept.get(self.at).and_then(|kept| kept.asked);
            let which = if let Some(all) = asked {
                all.called.to_string()
            } else if kept.len() > 1 {
                format!("output {} of {}", self.at + 1, kept.len())
            } else {
                String::new()
            };
            let title = kept
                .get(self.at)
                .map(|kept| kept.title.clone())
                .unwrap_or_default();
            rows.push(spread(title, Line::dim(which), room));
        }
        rows.extend(self.laid.iter().skip(self.top).take(page).map(|row| {
            let mut line = Line::plain(" ".repeat(INSET.min(room.saturating_sub(1))));
            line.0.extend(row.0.iter().cloned());
            line.fit(room)
        }));
        while rows.len() + usize::from(height >= 2) < height {
            rows.push(Line::new());
        }
        if height >= 2 {
            let through = (self.top + page).min(self.laid.len());
            let part = if self.laid.is_empty() {
                "nothing was printed".to_string()
            } else {
                format!("lines {}–{through} of {}", self.top + 1, self.laid.len())
            };
            // The keys that fit, the ones needed most first.
            let mut keys = vec!["esc close", "↑↓ scroll", "space page"];
            if kept.len() > 1 {
                keys.push("←→ other output");
            }
            keys.extend(["p print in chat", "g/G ends"]);
            let left = room.saturating_sub(super::text::width(&part) + 2);
            let mut said = String::from(" ");
            for key in keys {
                let more = format!("{}{key}", if said.len() > 1 { " · " } else { " " });
                if super::text::width(&said) + super::text::width(&more) > left {
                    break;
                }
                said.push_str(&more);
            }
            rows.push(spread(Line::dim(said), Line::dim(part), room));
        }
        rows.truncate(height);
        rows
    }
}

/// How far the output is set in from the window's edge, as the chat's own
/// lines are.
const INSET: usize = 2;

/// How wide a row of the output may be in a window `width` columns wide:
/// the last column stays free, as everywhere on this screen, since a row
/// that fills the window makes some terminals wrap.
fn text_room(width: usize) -> usize {
    width.saturating_sub(1 + INSET).max(1)
}

/// How many rows of the window show the output: all but the title and the
/// keys, and at least one.
fn body_rows(height: usize) -> usize {
    height.saturating_sub(2).max(1)
}

/// `left` with `right` at the end of a row `room` columns wide. When both
/// do not fit, `left` is cut and `right` is kept: it says where one is.
fn spread(left: Line, right: Line, room: usize) -> Line {
    let right_wide = right.width();
    if right_wide == 0 {
        return left.fit(room);
    }
    if right_wide + 2 >= room {
        return right.fit(room);
    }
    let mut line = left.fit(room - right_wide - 2);
    let pad = room - right_wide - line.width();
    line.push(Tone::Plain, " ".repeat(pad));
    line.0.extend(right.0);
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn kept(title: &str, lines: usize) -> Kept {
        Kept {
            title: Line::plain(title),
            rows: (1..=lines)
                .map(|n| Line::plain(format!("row {n}")))
                .collect(),
            asked: None,
        }
    }

    fn shown(viewer: &mut Viewer, kept: &[Kept], width: usize, height: usize) -> Vec<String> {
        viewer
            .rows(kept, width, height)
            .iter()
            .map(|row| row.text().trim_end().to_string())
            .collect()
    }

    #[test]
    fn the_window_shows_the_title_the_output_and_the_keys() {
        let kept = [kept("bash  ghosts.sh", 30)];
        let mut viewer = Viewer::of(kept.len() - 1);
        let rows = shown(&mut viewer, &kept, 100, 8);
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[0], "bash  ghosts.sh");
        assert_eq!(
            rows[1..7],
            ["  row 1", "  row 2", "  row 3", "  row 4", "  row 5", "  row 6"]
        );
        assert_eq!(
            rows[7].split("   ").next(),
            Some("  esc close · ↑↓ scroll · space page · p print in chat · g/G ends")
        );
        assert!(rows[7].ends_with("lines 1–6 of 30"), "{rows:?}");
        assert!(!rows[7].contains("other output"), "{rows:?}");
    }

    #[test]
    fn the_keys_of_a_pager_move_through_the_output() {
        let kept = [kept("bash", 30)];
        let mut viewer = Viewer::of(kept.len() - 1);
        let first = |viewer: &mut Viewer| shown(viewer, &kept, 80, 8)[1].trim().to_string();
        for (code, row) in [
            (KeyCode::Down, "row 2"),
            (KeyCode::Char('j'), "row 3"),
            (KeyCode::Char(' '), "row 9"),
            (KeyCode::PageDown, "row 15"),
            (KeyCode::Up, "row 14"),
            (KeyCode::Char('b'), "row 8"),
            (KeyCode::End, "row 25"),
            (KeyCode::Down, "row 25"),
            (KeyCode::Char('g'), "row 1"),
            (KeyCode::Up, "row 1"),
            (KeyCode::Char('G'), "row 25"),
        ] {
            assert_eq!(viewer.key(key(code), &kept, 80, 8), Did::Stayed);
            assert_eq!(first(&mut viewer), row, "after {code:?}");
        }
    }

    #[test]
    fn the_same_key_esc_and_q_close_it_and_p_prints_it() {
        let kept = [kept("bash", 3)];
        let mut viewer = Viewer::of(kept.len() - 1);
        for closing in [
            key(KeyCode::Esc),
            key(KeyCode::Char('q')),
            KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL),
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
        ] {
            assert_eq!(viewer.key(closing, &kept, 80, 8), Did::Closed);
        }
        assert_eq!(
            viewer.key(key(KeyCode::Char('p')), &kept, 80, 8),
            Did::Printed
        );
    }

    #[test]
    fn the_arrows_turn_to_the_outputs_before_and_after() {
        let kept = [kept("first", 3), kept("second", 3), kept("third", 3)];
        let mut viewer = Viewer::of(kept.len() - 1);
        let rows = shown(&mut viewer, &kept, 100, 8);
        assert!(rows[0].starts_with("third"), "{rows:?}");
        assert!(rows[0].ends_with("output 3 of 3"), "{rows:?}");
        assert!(rows[7].contains("←→ other output"), "{rows:?}");
        viewer.key(key(KeyCode::Right), &kept, 100, 8);
        assert_eq!(viewer.at(), 2, "there is none after the newest");
        viewer.key(key(KeyCode::Left), &kept, 100, 8);
        viewer.key(key(KeyCode::Left), &kept, 100, 8);
        viewer.key(key(KeyCode::Left), &kept, 100, 8);
        assert_eq!(viewer.at(), 0);
        assert!(shown(&mut viewer, &kept, 100, 8)[0].starts_with("first"));
    }

    #[test]
    fn a_long_line_wraps_and_an_empty_one_keeps_its_row() {
        let kept = [Kept {
            title: Line::plain("bash"),
            rows: vec![
                Line::plain("abcdefghij".repeat(3)),
                Line::new(),
                Line::plain("end"),
            ],
            asked: None,
        }];
        let mut viewer = Viewer::of(kept.len() - 1);
        let rows = shown(&mut viewer, &kept, 23, 8);
        assert_eq!(
            rows[1..5],
            ["  abcdefghijabcdefghij", "  abcdefghij", "", "  end"]
        );
        // Narrower, and the same lines take more rows.
        let rows = shown(&mut viewer, &kept, 13, 8);
        assert_eq!(rows[1..4], ["  abcdefghij", "  abcdefghij", "  abcdefghij"]);
    }

    #[test]
    fn every_row_fits_the_window_whatever_its_size() {
        let kept = [kept("bash  a-very-long-command --with --many --flags", 40)];
        for (width, height) in [(100, 30), (40, 10), (12, 4), (5, 3), (3, 2), (1, 1)] {
            let mut viewer = Viewer::of(kept.len() - 1);
            let rows = viewer.rows(&kept, width, height);
            assert_eq!(rows.len(), height, "{width}x{height}");
            for row in rows {
                assert!(row.width() <= width, "{width}x{height}: {:?}", row.text());
            }
        }
    }

    #[test]
    fn a_window_made_taller_does_not_leave_the_end_of_the_output_behind() {
        let kept = [kept("bash", 30)];
        let mut viewer = Viewer::of(kept.len() - 1);
        viewer.key(key(KeyCode::End), &kept, 80, 8);
        let rows = shown(&mut viewer, &kept, 80, 20);
        assert_eq!(rows[1], "  row 13");
        assert_eq!(rows[18], "  row 30");
    }
    #[test]
    fn a_narrow_window_names_the_keys_it_has_room_for() {
        let kept = [kept("bash", 30)];
        let mut viewer = Viewer::of(kept.len() - 1);
        let rows = shown(&mut viewer, &kept, 46, 8);
        assert_eq!(rows[7], "  esc close · ↑↓ scroll       lines 1–6 of 30");
        assert_eq!(super::super::text::width(&rows[7]), 45);
    }
}
