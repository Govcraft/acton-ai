//! What a finished tool call is worth showing.
//!
//! A tool's result is written for the model: a whole file, every match, a
//! JSON object. A person watching wants to know that it happened and how it
//! went, in a few words on the call's own line: how many lines were read,
//! how many matches were found, what an edit changed. Only what is worth
//! reading goes underneath: the diff of an edit, the end of a command's
//! output, the reason for a failure.
//!
//! Results are told apart by their shape, not by the tool's name, so a tool
//! from an MCP server that answers like `bash` or returns a `diff` is shown
//! the same way as the built-in one.

use serde_json::Value;

use super::ansi::Shown;
use super::text::{count, truncate, Line, Tone};

/// The most rows of a diff shown under an edit.
const DIFF_ROWS: usize = 16;
/// The most rows of a command's output shown under it. The model is told
/// this number, in [`super::SCREEN_NOTE`]: it is what the person sees.
const OUTPUT_ROWS: usize = 5;
/// The most characters of the reason a call failed.
const REASON_CHARS: usize = 400;

/// Why a call failed, without the words every failure starts with.
fn reason(said: &str) -> &str {
    said.split_once("execution failed: ")
        .map_or(said, |(_, why)| why)
}

/// A finished call, as the screen shows it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct View {
    /// Whether the call counts as failed. A command that ran and exited
    /// with an error did, although the tool itself worked.
    pub failed: bool,
    /// A few words for the end of the call's line. May be empty.
    pub note: String,
    /// Rows to show under the line.
    pub body: Vec<Line>,
    /// Whether the rows are a sentence, to be wrapped, and not output or a
    /// diff, which are cut at the window's edge.
    pub prose: bool,
    /// Everything there was to show, a line of it to a row, when the rows
    /// under the line leave some of it out. The screen keeps it for the
    /// person to open.
    pub whole: Option<Vec<Line>>,
}

/// What to show of a call that was made with `args` and ended with
/// `summary` and, when it worked, `output`.
pub(crate) fn view(args: &Value, success: bool, summary: &str, output: Option<&Value>) -> View {
    if !success {
        // The reason in full when there is one: the summary is cut short.
        let said = output.and_then(Value::as_str).unwrap_or(summary);
        return View {
            failed: true,
            note: String::new(),
            body: one_row(reason(said), Tone::Bad)
                .into_iter()
                .map(|row| Line::of(Tone::Bad, truncate(&row.text(), REASON_CHARS)))
                .collect(),
            prose: true,
            whole: None,
        };
    }
    match output {
        Some(Value::Object(fields)) => {
            of_fields(args, fields).unwrap_or_else(|| View::of_body(one_row(summary, Tone::Dim)))
        }
        Some(Value::String(text)) => of_text(text),
        _ => View::of_body(one_row(summary, Tone::Dim)),
    }
}

impl View {
    fn of_note(note: impl Into<String>) -> Self {
        Self {
            note: note.into(),
            ..Self::default()
        }
    }

    fn of_body(body: Vec<Line>) -> Self {
        Self {
            body,
            ..Self::default()
        }
    }
}

type Fields = serde_json::Map<String, Value>;

fn of_fields(args: &Value, fields: &Fields) -> Option<View> {
    let number = |key: &str| fields.get(key).and_then(Value::as_u64);
    let text = |key: &str| fields.get(key).and_then(Value::as_str);
    let list = |key: &str| fields.get(key).and_then(Value::as_array);
    let cut_short = fields.get("truncated").and_then(Value::as_bool) == Some(true);

    // An edit: what changed.
    if let Some(diff) = text("diff").and_then(Diff::read) {
        return Some(View {
            failed: false,
            note: format!("+{} −{}", diff.added, diff.removed),
            body: diff.rows(DIFF_ROWS),
            whole: (diff.rows.len() > DIFF_ROWS).then(|| diff.rows(usize::MAX)),
            ..View::default()
        });
    }
    // A command: how it ended and the end of what it printed.
    if let Some(code) = fields.get("exit_code").and_then(Value::as_i64) {
        let failed = code != 0;
        let out = text("stdout").unwrap_or_default();
        let err = text("stderr").unwrap_or_default();
        let printed = if out.trim().is_empty() || (failed && !err.trim().is_empty()) {
            err
        } else {
            out
        };
        let (body, cut) = excerpt(printed);
        // What the other stream said is not under the line at all.
        let more_elsewhere = !out.trim().is_empty() && !err.trim().is_empty();
        return Some(View {
            failed,
            note: if failed {
                format!("exit {code}")
            } else {
                String::new()
            },
            body,
            whole: (cut || more_elsewhere).then(|| printed_whole(out, err)),
            ..View::default()
        });
    }
    // A file read: how much of it.
    if let (Some(total), Some(first), Some(last)) = (
        number("total_lines"),
        number("start_line"),
        number("end_line"),
    ) {
        let read = (last + 1).saturating_sub(first);
        return Some(View::of_note(if read >= total {
            lines(total)
        } else {
            format!("lines {first}–{last} of {}", count(total))
        }));
    }
    // A file written: how much.
    if let Some(bytes) = number("bytes_written") {
        let written = args.get("content").and_then(Value::as_str);
        return Some(View::of_note(match written {
            Some(content) => format!(
                "{} · {}",
                lines(content.lines().count() as u64),
                size(bytes)
            ),
            None => size(bytes),
        }));
    }
    // A search: how much was found.
    if let Some(matches) = list("matches") {
        let found = matches.len() as u64;
        let mut files: Vec<&str> = matches
            .iter()
            .filter_map(|found| found.get("file").and_then(Value::as_str))
            .collect();
        let in_files = !files.is_empty();
        files.sort_unstable();
        files.dedup();
        let what = match (found, in_files) {
            (0, _) => "nothing found".to_string(),
            (1, true) => "1 match".to_string(),
            (n, true) => format!(
                "{} matches in {}",
                count(n),
                plural(files.len() as u64, "file")
            ),
            (n, false) => plural(n, "file"),
        };
        return Some(View::of_note(if cut_short {
            format!("{what}, and more")
        } else {
            what
        }));
    }
    if let Some(entries) = list("entries") {
        return Some(View::of_note(match entries.len() as u64 {
            0 => "empty".to_string(),
            n => plural(n, "entry"),
        }));
    }
    // A page fetched: its status and size.
    if let Some(status) = number("status_code") {
        return Some(View {
            failed: status >= 400,
            note: match number("body_length") {
                Some(bytes) => format!("{status} · {}", size(bytes)),
                None => status.to_string(),
            },
            body: Vec::new(),
            ..View::default()
        });
    }
    if let Some(answer) = text("formatted") {
        return Some(View::of_note(format!("= {answer}")));
    }
    // Saved facts looked up: how many.
    if let (Some(facts), Some(_)) = (list("facts"), number("found")) {
        return Some(View::of_note(match facts.len() as u64 {
            0 => "nothing found".to_string(),
            n => plural(n, "fact"),
        }));
    }
    // A fact saved, corrected or forgotten: which one, and what it says
    // now, since that is what later chats will be told.
    if let (Some(done), Some(id), Some(content)) = (text("result"), text("id"), text("content")) {
        return Some(View {
            note: format!("{done} [{id}]"),
            body: one_row(content, Tone::Dim),
            prose: true,
            ..View::default()
        });
    }
    None
}

/// Plain text: itself when it is a few words, its first line otherwise.
fn of_text(text: &str) -> View {
    let mut rows = text.lines().filter(|row| !row.trim().is_empty());
    let Some(first) = rows.next() else {
        return View::default();
    };
    let more = rows.count();
    if more == 0 && first.chars().count() <= 40 {
        return View::of_note(first.trim());
    }
    View {
        failed: false,
        note: if more == 0 {
            String::new()
        } else {
            format!("{} · {OPENS_ALL}", lines(more as u64 + 1))
        },
        body: one_row(first, Tone::Dim),
        whole: (more > 0).then(|| printed_whole(text, "")),
        ..View::default()
    }
}

/// `text` on one row, with runs of white space closed up.
fn one_row(text: &str, tone: Tone) -> Vec<Line> {
    let row = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if row.is_empty() {
        Vec::new()
    } else {
        vec![Line::of(tone, row)]
    }
}

/// The start and the end of what a command printed: the end is where a
/// test run or a build says how it went.
fn excerpt(printed: &str) -> (Vec<Line>, bool) {
    // Every line is read, also those left out below: a colour the command
    // turned on in one of them still holds in the lines that are shown.
    let mut shown = Shown::default();
    let mut rows: Vec<Line> = printed
        .lines()
        .map(|row| shown.line(row.trim_end(), Tone::Dim))
        .filter(|row| !row.text().trim().is_empty())
        .collect();
    if rows.len() <= OUTPUT_ROWS {
        return (rows, false);
    }
    let tail = OUTPUT_ROWS - 2;
    let left_out = rows.len() - 1 - tail;
    let end = rows.split_off(rows.len() - tail);
    rows.truncate(1);
    rows.push(Line::dim(more_lines(left_out)));
    rows.extend(end);
    (rows, true)
}

/// Everything a command printed, a line to a row, in the colours it
/// printed. What it wrote as errors follows what it wrote as output, under
/// a row that says so.
fn printed_whole(out: &str, err: &str) -> Vec<Line> {
    let read = |printed: &str| -> Vec<Line> {
        let mut shown = Shown::default();
        printed
            .trim_end()
            .lines()
            .map(|row| shown.line(row.trim_end(), Tone::Plain))
            .collect()
    };
    let mut rows = Vec::new();
    if !out.trim().is_empty() {
        rows.extend(read(out));
    }
    if !err.trim().is_empty() {
        if !rows.is_empty() {
            rows.push(Line::new());
            rows.push(Line::dim("stderr"));
        }
        rows.extend(read(err));
    }
    rows
}

fn lines(n: u64) -> String {
    plural(n, "line")
}

/// How the person gets to what a row left out, said on that row.
pub(crate) const OPENS_ALL: &str = "ctrl+o shows all";

/// The row that stands for `n` rows left out.
fn more_lines(n: usize) -> String {
    match n {
        1 => format!("… 1 more line · {OPENS_ALL}"),
        n => format!("… {} more lines · {OPENS_ALL}", count(n as u64)),
    }
}

fn plural(n: u64, what: &str) -> String {
    match (n, what) {
        (1, _) => format!("1 {what}"),
        (_, "entry") => format!("{} entries", count(n)),
        _ => format!("{} {what}s", count(n)),
    }
}

fn size(bytes: u64) -> String {
    match bytes {
        0..=999 => format!("{bytes} B"),
        1_000..=999_999 => format!("{:.1} kB", bytes as f64 / 1_000.0),
        _ => format!("{:.1} MB", bytes as f64 / 1_000_000.0),
    }
}

/// A unified diff, read back into rows.
#[derive(Debug, PartialEq, Eq)]
struct Diff {
    added: usize,
    removed: usize,
    rows: Vec<Row>,
}

#[derive(Debug, PartialEq, Eq)]
enum Row {
    /// Lines were left out between this place and the last.
    Gap,
    Same(usize, String),
    Removed(usize, String),
    Added(usize, String),
}

impl Diff {
    /// `None` when `text` is not a unified diff with something in it.
    fn read(text: &str) -> Option<Self> {
        let mut diff = Self {
            added: 0,
            removed: 0,
            rows: Vec::new(),
        };
        // The number of the next line on each side, once a hunk has begun.
        let mut at: Option<(usize, usize)> = None;
        for row in text.lines() {
            if let Some(header) = row.strip_prefix("@@ ") {
                let mut starts = header.split(' ').map(|range| {
                    range
                        .trim_start_matches(['-', '+'])
                        .split(',')
                        .next()
                        .and_then(|start| start.parse::<usize>().ok())
                });
                let (old, new) = (starts.next()??, starts.next()??);
                if at.is_some() {
                    diff.rows.push(Row::Gap);
                }
                at = Some((old, new));
                continue;
            }
            let Some((old, new)) = at.as_mut() else {
                continue;
            };
            if let Some(line) = row.strip_prefix('-') {
                diff.rows.push(Row::Removed(*old, line.to_string()));
                diff.removed += 1;
                *old += 1;
            } else if let Some(line) = row.strip_prefix('+') {
                diff.rows.push(Row::Added(*new, line.to_string()));
                diff.added += 1;
                *new += 1;
            } else if let Some(line) = row.strip_prefix(' ') {
                diff.rows.push(Row::Same(*new, line.to_string()));
                *old += 1;
                *new += 1;
            }
        }
        (diff.added + diff.removed > 0).then_some(diff)
    }

    /// The diff as at most `most` rows, each with its line number.
    fn rows(&self, most: usize) -> Vec<Line> {
        let widest = self
            .rows
            .iter()
            .map(|row| match row {
                Row::Gap => 0,
                Row::Same(n, _) | Row::Removed(n, _) | Row::Added(n, _) => *n,
            })
            .max()
            .unwrap_or(0)
            .to_string()
            .len();
        let numbered = |n: &usize| Line::dim(format!("{n:>widest$} "));
        let mut shown: Vec<Line> = self
            .rows
            .iter()
            .take(most)
            .map(|row| match row {
                Row::Gap => Line::dim(format!("{:>widest$} ", "⋮")),
                Row::Same(n, text) => numbered(n).with(Tone::Plain, format!("  {text}")),
                Row::Removed(n, text) => numbered(n).with(Tone::Bad, format!("- {text}")),
                Row::Added(n, text) => numbered(n).with(Tone::Good, format!("+ {text}")),
            })
            .collect();
        if self.rows.len() > most {
            shown.push(Line::dim(more_lines(self.rows.len() - most)));
        }
        shown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shown(args: Value, output: Value) -> (bool, String, Vec<String>) {
        let view = view(&args, true, "summary", Some(&output));
        (
            view.failed,
            view.note,
            view.body.iter().map(Line::text).collect(),
        )
    }

    fn note(output: Value) -> String {
        let (failed, note, body) = shown(json!({}), output);
        assert!(!failed);
        assert!(body.is_empty(), "{body:?}");
        note
    }

    #[test]
    fn a_file_read_says_how_many_lines_not_what_they_were() {
        let whole = json!({
            "content": "1 def mean(xs):\n2     return sum(xs) / len(xs)\n",
            "total_lines": 2, "start_line": 1, "end_line": 2, "truncated": false
        });
        assert_eq!(note(whole), "2 lines");
        let part = json!({
            "content": "…", "total_lines": 4200, "start_line": 100, "end_line": 180,
            "truncated": true
        });
        assert_eq!(note(part), "lines 100–180 of 4.2k");
        let one = json!({ "content": "x", "total_lines": 1, "start_line": 1, "end_line": 1 });
        assert_eq!(note(one), "1 line");
    }

    #[test]
    fn a_fact_saved_or_looked_up_says_which_and_how_many() {
        let (failed, note, body) = shown(
            json!({ "content": "tests need  nextest" }),
            json!({
                "result": "saved", "id": "7z7s0y", "content": "Tests need nextest",
                "saved": "2026-12-25 21:45:42", "saved_by": "model"
            }),
        );
        assert!(!failed);
        assert_eq!(note, "saved [7z7s0y]");
        // The fact as it was stored, which is not always as it was sent.
        assert_eq!(body, ["Tests need nextest"]);

        let found = json!({
            "facts": [{ "id": "7z7s0y", "content": "Tests need nextest" }],
            "found": 1, "saved_in_project": 12
        });
        assert_eq!(self::note(found), "1 fact");
        let none = json!({ "facts": [], "found": 0, "saved_in_project": 12 });
        assert_eq!(self::note(none), "nothing found");
    }

    #[test]
    fn an_edit_shows_its_diff_with_line_numbers() {
        let diff = "--- calc.py\n+++ calc.py\n@@ -9,5 +9,7 @@\n     xs = sorted(xs)\n     n = len(xs)\n\
                    -    return xs[n // 2]\n+    if n % 2 == 0:\n+        return (xs[n // 2 - 1] + xs[n // 2]) / 2\n\
                    +    return xs[n // 2]\n \n";
        let (failed, note, body) = shown(
            json!({ "path": "calc.py" }),
            json!({ "success": true, "path": "calc.py", "replacements": 1, "diff": diff }),
        );
        assert!(!failed);
        assert_eq!(note, "+3 −1");
        assert_eq!(
            body,
            [
                " 9       xs = sorted(xs)",
                "10       n = len(xs)",
                "11 -     return xs[n // 2]",
                "11 +     if n % 2 == 0:",
                "12 +         return (xs[n // 2 - 1] + xs[n // 2]) / 2",
                "13 +     return xs[n // 2]",
                "14   ",
            ]
        );
    }

    #[test]
    fn the_changed_rows_of_a_diff_are_coloured() {
        let diff = Diff::read("@@ -1 +1 @@\n-old\n+new\n").expect("a diff");
        let rows = diff.rows(10);
        assert_eq!(rows[0].0[1].tone, Tone::Bad);
        assert_eq!(rows[1].0[1].tone, Tone::Good);
    }

    #[test]
    fn a_long_diff_is_cut_and_says_how_much_is_left() {
        let mut diff = String::from("--- a\n+++ a\n@@ -1,30 +1,30 @@\n");
        for n in 0..30 {
            diff.push_str(&format!("-old {n}\n+new {n}\n"));
        }
        let (_, note, body) = shown(json!({}), json!({ "diff": diff }));
        assert_eq!(note, "+30 −30");
        assert_eq!(body.len(), DIFF_ROWS + 1);
        assert_eq!(body[DIFF_ROWS], "… 44 more lines · ctrl+o shows all");
        let kept = whole(json!({ "diff": diff })).expect("the whole diff");
        assert_eq!(kept.len(), 60);
    }

    #[test]
    fn places_far_apart_in_a_diff_are_set_apart() {
        let diff = "@@ -1,1 +1,1 @@\n-a\n+b\n@@ -90,1 +90,1 @@\n-c\n+d\n";
        let (_, _, body) = shown(json!({}), json!({ "diff": diff }));
        assert_eq!(body, [" 1 - a", " 1 + b", " ⋮ ", "90 - c", "90 + d"]);
    }

    #[test]
    fn a_diff_field_that_is_no_diff_falls_back_to_the_summary() {
        let (_, note, body) = shown(json!({}), json!({ "diff": "nothing changed" }));
        assert_eq!(note, "");
        assert_eq!(body, ["summary"]);
    }

    #[test]
    fn a_command_shows_the_end_of_what_it_printed() {
        let (failed, note, body) = shown(
            json!({ "command": "pytest -q" }),
            json!({
                "exit_code": 0, "stdout": "..                    [100%]\n\n2 passed in 0.01s\n",
                "stderr": "", "success": true, "truncated": false
            }),
        );
        assert!(!failed);
        assert_eq!(note, "");
        assert_eq!(body, ["..                    [100%]", "2 passed in 0.01s"]);
    }

    #[test]
    fn long_output_keeps_its_first_row_and_its_last_rows() {
        let printed: String = (1..=40).map(|n| format!("row {n}\n")).collect();
        let (_, _, body) = shown(json!({}), json!({ "exit_code": 0, "stdout": printed }));
        assert_eq!(
            body,
            [
                "row 1",
                "… 36 more lines · ctrl+o shows all",
                "row 38",
                "row 39",
                "row 40"
            ]
        );
    }

    fn whole(output: Value) -> Option<Vec<String>> {
        view(&json!({}), true, "summary", Some(&output))
            .whole
            .map(|rows| rows.iter().map(Line::text).collect())
    }

    #[test]
    fn output_shown_in_part_is_kept_whole_for_the_person_to_open() {
        let printed: String = (1..=40).map(|n| format!("row {n}\n")).collect();
        let kept = whole(json!({ "exit_code": 0, "stdout": printed })).expect("kept");
        assert_eq!(kept.len(), 40);
        assert_eq!(kept[19], "row 20");
        // Output shown whole has nothing more to open.
        assert_eq!(
            whole(json!({ "exit_code": 0, "stdout": "one\ntwo\n" })),
            None
        );
        assert_eq!(whole(json!("a few words")), None);
        assert_eq!(
            whole(json!("first line\nsecond\n\nthird")),
            Some(vec![
                "first line".to_string(),
                "second".to_string(),
                String::new(),
                "third".to_string()
            ])
        );
    }

    #[test]
    fn what_a_command_wrote_as_errors_is_kept_under_what_it_printed() {
        let kept = whole(json!({
            "exit_code": 0, "stdout": "built\n", "stderr": "warning: unused\n"
        }))
        .expect("the errors are not under the line");
        assert_eq!(kept, ["built", "", "stderr", "warning: unused"]);
    }

    #[test]
    fn kept_output_keeps_its_colours_and_its_empty_lines() {
        let rows = view(
            &json!({}),
            true,
            "summary",
            Some(&json!({
                "exit_code": 0,
                "stdout": "\u{1b}[31mBLINKY\n one\n\n two\u{1b}[0m\nthree\nfour\nfive\nsix\n"
            })),
        )
        .whole
        .expect("kept");
        assert_eq!(rows.len(), 8);
        assert!(matches!(rows[0].0[0].tone, Tone::Shown(_)), "{:?}", rows[0]);
        assert_eq!(rows[2].text(), "");
        // The colour holds across the empty line, as on a terminal.
        assert!(matches!(rows[3].0[0].tone, Tone::Shown(_)), "{:?}", rows[3]);
        assert_eq!(rows[4].0[0].tone, Tone::Plain);
    }

    #[test]
    fn a_command_that_exits_with_an_error_counts_as_failed() {
        let (failed, note, body) = shown(
            json!({}),
            json!({
                "exit_code": 2, "stdout": "collected 0 items\n",
                "stderr": "ERROR: file not found: tests/\n", "success": false
            }),
        );
        assert!(failed);
        assert_eq!(note, "exit 2");
        assert_eq!(body, ["ERROR: file not found: tests/"]);
    }

    #[test]
    fn a_command_keeps_its_colours_and_nothing_else_it_sent_the_terminal() {
        let (_, _, body) = shown(
            json!({}),
            json!({
                "exit_code": 0,
                "stdout": "\u{1b}[31mRed\u{1b}[0m \u{1b}[2J\u{1b}]0;title\u{7}and plain\n",
                "stderr": ""
            }),
        );
        assert_eq!(body, ["Red and plain"]);
    }

    #[test]
    fn a_colour_set_in_a_line_left_out_still_holds_below_it() {
        let mut printed = String::from("first\n\u{1b}[32m");
        for n in 0..40 {
            printed.push_str(&format!("row {n}\n"));
        }
        let view = view(
            &json!({}),
            true,
            "",
            Some(&json!({ "exit_code": 0, "stdout": printed })),
        );
        let last = view.body.last().expect("a row");
        assert_eq!(last.text(), "row 39");
        assert!(matches!(last.0[0].tone, Tone::Shown(_)), "{last:?}");
    }

    #[test]
    fn a_failed_command_with_nothing_on_stderr_shows_its_output() {
        let (failed, _, body) = shown(
            json!({}),
            json!({ "exit_code": 1, "stdout": "1 failed\n", "stderr": "" }),
        );
        assert!(failed);
        assert_eq!(body, ["1 failed"]);
    }

    #[test]
    fn a_write_says_how_much_was_written() {
        let (_, note, body) = shown(
            json!({ "path": "notes.md", "content": "one\ntwo\nthree\n" }),
            json!({ "success": true, "path": "notes.md", "bytes_written": 14 }),
        );
        assert_eq!(note, "3 lines · 14 B");
        assert!(body.is_empty());
        assert_eq!(note_of_bytes(2_400), "2.4 kB");
        assert_eq!(note_of_bytes(3_100_000), "3.1 MB");
    }

    fn note_of_bytes(bytes: u64) -> String {
        note(json!({ "bytes_written": bytes }))
    }

    #[test]
    fn a_search_says_how_much_it_found() {
        let grep = json!({
            "matches": [
                { "file": "a.rs", "line": 1, "content": "x" },
                { "file": "a.rs", "line": 9, "content": "x" },
                { "file": "b.rs", "line": 2, "content": "x" },
            ],
            "count": 3, "files_searched": 40, "truncated": false
        });
        assert_eq!(note(grep), "3 matches in 2 files");
        let glob = json!({ "matches": ["a.rs", "b.rs"], "count": 2, "truncated": true });
        assert_eq!(note(glob), "2 files, and more");
        assert_eq!(note(json!({ "matches": [], "count": 0 })), "nothing found");
        assert_eq!(
            note(json!({ "path": ".", "entries": [{}, {}, {}], "count": 3 })),
            "3 entries"
        );
    }

    #[test]
    fn a_fetch_says_its_status_and_a_calculation_its_answer() {
        assert_eq!(
            note(json!({ "status_code": 200, "body": "…", "body_length": 12_345 })),
            "200 · 12.3 kB"
        );
        let (failed, note, _) = shown(json!({}), json!({ "status_code": 404, "body_length": 9 }));
        assert!(failed);
        assert_eq!(note, "404 · 9 B");
        assert_eq!(
            self::note(json!({ "result": 4.0, "formatted": "4" })),
            "= 4"
        );
    }

    #[test]
    fn a_short_text_is_the_note_and_a_long_one_shows_its_first_line() {
        assert_eq!(note(json!("done")), "done");
        let (_, note, body) = shown(json!({}), json!("first line\nsecond\n\nthird"));
        assert_eq!(note, "3 lines · ctrl+o shows all");
        assert_eq!(body, ["first line"]);
    }

    #[test]
    fn a_result_of_no_known_shape_shows_the_summary_it_came_with() {
        let (failed, note, body) = shown(json!({}), json!({ "weather": "sunny" }));
        assert!(!failed);
        assert_eq!(note, "");
        assert_eq!(body, ["summary"]);
    }

    #[test]
    fn a_failed_call_shows_its_whole_reason_without_the_stock_words() {
        let view = view(
            &json!({}),
            false,
            "sandbox error: tool 'edit_file' execution failed: old_string not fo…",
            Some(&json!(
                "sandbox error: tool 'edit_file' execution failed: old_string not found in file"
            )),
        );
        assert!(view.failed && view.prose);
        assert_eq!(view.body[0].text(), "old_string not found in file");
    }

    #[test]
    fn a_failed_call_shows_why() {
        let view = view(&json!({}), false, "path is\n  outside the project", None);
        assert!(view.failed);
        assert_eq!(view.body[0].text(), "path is outside the project");
        assert_eq!(view.body[0].0[0].tone, Tone::Bad);
    }
    #[test]
    fn the_model_is_told_how_much_of_a_commands_output_the_person_sees() {
        let told = format!("more than {OUTPUT_ROWS} lines");
        for note in [
            crate::cli::chat_ui::SCREEN_NOTE,
            crate::cli::chat_ui::PLAIN_SCREEN_NOTE,
        ] {
            assert!(
                note.contains(&told),
                "the note to the model must say {told:?}"
            );
            assert!(note.contains("Ctrl+O"));
        }
    }
}
