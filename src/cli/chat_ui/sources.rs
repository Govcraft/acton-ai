//! The web pages a turn drew on, listed under its answer.
//!
//! An answer says "according to the release notes" whether or not the
//! model opened them. The list is in the program's words, from the turn's
//! tool calls ([`crate::tools::sources`]): which pages were read, which
//! only in part, which would not open. A result the search returned and
//! nobody opened is counted, not listed: a search brings back several, and
//! an excerpt is not a page that was read.
//!
//! Plain data in and lines out. The same list is under the turn when it
//! ends and in `/receipt`, read from the turn's record.

use crate::tools::{HowRead, Source};

use super::text::{truncate, Line, Tone};

/// The widest label, so that the addresses start in one column.
const LABEL: usize = "failed to open".len();

/// The most of a page's title that is shown. A title is the page's own
/// and can run long; the address after it is what the person opens, so
/// the title gives way and the address stays whole.
const TITLE: usize = 60;

/// The block for `sources`, or nothing when the turn used none.
pub(crate) fn lines(sources: &[Source]) -> Vec<Line> {
    if sources.is_empty() {
        return Vec::new();
    }
    let opened: Vec<&Source> = sources
        .iter()
        .filter(|source| source.how != HowRead::ExcerptOnly)
        .collect();
    let excerpts = sources.len() - opened.len();
    if opened.is_empty() {
        return vec![Line::dim(format!(
            "  Sources: no page was opened · {}",
            seen_as_excerpts(excerpts)
        ))];
    }
    let mut lines = vec![Line::dim("  Sources")];
    for source in opened {
        let tone = if source.how == HowRead::FailedToOpen {
            Tone::Bad
        } else {
            Tone::Dim
        };
        let mut line = Line::plain("    ").with(tone, format!("{:<LABEL$}  ", source.how.label()));
        // A title is the page's own text: only what can be shown on a line.
        let title = source
            .title
            .as_deref()
            .map(|title| title.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|title| !title.is_empty())
            .map(|title| truncate(&title, TITLE));
        if let Some(title) = title {
            line.push(Tone::Plain, title);
            line.push(Tone::Dim, " · ");
        }
        line.push(Tone::Dim, source.url.clone());
        lines.push(line);
    }
    if excerpts > 0 {
        lines.push(Line::dim(format!("    and {}", seen_as_excerpts(excerpts))));
    }
    lines
}

fn seen_as_excerpts(count: usize) -> String {
    match count {
        1 => "1 search result seen only as an excerpt".to_string(),
        count => format!("{count} search results seen only as excerpts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Sources as the library reports them, made the way a record holds
    /// them: both types are closed to construction from outside.
    fn sources(listed: serde_json::Value) -> Vec<Source> {
        serde_json::from_value(listed).expect("sources")
    }

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn pages_that_were_opened_are_listed_and_excerpts_are_counted() {
        let shown = text(&lines(&sources(json!([
            { "url": "https://example.com/notes", "title": "Release\n notes", "how": "read" },
            { "url": "https://example.com/long", "title": null, "how": "read_in_part" },
            { "url": "https://example.com/gone", "title": "Gone", "how": "failed_to_open" },
            { "url": "https://example.com/a", "title": "A", "how": "excerpt_only" },
            { "url": "https://example.com/b", "title": "B", "how": "excerpt_only" },
        ]))));

        assert_eq!(
            shown,
            vec![
                "  Sources",
                "    read            Release notes · https://example.com/notes",
                "    read in part    https://example.com/long",
                "    failed to open  Gone · https://example.com/gone",
                "    and 2 search results seen only as excerpts",
            ]
        );
    }

    #[test]
    fn a_long_title_is_cut_and_the_address_is_kept_whole() {
        let title = "An exhaustive account of everything ".repeat(5);
        let url = format!("https://example.com/{}", "a-long-path/".repeat(8));
        let shown = text(&lines(&sources(json!([
            { "url": url, "title": title, "how": "read" },
        ]))));

        let row = &shown[1];
        assert!(row.ends_with(&format!(" · {url}")), "{row}");
        let shown_title = row
            .trim_start()
            .trim_start_matches("read")
            .trim_start()
            .trim_end_matches(&format!(" · {url}"));
        assert!(shown_title.chars().count() <= TITLE, "{shown_title}");
        assert!(
            shown_title.starts_with("An exhaustive account"),
            "{shown_title}"
        );
    }

    #[test]
    fn a_turn_that_opened_nothing_says_so_in_one_line() {
        let shown = text(&lines(&sources(json!([
            { "url": "https://example.com/a", "title": "A", "how": "excerpt_only" },
        ]))));
        assert_eq!(
            shown,
            vec!["  Sources: no page was opened · 1 search result seen only as an excerpt"]
        );
        assert!(lines(&[]).is_empty());
    }
}
