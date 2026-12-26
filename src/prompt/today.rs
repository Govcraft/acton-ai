//! Telling the model what day it is.
//!
//! A model's idea of "now" is the end of its training data. Asked for the
//! date it answers with a year that has passed, and it reads anything newer
//! than that as a mistake in the question. One line in the system message
//! fixes both, and it is the only place the model can learn the date without
//! being given a tool and thinking to call it.
//!
//! The date is read from the runtime's
//! [`TimeSource`](crate::clock::TimeSource), once, when a turn is prepared.
//! That makes it an input like any other time the runtime uses: a driven
//! time source gives the same line on every run, and a turn that is resumed
//! after a crash keeps the line it was started with, because its messages
//! come from the checkpoint.
//!
//! Only the day is named, never the time of day. The line is then the same
//! for every turn of a day, so a provider's prompt cache keeps hitting, and
//! it comes last in the system message so that a new day invalidates as
//! little of the prefix as it can. A chat that runs past midnight is told
//! the new day on its next turn.

use chrono::{FixedOffset, Local, Offset, TimeZone};

use crate::clock::EventTime;

/// The line that tells the model the date, for the day `at` falls on in the
/// time zone `offset`.
///
/// The second sentence is there because knowing the date is not enough: a
/// model that knows it is 2026 still trusts what it remembers of 2024 unless
/// it is told that memory is the older of the two.
pub(crate) fn date_note(at: EventTime, offset: FixedOffset) -> String {
    let day = at.as_utc().with_timezone(&offset);
    format!(
        "{DATE_NOTE_START}{}. Your training data ends before this date, so what you remember \
         of recent events may be out of date.",
        day.format("%A, %Y-%m-%d")
    )
}

/// How the date line starts, whatever the day.
const DATE_NOTE_START: &str = "Today's date is ";

/// A system message without the date line that [`with_date`] put at its end.
///
/// For whoever compares one day's setup with another's: the line changes at
/// midnight and nothing else about the setup does.
pub(crate) fn without_date(system: &str) -> &str {
    let start = match system.rfind(DATE_NOTE_START) {
        Some(start) => start,
        None => return system,
    };
    let (before, line) = system.split_at(start);
    // Only a last line that begins a paragraph is the one this module wrote.
    if line.contains('\n') || !(before.is_empty() || before.ends_with("\n\n")) {
        return system;
    }
    before.trim_end()
}

/// The offset of this machine's time zone at the instant `at`.
///
/// Asked for the instant rather than for "now", so a driven time source in
/// the middle of summer gets summer time whatever today is.
pub(crate) fn local_offset(at: EventTime) -> FixedOffset {
    Local
        .offset_from_utc_datetime(&at.as_utc().naive_utc())
        .fix()
}

/// The system message with the date line at its end, or the line alone when
/// the caller set no system prompt.
pub(crate) fn with_date(system: Option<&str>, note: &str) -> String {
    match system.map(str::trim_end) {
        Some(system) if !system.is_empty() => format!("{system}\n\n{note}"),
        _ => note.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> EventTime {
        EventTime::parse_rfc3339(text).unwrap()
    }

    fn hours(east: i32) -> FixedOffset {
        FixedOffset::east_opt(east * 3600).unwrap()
    }

    #[test]
    fn names_the_weekday_and_the_date() {
        let note = date_note(at("2026-12-26T00:23:14Z"), hours(0));
        assert!(
            note.starts_with("Today's date is Saturday, 2026-12-26."),
            "{note}"
        );
    }

    #[test]
    fn the_day_is_the_one_in_the_given_time_zone() {
        // Half past midnight in UTC is still the evening before in Denver.
        let note = date_note(at("2026-12-26T00:23:14Z"), hours(-7));
        assert!(note.contains("Friday, 2026-12-25"), "{note}");
    }

    #[test]
    fn every_moment_of_a_day_gives_the_same_line() {
        // What keeps a provider's prompt cache hitting from turn to turn.
        assert_eq!(
            date_note(at("2026-12-26T00:00:00Z"), hours(0)),
            date_note(at("2026-12-26T23:59:59Z"), hours(0)),
        );
    }

    #[test]
    fn the_next_day_gives_a_new_line() {
        assert_ne!(
            date_note(at("2026-12-26T23:59:59Z"), hours(0)),
            date_note(at("2026-12-27T00:00:00Z"), hours(0)),
        );
    }

    #[test]
    fn the_line_follows_the_system_prompt() {
        assert_eq!(with_date(Some("Be brief.\n"), "NOTE"), "Be brief.\n\nNOTE");
    }

    #[test]
    fn the_line_can_be_taken_off_again() {
        let note = date_note(at("2026-12-26T12:00:00Z"), hours(0));

        assert_eq!(
            without_date(&with_date(Some("Be brief."), &note)),
            "Be brief."
        );
        assert_eq!(without_date(&with_date(None, &note)), "");
        assert_eq!(without_date("Be brief."), "Be brief.");
    }

    #[test]
    fn a_prompt_that_only_mentions_the_date_is_left_alone() {
        let quoted = "Say \"Today's date is unknown\" when asked.";
        let earlier = "Today's date is not known to you.\n\nBe brief.";

        assert_eq!(without_date(quoted), quoted);
        assert_eq!(without_date(earlier), earlier);
    }

    #[test]
    fn the_line_stands_alone_without_a_system_prompt() {
        assert_eq!(with_date(None, "NOTE"), "NOTE");
        assert_eq!(with_date(Some("  "), "NOTE"), "NOTE");
    }
}
