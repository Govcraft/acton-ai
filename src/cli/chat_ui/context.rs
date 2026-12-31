//! `/context`: what the model was sent in a turn's last request, led by what
//! it no longer has.
//!
//! The figures are the library's, read from the turn's record: see
//! [`ContextFigures`]. The rows and the words are here. Only the request's
//! total is counted by the provider. The parts are estimates, and the
//! screen says so.

use crate::approval::make_safe;
use crate::record::{ContextAt, ContextFigures, ContextLost, ContextSent};

use super::text::{count, Line, Tone};

/// How wide the table of parts is, so its figures line up at the right.
const TABLE: usize = 56;

/// How many characters of the turn's id are shown, as on its receipt.
const SHORT_ID: usize = 6;

/// How many characters of the person's message a turn is told by.
const MESSAGE: usize = 60;

/// The request there is something to say of, or why there is none.
fn request(at: &ContextAt) -> Result<&ContextFigures, Line> {
    let why = match &at.sent {
        ContextSent::Request(figures) => return Ok(figures),
        ContextSent::Nothing => "asked no model, so nothing was sent".to_string(),
        ContextSent::NotOnRecord => "is not on record any more".to_string(),
        ContextSent::NotRead { why } => format!("cannot be read: {why}"),
        _ => "still runs".to_string(),
    };
    Err(Line::dim(format!("  Turn …{} {why}.", short(at))))
}

/// The end of the turn's id, as on its receipt.
fn short(at: &ContextAt) -> String {
    let turn = at.turn.to_string();
    turn[turn.len().saturating_sub(SHORT_ID)..].to_string()
}

/// How to go to the turns beside this one.
fn beside(at: &ContextAt) -> Option<Line> {
    let mut line = Line::dim("  ");
    let ways = [
        (at.earlier.is_some(), "/context earlier", "the turn before"),
        (at.later.is_some(), "/context later", "the one after"),
    ];
    let mut any = false;
    for (_, command, what) in ways.into_iter().filter(|(there, ..)| *there) {
        if any {
            line.push(Tone::Dim, " · ");
        }
        line.push(Tone::Accent, command);
        line.push(Tone::Dim, format!(" {what}"));
        any = true;
    }
    any.then_some(line)
}

/// The summary the model reads, for `/context summary`.
pub(crate) fn summary_lines(at: &ContextAt) -> Vec<Line> {
    let context = match request(at) {
        Ok(context) => context,
        Err(why) => return vec![why],
    };
    match &context.summary {
        Some(summary) => std::iter::once(Line::plain(
            "  The model reads this in place of the older messages:",
        ))
        .chain(std::iter::once(Line::new()))
        .chain(
            summary
                .lines()
                .map(|line| Line::dim(format!("    {}", super::text::printable(line)))),
        )
        .collect(),
        None => vec![Line::dim(
            "  The request held no summary: no older messages were replaced by one.",
        )],
    }
}

/// The screen `/context` prints.
pub(crate) fn lines(at: &ContextAt) -> Vec<Line> {
    let mut lines = Vec::new();
    let context = match request(at) {
        Ok(context) => context,
        Err(why) => {
            lines.push(why);
            lines.extend(beside(at));
            return lines;
        }
    };
    // An earlier turn is told by what the person wrote in it.
    if at.later.is_some() {
        let said = at.message.as_deref().unwrap_or_default();
        let first = said.lines().find(|line| !line.trim().is_empty());
        let mut head = Line::dim(format!("  Turn …{}", short(at)));
        if let Some(first) = first {
            let first = super::text::truncate(first.trim(), MESSAGE);
            head.push(Tone::Plain, format!("  › {first}"));
        }
        lines.push(head);
        lines.push(Line::new());
    }
    lines.push(Line::plain("  What the model no longer has"));
    lines.extend(lost(&context.lost));
    if context.summary.is_some() {
        lines.push(
            Line::dim("    ")
                .with(Tone::Accent, "/context summary")
                .with(
                    Tone::Dim,
                    " shows the summary the model reads in their place",
                ),
        );
    }
    lines.push(Line::new());

    let heading = "  What the last request carried";
    lines.push(
        Line::plain(heading).with(Tone::Dim, format!("{:>1$}", "about", TABLE - heading.len())),
    );
    let carried = &context.carried;
    let mut part = |label: String, tokens: u64| {
        lines.push(table_row(&label, &count(tokens), Tone::Dim));
    };
    if carried.instructions.count > 0 {
        part(
            "instructions (system prompt, AGENTS.md, memory)".to_string(),
            carried.instructions.tokens,
        );
    }
    if carried.tools.count > 0 {
        part(
            many(carried.tools.count, "tool definition"),
            carried.tools.tokens,
        );
    }
    if let Some(tokens) = carried.summary {
        part("summary of older messages".to_string(), tokens);
    }
    if let Some(tokens) = carried.kept_requests {
        part(
            "your earlier messages, kept from what was left out".to_string(),
            tokens,
        );
    }
    part(
        many(carried.messages.count, "message"),
        carried.messages.tokens,
    );
    if carried.tool_results.count > 0 {
        part(
            many(carried.tool_results.count, "tool result"),
            carried.tool_results.tokens,
        );
    }
    lines.push(match carried.counted {
        Some(counted) => table_row(
            "total, counted by the provider",
            &count(counted),
            Tone::Plain,
        ),
        None => table_row("total", "not reported by the provider", Tone::Dim),
    });
    lines.push(Line::new());

    let mut which = format!("  request {} of turn …{}", context.request, short(at));
    if let Some(agent) = &context.agent {
        which.push_str(&format!(", as agent {}", make_safe(&agent.name)));
    }
    lines.push(Line::dim(match context.room {
        Some(room) => match room.percent() {
            Some(percent) => format!(
                "  the conversation takes {percent}% of the {} tokens it has room for",
                count(room.available)
            ),
            None => format!(
                "  the conversation fills the {} tokens it has room for",
                count(room.available)
            ),
        },
        None => "  the model's window is not known".to_string(),
    }));
    lines.push(Line::dim(which));
    lines.push(Line::dim(
        "  only the total is counted by the provider; the parts are estimates",
    ));
    lines.extend(beside(at));
    lines
}

/// What the model no longer has, a row for each thing.
fn lost(from: &ContextLost) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut lost = |what: String, said: String, tone| {
        let mut line = Line::of(tone, format!("    {what:<15} "));
        line.push(Tone::Dim, said);
        lines.push(line);
    };
    if from.summarized.is_empty() {
        match from.earlier_summary {
            Some(tokens) => lost(
                "older messages".to_string(),
                format!(
                    "replaced by a summary in an earlier turn, {} tokens",
                    count(tokens)
                ),
                Tone::Strong,
            ),
            None if from.known => lost(
                "nothing".to_string(),
                "replaced by a summary".to_string(),
                Tone::Dim,
            ),
            None => {}
        }
    }
    for summarized in &from.summarized {
        lost(
            many(summarized.messages as usize, "message"),
            format!(
                "replaced by a summary in this turn, {} → {} tokens",
                count(summarized.tokens_before),
                count(summarized.tokens_after)
            ),
            Tone::Strong,
        );
    }
    match from.left_out {
        // The counts can be equal: a note of what was left out takes
        // the place of a message.
        Some(left_out) => lost(
            match left_out
                .messages_before
                .saturating_sub(left_out.messages_after)
            {
                0 => "older parts".to_string(),
                fewer => many(fewer as usize, "message"),
            },
            format!(
                "left out: {} tokens of history, room for {}",
                count(left_out.tokens_before),
                count(left_out.tokens_available)
            ),
            Tone::Strong,
        ),
        None if from.known => lost(
            "nothing".to_string(),
            "left out for lack of room".to_string(),
            Tone::Dim,
        ),
        None => {}
    }
    if from.cut_outputs > 0 {
        lost(
            many(from.cut_outputs, "command"),
            "output cut at 1 MB before the model saw it".to_string(),
            Tone::Strong,
        );
    }
    if from.dropped_rounds > 0 {
        lost(
            many(from.dropped_rounds as usize, "tool round"),
            "dropped whole in this turn: calls and results".to_string(),
            Tone::Strong,
        );
    }
    if from.replaced_results > 0 {
        lost(
            many(from.replaced_results, "tool result"),
            "replaced by a note that the output was dropped; calls kept".to_string(),
            Tone::Strong,
        );
    }
    if from.shortened_results > 0 {
        lost(
            many(from.shortened_results, "tool result"),
            "cut to fit: only the start and the end are kept".to_string(),
            Tone::Strong,
        );
    }
    if from.turns_without_tool_work > 0 {
        lost(
            "tool results".to_string(),
            format!(
                "of {}: answers only, tool history is off",
                many(from.turns_without_tool_work, "earlier turn")
            ),
            Tone::Plain,
        );
    }
    if !from.known {
        lines.push(Line::dim(
            "    Whether messages were summarized or left out is not known for this turn:",
        ));
        lines.push(Line::dim(
            "    the model's window is not known, or the record is from an older version.",
        ));
    }
    lines
}

/// `1 message`, `14 messages`.
fn many(number: usize, what: &str) -> String {
    format!("{number} {what}{}", if number == 1 { "" } else { "s" })
}

/// A row of the table: a label at the left, a figure at the right.
fn table_row(label: &str, figure: &str, tone: Tone) -> Line {
    let label = format!("    {label}");
    let gap = TABLE.saturating_sub(super::text::width(&label) + super::text::width(figure));
    Line::of(tone, format!("{label}{}{figure}", " ".repeat(gap.max(2))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{AgentFile, RanAs};
    use crate::memory::{
        COMPACTION_NOTICE, EARLIER_REQUESTS_NOTICE, OVERSIZED_TOOL_RESULT_PLACEHOLDER,
    };
    use crate::messages::{Message, StopReason, Usage};
    use crate::record::{RoundContext, RoundRecord, RunRecord};
    use crate::types::TurnId;

    fn round(index: usize, carried: usize, added: Vec<Message>) -> RoundRecord {
        serde_json::from_value(serde_json::json!({
            "index": index,
            "turn_id": "turn",
            "correlation_id": format!("request-{index}"),
            "provider": "p",
            "model": "m",
            "dispatch": index + 1,
            "started_at": "2026-12-26T00:00:00Z",
            "duration_ms": 5,
            "messages_carried": carried,
            "messages_added": added,
            "tools": ["bash"],
            "tool_choice": null,
            "text": "",
            "tool_calls": [],
            "stop_reason": StopReason::EndTurn,
            "usage": Usage::default(),
            "cost": null,
            "error": null,
        }))
        .expect("a round")
    }

    fn record(rounds: Vec<RoundRecord>) -> RunRecord {
        serde_json::from_value(serde_json::json!({
            "schemaVersion": 1,
            "started_at": "2026-12-26T00:00:00Z",
            "finished_at": "2026-12-26T00:00:01Z",
            "duration_ms": 1000,
            "usage": Usage::default(),
            "cost": null,
            "tools": [{
                "name": "bash",
                "description": "Runs a command.",
                "input_schema": {"type": "object"},
            }],
            "messages": [],
            "rounds": rounds,
            "tool_calls": [],
        }))
        .expect("a record")
    }

    fn noted(note: serde_json::Value) -> Option<RoundContext> {
        Some(serde_json::from_value(note).expect("a note"))
    }

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    fn at(context: &ContextFigures) -> ContextAt {
        ContextAt {
            sent: ContextSent::Request(Box::new(context.clone())),
            ..ContextAt::of(&context.turn, &record(Vec::new()))
        }
    }

    fn turn() -> TurnId {
        TurnId::new()
    }

    #[test]
    fn a_turn_that_lost_nothing_says_so_and_names_what_earlier_turns_left_behind() {
        let mut first = round(
            0,
            0,
            vec![
                Message::system("Be brief."),
                Message::user("count the lines"),
                Message::assistant("There are 16."),
                Message::user("and the words?"),
            ],
        );
        first.context = noted(serde_json::json!({"history_tokens": 410, "history_room": 1000}));
        first.usage.input_tokens = 300;
        first.usage.cache_read_tokens = 200;

        let context =
            ContextFigures::of(&turn(), &record(vec![first])).expect("a request was made");
        let shown = text(&lines(&at(&context)));

        assert!(shown
            .iter()
            .any(|l| l.contains("nothing") && l.contains("replaced by a summary")));
        assert!(shown
            .iter()
            .any(|l| l.contains("nothing") && l.contains("left out")));
        assert!(
            shown.iter().any(|l| l.contains("of 1 earlier turn")),
            "{shown:#?}"
        );
        assert!(shown.iter().any(|l| l.contains("1 tool definition ")));
        assert!(shown.iter().any(|l| l.contains("3 messages")));
        // What the provider counted is the whole prompt, the cached part too.
        assert!(shown
            .iter()
            .any(|l| l.contains("counted by the provider") && l.ends_with("500")));
        assert!(shown
            .iter()
            .any(|l| l.contains("the conversation takes 41% of the 1.0k tokens it has room for")));
        assert!(!shown.iter().any(|l| l.contains("/context summary")));
        assert!(!shown.iter().any(|l| l.contains("as agent")));
        let mut by_an_agent = context.clone();
        let agent = AgentFile::new("pirate", "Talks like one.");
        by_an_agent.agent = Some(RanAs::new(&agent, None));
        let said = text(&lines(&at(&by_an_agent)));
        assert!(said.iter().any(|l| l.ends_with(", as agent pirate")));
        assert!(
            shown.iter().all(|l| super::super::text::width(l) <= 80),
            "{shown:#?}"
        );
    }

    #[test]
    fn tool_work_that_went_is_counted_from_the_request_and_the_fits_notes() {
        let shortened = format!(
            "line 1{}line 900",
            crate::memory::shortened_result_notice(40_000)
        );

        let mut first = round(
            0,
            0,
            vec![
                Message::user("read the logs"),
                Message::assistant("Reading."),
                Message::tool("call_1", OVERSIZED_TOOL_RESULT_PLACEHOLDER),
                Message::tool("call_2", OVERSIZED_TOOL_RESULT_PLACEHOLDER),
                Message::assistant("Two logs read."),
                Message::user("and the third?"),
            ],
        );
        first.context = noted(serde_json::json!({
            "history_tokens": 900,
            "history_room": 1000,
            "left_out": {
                "messages_before": 12, "messages_after": 6,
                "tokens_before": 2400, "tokens_available": 1000,
                "results_replaced": 1, "rounds_dropped": 2,
            },
        }));
        let mut second = round(1, 6, vec![Message::tool("call_3", shortened)]);
        second.context = noted(serde_json::json!({
            "history_tokens": 990,
            "history_room": 1000,
            "left_out": {
                "messages_before": 7, "messages_after": 7,
                "tokens_before": 1800, "tokens_available": 1000,
                "rounds_dropped": 1,
            },
        }));
        let mut record = record(vec![first, second]);
        record.meta = serde_json::json!({"settings": {"tool_history": true}});

        let shown = text(&lines(&ContextAt::of(&turn(), &record)));
        assert!(
            shown
                .iter()
                .any(|l| l.contains("3 tool rounds") && l.contains("dropped whole")),
            "{shown:#?}"
        );
        assert!(shown
            .iter()
            .any(|l| l.contains("2 tool results") && l.contains("calls kept")));
        assert!(shown
            .iter()
            .any(|l| l.contains("1 tool result ") && l.contains("only the start and the end")));
        // The chat keeps its tool work, so nothing is said of earlier
        // turns keeping only their answers.
        assert!(
            !shown.iter().any(|l| l.contains("earlier turn")),
            "{shown:#?}"
        );
        assert!(
            shown.iter().all(|l| super::super::text::width(l) <= 80),
            "{shown:#?}"
        );
    }

    #[test]
    fn a_chat_that_keeps_no_tool_work_says_so_and_one_that_does_says_nothing() {
        let began = || {
            let mut first = round(
                0,
                0,
                vec![
                    Message::user("count the lines"),
                    Message::assistant("There are 16."),
                    Message::user("and the words?"),
                ],
            );
            first.context = noted(serde_json::json!({"history_tokens": 10, "history_room": 100}));
            record(vec![first])
        };
        let shown = |tool_history: bool| {
            let mut record = began();
            record.meta = serde_json::json!({"settings": {"tool_history": tool_history}});
            text(&lines(&ContextAt::of(&turn(), &record)))
        };
        assert!(shown(false)
            .iter()
            .any(|l| l.contains("of 1 earlier turn") && l.contains("tool history is off")));
        // An earlier turn that called no tool looks the same in the
        // request. The record's setting tells the two apart.
        assert!(!shown(true).iter().any(|l| l.contains("earlier turn")));
    }

    #[test]
    fn what_was_summarized_and_left_out_in_the_turn_leads_the_screen() {
        let summary = format!("{COMPACTION_NOTICE}\n\nThe user wants a CSV of 45 logs.");
        let mut first = round(
            0,
            0,
            vec![Message::system("Be brief."), Message::user("go on")],
        );
        first.context = noted(serde_json::json!({"history_tokens": 9100, "history_room": 8000}));
        let mut second = round(
            1,
            0,
            vec![
                Message::system("Be brief."),
                Message::user(summary),
                Message::user(format!("{EARLIER_REQUESTS_NOTICE}\n\ngo on")),
                Message::tool(
                    "call-1",
                    "big\n\n... (output truncated, 3200000 bytes total)",
                ),
            ],
        );
        second.context = noted(serde_json::json!({
            "history_tokens": 2300,
            "history_room": 8000,
            "summarized": {"messages": 14, "tokens_before": 9100, "tokens_after": 2300},
            "left_out": {
                "messages_before": 9, "messages_after": 3,
                "tokens_before": 12000, "tokens_available": 8000,
            },
        }));

        let context =
            ContextFigures::of(&turn(), &record(vec![first, second])).expect("a request was made");
        let shown = text(&lines(&at(&context)));

        assert_eq!(shown[0].trim(), "What the model no longer has");
        assert!(shown[1].contains("14 messages"), "{shown:#?}");
        assert!(shown[1].contains("9.1k → 2.3k tokens"), "{shown:#?}");
        assert!(shown[2].contains("6 messages") && shown[2].contains("left out"));
        assert!(shown[3].contains("1 command") && shown[3].contains("cut at 1 MB"));
        assert!(shown.iter().any(|l| l.contains("/context summary")));
        assert!(shown
            .iter()
            .any(|l| l.contains("summary of older messages")));
        assert!(shown
            .iter()
            .any(|l| l.contains("kept from what was left out")));
        assert!(shown.iter().any(|l| l.contains("request 2 of turn")));
        assert!(shown.iter().any(|l| l.contains("28% of the 8.0k tokens")));
        assert!(shown
            .iter()
            .any(|l| l.contains("not reported by the provider")));

        let read = text(&summary_lines(&at(&context)));
        assert!(read.iter().any(|l| l.contains("a CSV of 45 logs")));
    }

    #[test]
    fn a_record_without_the_loops_notes_says_what_is_not_known() {
        let only = round(0, 0, vec![Message::user("hello")]);
        let context = ContextFigures::of(&turn(), &record(vec![only])).expect("a request was made");
        let shown = text(&lines(&at(&context)));

        assert!(shown
            .iter()
            .any(|l| l.contains("is not known for this turn")));
        assert!(!shown.iter().any(|l| l.contains("nothing")));
        assert!(shown.iter().any(|l| l.contains("window is not known")));
        assert!(text(&summary_lines(&at(&context)))[0].contains("held no summary"));
    }

    #[test]
    fn a_turn_that_asked_no_model_has_no_context_to_show() {
        let nothing = ContextAt::of(&turn(), &record(Vec::new()));
        assert_eq!(nothing.sent, ContextSent::Nothing);
        for said in [lines(&nothing), summary_lines(&nothing)] {
            assert!(text(&said)[0].contains("asked no model"), "{said:?}");
        }
    }

    /// The person can go on from every turn, whatever became of its record.
    #[test]
    fn a_turn_says_which_ones_are_beside_it() {
        let round = round(0, 1, vec![Message::user("hi")]);
        let last = ContextAt::of(&turn(), &record(vec![round]));
        let said = text(&lines(&last)).join("\n");
        assert!(!said.contains("/context earlier") && !said.contains("later"));

        let mut between = last.clone();
        between.message = Some("\n  how many lines?\nand words".to_string());
        (between.earlier, between.later) = (Some(turn()), Some(turn()));
        let said = text(&lines(&between));
        assert!(said[0].ends_with("› how many lines?"), "{said:?}");
        let ways = "/context earlier the turn before · /context later the one after";
        assert_eq!(said.last().map(|line| line.trim()), Some(ways));

        between.sent = ContextSent::NotOnRecord;
        let said = text(&lines(&between));
        assert!(said[0].contains("not on record any more"), "{said:?}");
        assert_eq!(said.last().map(|line| line.trim()), Some(ways));
    }
}
