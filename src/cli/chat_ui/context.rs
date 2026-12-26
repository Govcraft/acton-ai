//! `/context`: what the model was sent in the last request, led by what it
//! no longer has.
//!
//! A list of what fills the window is common. What a person debugging a
//! strange answer needs first is narrower: what did the model *not* see.
//! Three things take something from it without the person doing anything.
//! Older messages are replaced by a summary, messages are left out when
//! the history does not fit, and tool work goes: a result is replaced by a
//! line saying it was dropped, a round of calls is dropped whole, or, in
//! a chat that keeps no tool history, none of a turn's tool work is
//! carried into the turns after it. Each is said here, from the turn's [`RunRecord`]:
//! the loop's own notes of what it took away, and the messages it sent.
//!
//! Only the request's total is counted by the provider. The parts are
//! estimates, and the screen says so.

use crate::memory::{
    ContextWindow, COMPACTION_NOTICE, EARLIER_REQUESTS_NOTICE, OVERSIZED_TOOL_RESULT_PLACEHOLDER,
};
use crate::messages::{Message, MessageRole};
use crate::record::{LeftOut, RoundRecord, RunRecord, Summarized};
use crate::types::TurnId;

use super::text::{count, Line, Tone};

/// What the shell tool writes where it cut its output.
const CUT_OUTPUT: &str = "... (output truncated, ";

/// What a tool result holds where its middle was left out so that it fit.
/// Part of [`crate::memory::shortened_result_notice`], which a test here
/// holds it to.
const SHORTENED_RESULT: &str = "characters left out here: this tool output was too large";

/// How wide the table of parts is, so its figures line up at the right.
const TABLE: usize = 56;

/// How many characters of the turn's id are shown, as on its receipt.
const SHORT_ID: usize = 6;

/// The last request of a turn, taken apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Context {
    /// The end of the turn's id.
    turn: String,
    /// The request's number within its turn.
    request: usize,
    lost: Lost,
    carried: Carried,
    /// The history's estimated size and its room, when the model's window
    /// is known.
    room: Option<(u64, u64)>,
    /// The summary the model reads in place of older messages.
    summary: Option<String>,
}

/// What the model no longer has.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Lost {
    /// Whether the loop's notes are in the record. Without them only what
    /// the messages themselves show is known.
    noted: bool,
    /// Summaries made during this turn.
    summarized: Vec<Summarized>,
    /// The size of a summary made in an earlier turn, which this one
    /// still reads.
    earlier_summary: Option<u64>,
    /// The last time messages were left out during this turn.
    left_out: Option<LeftOut>,
    /// Earlier turns whose answers the request holds without their tool
    /// calls, in a chat that keeps no tool history.
    earlier_turns: usize,
    /// Tool results in the request that read only that their output was
    /// dropped, whenever that was done.
    replaced_results: usize,
    /// Rounds of tool work dropped whole during this turn.
    dropped_rounds: u64,
    /// Tool results in the request that keep only their start and end.
    shortened_results: usize,
    /// Command outputs in the request that were cut at the size limit.
    cut_outputs: usize,
}

/// What the request carried, in estimated tokens.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Carried {
    instructions: (usize, u64),
    tools: (usize, u64),
    summary: Option<u64>,
    /// The user's own earlier messages, kept from what was left out.
    kept_requests: Option<u64>,
    messages: (usize, u64),
    tool_results: (usize, u64),
    /// Tokens in, as the provider counted them. `None` when it reported
    /// nothing, as for a request that failed.
    counted: Option<u64>,
}

impl Context {
    /// Reads the last request the chat's own turn made. `None` when the
    /// turn sent none: it was refused before it asked a model.
    pub(crate) fn of(turn: &TurnId, record: &RunRecord) -> Option<Self> {
        // A turn the model delegated to another agent has a history of
        // its own, which is not this conversation's.
        let own: Vec<&RoundRecord> = record
            .rounds
            .iter()
            .filter(|round| round.delegated_by.is_none())
            .collect();
        let last = own.last()?;
        let messages = record.request_messages(last.index)?;
        let window = ContextWindow::default();
        let size = |message: &Message| window.estimate_tokens(message) as u64;

        let mut carried = Carried::default();
        let mut summary = None;
        let mut cut_outputs = 0;
        let mut replaced_results = 0;
        let mut shortened_results = 0;
        for message in &messages {
            let tokens = size(message);
            let text = message.text();
            match message.role {
                MessageRole::System => add(&mut carried.instructions, tokens),
                MessageRole::Tool => {
                    add(&mut carried.tool_results, tokens);
                    if text.contains(CUT_OUTPUT) {
                        cut_outputs += 1;
                    }
                    if text == OVERSIZED_TOOL_RESULT_PLACEHOLDER {
                        replaced_results += 1;
                    } else if text.contains(SHORTENED_RESULT) {
                        shortened_results += 1;
                    }
                }
                _ if text.contains(COMPACTION_NOTICE) => {
                    carried.summary = Some(carried.summary.unwrap_or(0) + tokens);
                    summary = Some(text.into_owned());
                }
                _ if text.starts_with(EARLIER_REQUESTS_NOTICE) => {
                    carried.kept_requests = Some(carried.kept_requests.unwrap_or(0) + tokens);
                }
                _ => add(&mut carried.messages, tokens),
            }
        }
        let offered: Vec<_> = record
            .tools
            .iter()
            .filter(|tool| last.tools.contains(&tool.name))
            .collect();
        carried.tools = (
            offered.len(),
            offered
                .iter()
                .filter_map(|tool| serde_json::to_string(tool).ok())
                .map(|definition| window.estimate_string_tokens(&definition) as u64)
                .sum(),
        );
        let usage = &last.usage;
        let counted = usage
            .input_tokens
            .saturating_add(usage.cache_read_tokens)
            .saturating_add(usage.cache_creation_tokens);
        carried.counted = (counted > 0).then_some(counted);

        let notes: Vec<_> = own.iter().filter_map(|round| round.context).collect();
        let summarized: Vec<Summarized> = notes.iter().filter_map(|note| note.summarized).collect();
        // Whether the chat keeps each turn's tool work for the turns after
        // it, as the turn's record says. A record from before that was
        // kept does not say, and then the request itself has to show it.
        let keeps_tool_work = record.meta["settings"]["tool_history"].as_bool();
        // The turn's first request shows what it began with: in a chat
        // that keeps no tool work, the answers of earlier turns and none
        // of what their tools returned.
        let earlier_turns = own
            .first()
            .and_then(|first| record.request_messages(first.index))
            .map_or(0, |began| {
                let carries_tools = began.iter().any(|m| m.role == MessageRole::Tool);
                let answers = began
                    .iter()
                    .filter(|m| m.role == MessageRole::Assistant)
                    .count();
                match keeps_tool_work {
                    Some(true) => 0,
                    Some(false) => answers,
                    None if carries_tools => 0,
                    None => answers,
                }
            });
        let lost = Lost {
            noted: !notes.is_empty(),
            earlier_summary: if summarized.is_empty() {
                carried.summary
            } else {
                None
            },
            summarized,
            left_out: notes.iter().rev().find_map(|note| note.left_out),
            earlier_turns,
            cut_outputs,
            replaced_results,
            // Each fit counts what it dropped, so a turn's fits add up.
            dropped_rounds: notes
                .iter()
                .filter_map(|note| note.left_out)
                .map(|left_out| left_out.rounds_dropped)
                .sum(),
            shortened_results,
        };

        let id = turn.to_string();
        Some(Self {
            turn: id[id.len().saturating_sub(SHORT_ID)..].to_string(),
            request: own.len(),
            lost,
            room: last
                .context
                .and_then(|note| note.history_tokens.zip(note.history_room)),
            carried,
            summary,
        })
    }

    /// The summary the model reads, for `/context summary`.
    pub(crate) fn summary_lines(&self) -> Vec<Line> {
        match &self.summary {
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
                "  The last request held no summary: no older messages were replaced by one.",
            )],
        }
    }

    /// The screen `/context` prints.
    pub(crate) fn lines(&self) -> Vec<Line> {
        let mut lines = vec![Line::plain("  What the model no longer has")];
        lines.extend(self.lost.lines());
        if self.summary.is_some() {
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
        let carried = &self.carried;
        let mut part = |label: String, tokens: u64| {
            lines.push(table_row(&label, &count(tokens), Tone::Dim));
        };
        if carried.instructions.0 > 0 {
            part(
                "instructions (system prompt, AGENTS.md, memory)".to_string(),
                carried.instructions.1,
            );
        }
        if carried.tools.0 > 0 {
            part(many(carried.tools.0, "tool definition"), carried.tools.1);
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
        part(many(carried.messages.0, "message"), carried.messages.1);
        if carried.tool_results.0 > 0 {
            part(
                many(carried.tool_results.0, "tool result"),
                carried.tool_results.1,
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

        let which = format!("request {} of turn …{}", self.request, self.turn);
        lines.push(Line::dim(match self.room {
            Some((used, room)) if used >= room => format!(
                "  the history filled the {} tokens there is room for · {which}",
                count(room)
            ),
            Some((used, room)) => format!(
                "  {}% of the {} tokens there is room for · {which}",
                used.saturating_mul(100) / room,
                count(room)
            ),
            None => format!("  the model's window is not known · {which}"),
        }));
        lines.push(Line::dim(
            "  only the total is counted by the provider; the parts are estimates",
        ));
        lines
    }
}

impl Lost {
    fn lines(&self) -> Vec<Line> {
        let mut lines = Vec::new();
        let mut lost = |what: String, said: String, tone| {
            let mut line = Line::of(tone, format!("    {what:<15} "));
            line.push(Tone::Dim, said);
            lines.push(line);
        };
        if self.summarized.is_empty() {
            match self.earlier_summary {
                Some(tokens) => lost(
                    "older messages".to_string(),
                    format!(
                        "replaced by a summary in an earlier turn, {} tokens",
                        count(tokens)
                    ),
                    Tone::Strong,
                ),
                None if self.noted => lost(
                    "nothing".to_string(),
                    "replaced by a summary".to_string(),
                    Tone::Dim,
                ),
                None => {}
            }
        }
        for summarized in &self.summarized {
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
        match self.left_out {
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
            None if self.noted => lost(
                "nothing".to_string(),
                "left out for lack of room".to_string(),
                Tone::Dim,
            ),
            None => {}
        }
        if self.cut_outputs > 0 {
            lost(
                many(self.cut_outputs, "command"),
                "output cut at 1 MB before the model saw it".to_string(),
                Tone::Strong,
            );
        }
        if self.dropped_rounds > 0 {
            lost(
                many(self.dropped_rounds as usize, "tool round"),
                "dropped whole in this turn: calls and results".to_string(),
                Tone::Strong,
            );
        }
        if self.replaced_results > 0 {
            lost(
                many(self.replaced_results, "tool result"),
                "replaced by a note that the output was dropped; calls kept".to_string(),
                Tone::Strong,
            );
        }
        if self.shortened_results > 0 {
            lost(
                many(self.shortened_results, "tool result"),
                "cut to fit: only the start and the end are kept".to_string(),
                Tone::Strong,
            );
        }
        if self.earlier_turns > 0 {
            lost(
                "tool results".to_string(),
                format!(
                    "of {}: answers only, tool history is off",
                    many(self.earlier_turns, "earlier turn")
                ),
                Tone::Plain,
            );
        }
        if !self.noted {
            lines.push(Line::dim(
                "    Whether messages were summarized or left out is not known for this turn:",
            ));
            lines.push(Line::dim(
                "    the model's window is not known, or the record is from an older version.",
            ));
        }
        lines
    }
}

fn add(part: &mut (usize, u64), tokens: u64) {
    part.0 += 1;
    part.1 += tokens;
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
    use crate::messages::{StopReason, Usage};
    use crate::record::RoundContext;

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

        let context = Context::of(&turn(), &record(vec![first])).expect("a request was made");
        let shown = text(&context.lines());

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
        assert!(shown.iter().any(|l| l.contains("41% of the 1.0k tokens")));
        assert!(!shown.iter().any(|l| l.contains("/context summary")));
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
        assert!(shortened.contains(SHORTENED_RESULT));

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

        let shown = text(&Context::of(&turn(), &record).expect("a request").lines());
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
            text(&Context::of(&turn(), &record).expect("a request").lines())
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
            Context::of(&turn(), &record(vec![first, second])).expect("a request was made");
        let shown = text(&context.lines());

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

        let read = text(&context.summary_lines());
        assert!(read.iter().any(|l| l.contains("a CSV of 45 logs")));
    }

    #[test]
    fn a_record_without_the_loops_notes_says_what_is_not_known() {
        let only = round(0, 0, vec![Message::user("hello")]);
        let context = Context::of(&turn(), &record(vec![only])).expect("a request was made");
        let shown = text(&context.lines());

        assert!(shown
            .iter()
            .any(|l| l.contains("is not known for this turn")));
        assert!(!shown.iter().any(|l| l.contains("nothing")));
        assert!(shown.iter().any(|l| l.contains("window is not known")));
        assert!(text(&context.summary_lines())[0].contains("held no summary"));
    }

    #[test]
    fn a_turn_that_asked_no_model_has_no_context_to_show() {
        assert_eq!(Context::of(&turn(), &record(Vec::new())), None);
    }
}
