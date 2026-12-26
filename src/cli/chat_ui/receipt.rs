//! What a turn of the chat took, read from its record.
//!
//! The line under a finished turn says how many tools it called, how long it
//! took, what it cost and that it was recorded. `/receipt` says the rest:
//! which model answered, who let each tool call run, the tokens, and where
//! the record is. Everything here is plain data taken from the turn's
//! [`RunRecord`], so it says what the record says and nothing else.
//!
//! A cost is shown only when the record has one, which takes a price for
//! every provider that answered. Without one the tokens stand in its place.

use std::path::{Path, PathBuf};

use crate::cli::approval::Answer;
use crate::cli::setup::Setup;
use crate::messages::Usage;
use crate::record::{RunRecord, ToolDecision};
use crate::types::TurnId;

use super::text::{count, elapsed, Line, Tone};

/// How many characters of a turn's id the line under the turn shows. They
/// are its last ones: an id made at the same moment as another starts like
/// it and ends differently.
const SHORT_ID: usize = 6;

/// What the line under a finished turn adds to its counts and its time.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Brief {
    /// What the turn cost in millionths of a dollar, when every request in
    /// it could be priced.
    pub cost_microusd: Option<u64>,
    /// The end of the turn's id, when its record is on disk.
    pub recorded: Option<String>,
}

impl Brief {
    /// The parts this adds to the line, in the order they are shown.
    /// `tokens` is said in place of a cost there is no price for.
    pub(crate) fn parts(&self, tokens: Option<String>) -> Vec<String> {
        let mut parts = Vec::new();
        match self.cost_microusd {
            Some(cost) => parts.push(usd(cost)),
            None => parts.extend(tokens),
        }
        if let Some(id) = &self.recorded {
            parts.push(format!("recorded …{id}"));
        }
        parts
    }
}

pub(crate) use crate::accounting::SpendSoFar as Spend;

impl Spend {
    /// `$0.31 of $5`, or `$0.31` without a cap.
    pub(crate) fn said(self) -> String {
        match self.cap_microusd {
            Some(cap) => format!("{} of {}", usd(self.spent_microusd), round_usd(cap)),
            None => usd(self.spent_microusd),
        }
    }
}

/// One tool call of the turn, as far as who decided it goes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Call {
    id: String,
    name: String,
    ran: bool,
    decided_by: String,
}

/// What one turn took.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Receipt {
    turn: String,
    requests: usize,
    duration_ms: u64,
    /// The model and provider behind each request, each pair once, in the
    /// order they first answered.
    answered_by: Vec<(String, String)>,
    calls: Vec<Call>,
    usage: Usage,
    cost_microusd: Option<u64>,
    /// Where the record is, or why there is none.
    record: Result<PathBuf, String>,
    /// What the person answered when asked about a call, by the call's id.
    answers: Vec<(String, Answer)>,
    /// The id of the setup each provider answered with, by the provider's
    /// name: the one first asked, then any that took over.
    setups: Vec<(String, String)>,
}

impl Receipt {
    /// Reads a turn's receipt from its record. `written` is where the record
    /// goes, or why there is none.
    pub(crate) fn of(turn: &TurnId, record: &RunRecord, written: Result<PathBuf, String>) -> Self {
        let mut answered_by: Vec<(String, String)> = Vec::new();
        for round in &record.rounds {
            let pair = (round.model.clone(), round.provider.clone());
            // A request that never reached a model names none.
            if !pair.0.is_empty() && !answered_by.contains(&pair) {
                answered_by.push(pair);
            }
        }
        Self {
            turn: turn.to_string(),
            requests: record.rounds.len(),
            duration_ms: record.duration_ms,
            answered_by,
            calls: record
                .tool_calls
                .iter()
                .map(|call| Call {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    ran: call.decision == ToolDecision::Approved,
                    decided_by: call.decided_by.clone(),
                })
                .collect(),
            usage: record.usage,
            cost_microusd: record.cost.map(|cost| cost.total_microusd),
            record: written,
            answers: Vec::new(),
            setups: Vec::new(),
        }
    }

    /// Adds what the turn was made with.
    #[must_use]
    pub(crate) fn set_up(mut self, setups: &[Setup]) -> Self {
        self.setups = setups
            .iter()
            .map(|setup| (setup.provider.clone(), setup.id.to_string()))
            .collect();
        self
    }

    /// A turn nothing could be recorded of, and why.
    pub(crate) fn unrecorded(turn: &TurnId, why: String) -> Self {
        Self {
            turn: turn.to_string(),
            requests: 0,
            duration_ms: 0,
            answered_by: Vec::new(),
            calls: Vec::new(),
            usage: Usage::default(),
            cost_microusd: None,
            record: Err(why),
            answers: Vec::new(),
            setups: Vec::new(),
        }
    }

    /// Adds what the person answered when the screen asked about a call.
    #[must_use]
    pub(crate) fn answered(mut self, answers: Vec<(String, Answer)>) -> Self {
        self.answers = answers;
        self
    }

    /// Why the turn has no record, when it has none.
    pub(crate) fn not_recorded(&self) -> Option<&str> {
        self.record.as_ref().err().map(String::as_str)
    }

    /// The record could not be written after all, and why.
    #[must_use]
    pub(crate) fn not_kept(mut self, why: String) -> Self {
        self.record = Err(why);
        self
    }

    /// What the line under the turn says of it.
    pub(crate) fn brief(&self) -> Brief {
        let tail = self.turn.len().saturating_sub(SHORT_ID);
        Brief {
            cost_microusd: self.cost_microusd,
            recorded: self
                .record
                .is_ok()
                .then(|| self.turn.get(tail..).unwrap_or(&self.turn).to_string()),
        }
    }

    /// The whole receipt, for `/receipt`. `spend` is where the session's
    /// spending stands now.
    pub(crate) fn lines(&self, spend: Option<Spend>) -> Vec<Line> {
        self.lines_from(spend, dirs::home_dir())
    }

    /// [`lines`](Self::lines), with the home directory that paths are
    /// shortened against.
    fn lines_from(&self, spend: Option<Spend>, home: Option<PathBuf>) -> Vec<Line> {
        let mut head = Line::plain("  ").with(Tone::Strong, self.turn.clone());
        let requests = match self.requests {
            1 => "1 request".to_string(),
            n => format!("{n} requests"),
        };
        head.push(
            Tone::Dim,
            format!(" · {requests} · {}", elapsed(self.duration_ms / 1_000)),
        );
        let mut lines = vec![head];

        for (index, (model, provider)) in self.answered_by.iter().enumerate() {
            lines.push(row(
                if index == 0 { "model" } else { "" },
                Line::plain(model.clone()).with(Tone::Dim, format!(" from provider {provider}")),
            ));
        }
        for (index, (provider, id)) in self.setups.iter().enumerate() {
            let mut said = Line::plain(id.clone());
            // The first is the turn's own. Another is a provider's that
            // took over, and is told apart by its name.
            if index > 0 {
                said.push(Tone::Dim, format!(" for provider {provider}"));
            }
            lines.push(row(if index == 0 { "setup" } else { "" }, said));
        }
        for (index, (who, tools)) in self.decisions().into_iter().enumerate() {
            lines.push(row(
                if index == 0 { "tools" } else { "" },
                Line::plain(tools).with(Tone::Dim, format!("  {who}")),
            ));
        }
        if !self.usage.is_empty() {
            lines.push(row("tokens", Line::plain(tokens(&self.usage))));
        }
        match (self.cost_microusd, self.usage.is_empty()) {
            (Some(cost), _) => {
                let mut said = Line::plain(usd(cost));
                said.push(Tone::Dim, " at the prices in your config");
                if let Some(spend) = spend {
                    let total = match spend.cap_microusd {
                        Some(_) => format!(" · {} cap", spend.said()),
                        None => format!(" · {} this session", spend.said()),
                    };
                    said.push(Tone::Dim, total);
                }
                lines.push(row("cost", said));
            }
            (None, false) => lines.push(row(
                "cost",
                Line::dim("not known: a provider that answered has no price in your config"),
            )),
            (None, true) => {}
        }
        match &self.record {
            // The file and then where it is, each on a row of its own: a
            // path cut in two by the edge of the window cannot be copied.
            Ok(path) => {
                let file = path.file_name().map_or_else(
                    || path.display().to_string(),
                    |name| name.to_string_lossy().into_owned(),
                );
                lines.push(row("record", Line::plain(file)));
                if let Some(directory) = path.parent().filter(|at| !at.as_os_str().is_empty()) {
                    lines.push(row(
                        "",
                        Line::dim(format!("in {}", from_home(directory, home.as_deref()))),
                    ));
                }
            }
            Err(why) => lines.push(row("record", Line::dim(format!("none: {why}")))),
        }
        lines
    }

    /// Who let each call run or stopped it: the words for the decider, and
    /// the tools it decided on, in the order each decider first decided.
    fn decisions(&self) -> Vec<(String, String)> {
        let mut groups: Vec<(String, Vec<(String, usize)>)> = Vec::new();
        for call in &self.calls {
            let who = self.decider(call);
            let at = match groups.iter().position(|(known, _)| *known == who) {
                Some(at) => at,
                None => {
                    groups.push((who, Vec::new()));
                    groups.len() - 1
                }
            };
            let tools = &mut groups[at].1;
            match tools.iter_mut().find(|(name, _)| *name == call.name) {
                Some((_, times)) => *times += 1,
                None => tools.push((call.name.clone(), 1)),
            }
        }
        groups
            .into_iter()
            .map(|(who, tools)| {
                let tools: Vec<String> = tools
                    .into_iter()
                    .map(|(name, times)| match times {
                        1 => name,
                        n => format!("{name} ×{n}"),
                    })
                    .collect();
                (who, tools.join(", "))
            })
            .collect()
    }

    /// Who decided one call, in the person's words.
    ///
    /// The record names the part of the policy that decided. Only the screen
    /// knows which calls the person was asked about, and what they said.
    fn decider(&self, call: &Call) -> String {
        let asked = self
            .answers
            .iter()
            .find(|(id, _)| *id == call.id)
            .map(|(_, answer)| *answer);
        let said = match (asked, call.ran, call.decided_by.as_str()) {
            (Some(Answer::Yes | Answer::Always), true, _) => "allowed by you",
            (Some(Answer::No), false, _) => "refused by you",
            (_, true, "rules") => "allowed by your rules",
            (_, true, "allowlist") => "allowed by your allowlist",
            (_, true, "no_policy") => "ran with no policy set",
            (_, true, "callback") => "allowed without asking",
            (_, true, "settlement") => "settled after a restart",
            (_, false, "rules") => "refused by your rules",
            (_, false, "allowlist") => "refused, not on your allowlist",
            (_, false, "denylist") => "refused by your denylist",
            (_, false, "per_turn_cap") => "refused by the limit on calls in a turn",
            (_, false, "audit_guard") => "refused, the audit log could not be written",
            (_, false, "callback") => "refused",
            (_, true, other) => return format!("allowed by {other}"),
            (_, false, other) => return format!("refused by {other}"),
        };
        said.to_string()
    }
}

/// A directory as a person would write it: `~` for their home.
pub(super) fn from_home(directory: &Path, home: Option<&Path>) -> String {
    match home.and_then(|home| directory.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Some(rest) => format!("~{}{}", std::path::MAIN_SEPARATOR, rest.display()),
        None => directory.display().to_string(),
    }
}

/// One row of the receipt: a dim label, then what it says.
fn row(label: &str, said: Line) -> Line {
    let mut line = Line::dim(format!("    {label:<8} "));
    line.0.extend(said.0);
    line
}

/// The tokens of a turn in full, as a record is read: `14,210 in · 1,932
/// out`, or `23,480 in (21,172 from cache) · 310 out` when a provider read
/// part of the prompt from its cache.
pub(super) fn tokens(usage: &Usage) -> String {
    // "In" is everything the model was sent. A provider counts what it
    // read from its cache apart, and left out, the figure would read as a
    // prompt a fraction of its size.
    let sent = usage
        .input_tokens
        .saturating_add(usage.cache_read_tokens)
        .saturating_add(usage.cache_creation_tokens);
    let mut cached = Vec::new();
    if usage.cache_read_tokens > 0 {
        cached.push(format!("{} from cache", grouped(usage.cache_read_tokens)));
    }
    if usage.cache_creation_tokens > 0 {
        cached.push(format!(
            "{} written to cache",
            grouped(usage.cache_creation_tokens)
        ));
    }
    let mut said = format!("{} in", grouped(sent));
    if !cached.is_empty() {
        said.push_str(&format!(" ({})", cached.join(", ")));
    }
    said.push_str(&format!(" · {} out", grouped(usage.output_tokens)));
    said
}

/// A number with its thousands set apart: `14,210`.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut said = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            said.push(',');
        }
        said.push(digit);
    }
    said
}

/// The tokens a turn took, in the few characters the line under it has:
/// `14k tokens in, 1.9k out`.
pub(crate) fn tokens_in_short(tokens_in: u64, tokens_out: u64) -> String {
    format!("{} tokens in, {} out", count(tokens_in), count(tokens_out))
}

/// Millionths of a dollar as dollars: `$0.04`, `$12.50`. An amount under a
/// cent keeps four places, `$0.0031`, since `$0.00` would read as nothing.
pub(crate) fn usd(microusd: u64) -> String {
    if microusd == 0 {
        return "$0.00".to_string();
    }
    if microusd < 10_000 {
        // Never shown as less than it is: a ten-thousandth is the least.
        let ten_thousandths = microusd.div_ceil(100);
        return format!("$0.{ten_thousandths:04}");
    }
    let cents = (microusd + 5_000) / 10_000;
    format!("${}.{:02}", cents / 100, cents % 100)
}

/// A cap as it was written: `$5` for five dollars, `$2.50` otherwise.
fn round_usd(microusd: u64) -> String {
    if microusd.is_multiple_of(1_000_000) {
        format!("${}", microusd / 1_000_000)
    } else {
        usd(microusd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt(calls: &[(&str, &str, bool, &str)]) -> Receipt {
        Receipt {
            turn: "turn_01maqgm5z0e9nv59tdwh9edd1r".to_string(),
            requests: 4,
            duration_ms: 38_400,
            answered_by: vec![("sonnet".to_string(), "claude".to_string())],
            calls: calls
                .iter()
                .map(|(id, name, ran, decided_by)| Call {
                    id: (*id).to_string(),
                    name: (*name).to_string(),
                    ran: *ran,
                    decided_by: (*decided_by).to_string(),
                })
                .collect(),
            usage: Usage {
                input_tokens: 14_210,
                output_tokens: 1_932,
                ..Usage::default()
            },
            cost_microusd: Some(41_300),
            record: Ok(turns().join("turn_01maqgm5z0e9nv59tdwh9edd1r.json")),
            answers: Vec::new(),
            setups: vec![(
                "claude".to_string(),
                "setup_4yctm7dkwra53rjf4j5rtbpvdw".to_string(),
            )],
        }
    }

    /// A home directory, written as the system the tests run on writes one.
    fn home() -> PathBuf {
        PathBuf::from("home").join("dana")
    }

    /// Where a conversation's records are, under that home.
    fn turns() -> PathBuf {
        home().join("data").join("turns").join("conv_01abc")
    }

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn tokens_in_are_the_whole_prompt_with_the_cached_part_named() {
        let usage = Usage {
            input_tokens: 2_308,
            output_tokens: 310,
            cache_read_tokens: 21_172,
            ..Usage::default()
        };
        assert_eq!(tokens(&usage), "23,480 in (21,172 from cache) · 310 out");

        let written = Usage {
            input_tokens: 500,
            output_tokens: 10,
            cache_read_tokens: 1_000,
            cache_creation_tokens: 2_000,
            ..Usage::default()
        };
        assert_eq!(
            tokens(&written),
            "3,500 in (1,000 from cache, 2,000 written to cache) · 10 out"
        );

        let plain = Usage {
            input_tokens: 14_210,
            output_tokens: 1_932,
            ..Usage::default()
        };
        assert_eq!(tokens(&plain), "14,210 in · 1,932 out");
    }

    #[test]
    fn money_is_said_to_the_cent_and_never_as_nothing() {
        assert_eq!(usd(0), "$0.00");
        assert_eq!(usd(1), "$0.0001");
        assert_eq!(usd(3_100), "$0.0031");
        assert_eq!(usd(9_999), "$0.0100");
        assert_eq!(usd(41_300), "$0.04");
        assert_eq!(usd(45_000), "$0.05");
        assert_eq!(usd(12_500_000), "$12.50");
        assert_eq!(round_usd(5_000_000), "$5");
        assert_eq!(round_usd(2_500_000), "$2.50");
    }

    #[test]
    fn spending_is_said_against_its_cap_when_there_is_one() {
        let capped = Spend {
            spent_microusd: 310_000,
            cap_microusd: Some(5_000_000),
        };
        assert_eq!(capped.said(), "$0.31 of $5");
        let free = Spend {
            spent_microusd: 310_000,
            cap_microusd: None,
        };
        assert_eq!(free.said(), "$0.31");
    }

    #[test]
    fn the_line_shows_a_cost_or_else_the_tokens_and_then_the_record() {
        let priced = receipt(&[]).brief();
        assert_eq!(
            priced.parts(Some("14k tokens in, 1.9k out".to_string())),
            ["$0.04", "recorded …9edd1r"]
        );

        let mut unpriced = receipt(&[]);
        unpriced.cost_microusd = None;
        assert_eq!(
            unpriced
                .brief()
                .parts(Some("14k tokens in, 1.9k out".to_string())),
            ["14k tokens in, 1.9k out", "recorded …9edd1r"]
        );

        // A record that could not be written is not claimed.
        let mut lost = receipt(&[]);
        lost.record = Err("disk full".to_string());
        assert_eq!(lost.brief().parts(None), ["$0.04"]);
        assert_eq!(lost.not_recorded(), Some("disk full"));
    }

    #[test]
    fn the_receipt_says_who_let_each_call_run() {
        let receipt = receipt(&[
            ("a", "read_file", true, "callback"),
            ("b", "read_file", true, "callback"),
            ("c", "grep", true, "callback"),
            ("d", "bash", true, "callback"),
            ("e", "bash", false, "callback"),
            ("f", "fetch", false, "denylist"),
        ])
        .answered(vec![
            ("d".to_string(), Answer::Yes),
            ("e".to_string(), Answer::No),
        ]);
        let spend = Spend {
            spent_microusd: 310_000,
            cap_microusd: Some(5_000_000),
        };
        let within = PathBuf::from("~")
            .join("data")
            .join("turns")
            .join("conv_01abc");
        assert_eq!(
            text(&receipt.lines_from(Some(spend), Some(home()))),
            [
                "  turn_01maqgm5z0e9nv59tdwh9edd1r · 4 requests · 38s",
                "    model    sonnet from provider claude",
                "    setup    setup_4yctm7dkwra53rjf4j5rtbpvdw",
                "    tools    read_file ×2, grep  allowed without asking",
                "             bash  allowed by you",
                "             bash  refused by you",
                "             fetch  refused by your denylist",
                "    tokens   14,210 in · 1,932 out",
                "    cost     $0.04 at the prices in your config · $0.31 of $5 cap",
                "    record   turn_01maqgm5z0e9nv59tdwh9edd1r.json",
                &format!("             in {}", within.display()),
            ]
        );

        // A provider that took over has a setup of its own, told apart
        // by the provider's name.
        let mut failed_over = receipt.clone();
        failed_over.setups.push((
            "backup".to_string(),
            "setup_5h3q0c2n8x9j7m4k6t1v0w2y3z".to_string(),
        ));
        let lines = text(&failed_over.lines_from(None, Some(home())));
        assert_eq!(
            lines[2..4],
            [
                "    setup    setup_4yctm7dkwra53rjf4j5rtbpvdw",
                "             setup_5h3q0c2n8x9j7m4k6t1v0w2y3z for provider backup",
            ]
        );

        // A record somewhere else is shown where it is.
        let elsewhere = receipt.lines_from(None, Some(PathBuf::from("other").join("home")));
        assert_eq!(
            elsewhere.last().map(Line::text),
            Some(format!("             in {}", turns().display()))
        );
    }

    #[test]
    fn a_turn_without_a_price_says_so_and_shows_no_dollars() {
        let mut receipt = receipt(&[]);
        receipt.cost_microusd = None;
        let lines = text(&receipt.lines(None));
        assert!(
            lines.contains(
                &"    cost     not known: a provider that answered has no price in your config"
                    .to_string()
            ),
            "{lines:?}"
        );
        assert!(lines.iter().all(|line| !line.contains('$')), "{lines:?}");
    }

    #[test]
    fn a_turn_that_was_not_recorded_says_why() {
        let turn = TurnId::new();
        let receipt = Receipt::unrecorded(&turn, "no place to keep it".to_string());
        let lines = text(&receipt.lines(None));
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains(&turn.to_string()));
        assert_eq!(lines[1], "    record   none: no place to keep it");
    }
}
