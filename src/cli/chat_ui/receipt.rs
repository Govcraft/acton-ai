//! What a turn of the chat took, read from its record.
//!
//! The line under a finished turn says how many tools it called, how long it
//! took, what it cost and that it was recorded. `/receipt` says the rest:
//! which model answered, who let each tool call run, the tokens, and where
//! the record is. The figures are the library's [`TurnReceipt`], so they say
//! what the record says and nothing else. The words are here, with where the
//! record went.
//!
//! A cost is shown only when the record has one, which takes a price for
//! every provider that answered. Without one the tokens stand in its place.
//!
//! A ChatGPT plan has no price at all. What it used is said in tokens, with
//! the cap on them when the person set one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::agents::{AgentSource, RanAs};
use crate::approval::make_safe;
use crate::messages::Usage;
use crate::record::{DecidedAlike, TurnReceipt, Verdict};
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
    /// What it cost at the least, when a request did not report all its
    /// tokens.
    pub at_least_microusd: Option<u64>,
    /// The end of the turn's id, when its record is on disk.
    pub recorded: Option<String>,
}

impl Brief {
    /// The parts this adds to the line, in the order they are shown.
    /// `tokens` is said in place of a cost there is no price for.
    pub(crate) fn parts(&self, tokens: Option<String>) -> Vec<String> {
        let mut parts = Vec::new();
        match (self.cost_microusd, self.at_least_microusd) {
            (Some(cost), _) => parts.push(usd(cost)),
            (None, Some(cost)) => parts.push(format!("at least {}", usd(cost))),
            (None, None) => parts.extend(tokens),
        }
        if let Some(id) = &self.recorded {
            parts.push(format!("recorded …{id}"));
        }
        parts
    }
}

use crate::accounting::UsageSnapshot;
pub(crate) use crate::accounting::{PlanUse, SpendSoFar as Spend};

impl Spend {
    /// `$0.31 of $5`, or `$0.31` without a cap. `about $0.31` when part of
    /// the figure is an estimate, because a provider reported no usage.
    pub(crate) fn said(self) -> String {
        let about = if self.estimated { "about " } else { "" };
        match self.cap_microusd {
            Some(cap) => {
                let whose = if self.one_provider {
                    " provider cap"
                } else {
                    ""
                };
                let spent = usd(self.spent_microusd);
                format!("{about}{spent} of {}{whose}", round_usd(cap))
            }
            None => format!("{about}{}", usd(self.spent_microusd)),
        }
    }
}

/// What has been spent, as the status row and the receipt show it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Spends {
    /// Against the cap over everything, or without one.
    pub(crate) all: Option<Spend>,
    /// Against the cap on a provider, for each that such a cap refuses
    /// before the one over everything does.
    pub(crate) on: BTreeMap<String, Spend>,
}

impl Spends {
    /// What `usage` says for a chat that can be on any of `providers`.
    pub(crate) fn of(usage: &UsageSnapshot, providers: impl Iterator<Item = String>) -> Self {
        let on = providers.filter_map(|name| {
            let spend = usage.spend_on(&name).filter(|spend| spend.one_provider)?;
            Some((name, spend))
        });
        Self {
            all: usage.spend(),
            on: on.collect(),
        }
    }

    /// The figure to show while `provider` answers.
    pub(crate) fn while_on(&self, provider: &str) -> Option<Spend> {
        self.on.get(provider).copied().or(self.all)
    }
}

impl From<Option<Spend>> for Spends {
    fn from(all: Option<Spend>) -> Self {
        Self {
            all,
            on: BTreeMap::new(),
        }
    }
}

/// Every provider of this chat that is a ChatGPT plan, by name.
pub(crate) type Plans = BTreeMap<String, PlanUse>;

impl PlanUse {
    /// `412k of 2.0M tokens`, `412k tokens` without a cap, and nothing
    /// before the first request without one.
    pub(crate) fn tokens(self) -> Option<String> {
        match self.cap_tokens {
            Some(cap) => Some(format!(
                "{} of {} tokens",
                count(self.used_tokens),
                count(cap)
            )),
            None if self.used_tokens > 0 => Some(format!("{} tokens", count(self.used_tokens))),
            None => None,
        }
    }

    /// The same after the words that say what is being used.
    pub(crate) fn said(self) -> String {
        match self.tokens() {
            Some(tokens) => format!("{PLAN} · {tokens}"),
            None => PLAN.to_string(),
        }
    }
}

/// What a ChatGPT plan is called wherever the chat names it.
pub(crate) const PLAN: &str = "ChatGPT plan";

/// What one turn took, and where its record is.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Receipt {
    /// What the turn's record says.
    took: TurnReceipt,
    /// Where the record is, or why there is none.
    record: Result<PathBuf, String>,
}

impl Receipt {
    /// What a turn's record says. `written` is where the record goes, or
    /// why there is none.
    pub(crate) const fn of(took: TurnReceipt, written: Result<PathBuf, String>) -> Self {
        Self {
            took,
            record: written,
        }
    }

    /// The web pages the turn drew on, as its record has them.
    pub(crate) fn sources(&self) -> &[crate::tools::Source] {
        &self.took.sources
    }

    /// A turn nothing could be recorded of, and why.
    pub(crate) fn unrecorded(turn: &TurnId, why: String) -> Self {
        Self {
            took: TurnReceipt::empty(turn),
            record: Err(why),
        }
    }

    /// The record could not be written after all, and why.
    #[must_use]
    pub(crate) fn not_kept(mut self, why: String) -> Self {
        self.record = Err(why);
        self
    }

    /// What the turn cost at the least, when it is only the tokens of some
    /// requests that are not known.
    fn at_least(&self) -> Option<u64> {
        let took = &self.took;
        let is_partial = took.cost_microusd.is_none() && took.unreported > 0;
        took.at_least_microusd.filter(|_| is_partial)
    }

    /// What the line under the turn says of it.
    pub(crate) fn brief(&self) -> Brief {
        let turn = self.took.turn.to_string();
        let tail = turn.len().saturating_sub(SHORT_ID);
        Brief {
            cost_microusd: self.took.cost_microusd,
            at_least_microusd: self.at_least(),
            recorded: self
                .record
                .is_ok()
                .then(|| turn.get(tail..).unwrap_or(&turn).to_string()),
        }
    }

    /// The whole receipt, for `/receipt`. `spends` is where the session's
    /// spending stands now.
    pub(crate) fn lines(&self, spends: &Spends, plans: &Plans) -> Vec<Line> {
        self.lines_from(spends, plans, dirs::home_dir())
    }

    /// [`lines`](Self::lines), with the home directory that paths are
    /// shortened against.
    fn lines_from(&self, spends: &Spends, plans: &Plans, home: Option<PathBuf>) -> Vec<Line> {
        let mut head = Line::plain("  ").with(Tone::Strong, self.took.turn.to_string());
        let requests = match self.took.requests {
            1 => "1 request".to_string(),
            n => format!("{n} requests"),
        };
        head.push(
            Tone::Dim,
            format!(" · {requests} · {}", elapsed(self.took.duration_ms / 1_000)),
        );
        let mut lines = vec![head];

        if let Some(agent) = &self.took.agent {
            lines.push(row("agent", said_of_agent(agent, home.as_deref())));
        }
        for (index, by) in self.took.answered_by.iter().enumerate() {
            lines.push(row(
                if index == 0 { "model" } else { "" },
                Line::plain(by.model.clone())
                    .with(Tone::Dim, format!(" from provider {}", by.provider)),
            ));
        }
        for (index, setup) in self.took.setups.iter().enumerate() {
            let mut said = Line::plain(setup.id().to_string());
            // The first is the turn's own. Another is a provider's that
            // took over, and is told apart by its name.
            if index > 0 {
                said.push(Tone::Dim, format!(" for provider {}", setup.provider()));
            }
            lines.push(row(if index == 0 { "setup" } else { "" }, said));
        }
        for (index, (who, tools)) in self.decisions().into_iter().enumerate() {
            lines.push(row(
                if index == 0 { "tools" } else { "" },
                Line::plain(tools).with(Tone::Dim, format!("  {who}")),
            ));
        }
        let unreported = self.took.unreported;
        let counted = tokens(&self.took.usage);
        match (self.took.usage.is_empty(), unreported) {
            (true, 0) => {}
            (true, _) => lines.push(row("tokens", Line::plain("not known"))),
            (false, 0) => lines.push(row("tokens", Line::plain(counted))),
            (false, _) => lines.push(row("tokens", Line::plain(format!("at least {counted}")))),
        }
        if unreported > 0 {
            let all = self.took.requests;
            let said = format!("{unreported} of {all} requests did not report all their tokens");
            lines.push(row("", Line::dim(said)));
        }
        let at_least = self.at_least();
        let known = self.took.cost_microusd.or(at_least);
        match (known, self.took.usage.is_empty()) {
            (Some(cost), _) => {
                let mut said = Line::plain(match at_least {
                    Some(cost) => format!("at least {}", usd(cost)),
                    None => usd(cost),
                });
                said.push(Tone::Dim, " at the prices in your config");
                // The cap is the one that refuses the last provider first.
                let last = self.took.answered_by.last();
                let spend = last.map_or(spends.all, |by| spends.while_on(&by.provider));
                if let Some(spend) = spend {
                    let total = match spend.cap_microusd {
                        Some(_) if spend.one_provider => format!(" · {}", spend.said()),
                        Some(_) => format!(" · {} cap", spend.said()),
                        None => format!(" · {} this session", spend.said()),
                    };
                    said.push(Tone::Dim, total);
                }
                lines.push(row("cost", said));
            }
            (None, false) => match self.took.on_plan(plans) {
                // A plan has no price to be missing. What it has used in
                // all is said in tokens, against the cap when there is one.
                Some(plan) => {
                    let mut said = Line::plain(PLAN);
                    said.push(
                        Tone::Dim,
                        " · counts against your plan's limits, not dollars",
                    );
                    lines.push(row("cost", said));
                    let what = match (plan.cap_tokens, plan.tokens()) {
                        (Some(cap), _) => Some(format!(
                            "{} of your {} token cap{}",
                            count(plan.used_tokens),
                            count(cap),
                            if plan.shared {
                                ", for all providers on your plan"
                            } else if plan.whole_provider {
                                ", for all models of the provider"
                            } else {
                                ""
                            }
                        )),
                        (None, tokens) => tokens.map(|tokens| format!("{tokens} this session")),
                    };
                    if let Some(what) = what {
                        lines.push(row("", Line::dim(what)));
                    }
                }
                None => lines.push(row(
                    "cost",
                    Line::dim("not known: a provider that answered has no price in your config"),
                )),
            },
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
        lines.extend(super::sources::lines(&self.took.sources));
        lines
    }

    /// Who let each call run or stopped it, and the tools it was about.
    fn decisions(&self) -> Vec<(&'static str, String)> {
        let groups = self.took.decisions().into_iter();
        groups
            .map(|DecidedAlike { verdict, tools }| {
                let tools: Vec<String> = tools
                    .into_iter()
                    .map(|(name, times)| match times {
                        1 => name,
                        n => format!("{name} ×{n}"),
                    })
                    .collect();
                (decided(verdict), tools.join(", "))
            })
            .collect()
    }
}

/// Who decided a call, in the person's words.
const fn decided(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::AllowedByPerson => "allowed by you",
        Verdict::AllowedAlways => "allowed by your \"always\"",
        Verdict::AllowedByAllowlist => "allowed by your allowlist",
        Verdict::AllowedByRules => "allowed by your rules",
        Verdict::AllowedUnasked => "allowed without asking",
        Verdict::AllowedWithoutPolicy => "ran with no policy set",
        Verdict::SettledAfterRestart => "settled after a restart",
        Verdict::Allowed => "allowed",
        Verdict::RefusedByPerson => "refused by you",
        Verdict::RefusedUnanswered => "refused, nobody answered",
        Verdict::RefusedByMode => "refused by the approval mode",
        Verdict::RefusedTooLong => "refused, too long to read before a yes",
        Verdict::RefusedBeforeThePlan => "refused, a plan comes first",
        Verdict::RefusedByRules => "refused by your rules",
        Verdict::RefusedNotListed => "refused, not on your allowlist",
        Verdict::RefusedByDenylist => "refused by your denylist",
        Verdict::RefusedOverLimit => "refused by the limit on calls in a turn",
        Verdict::RefusedUnaudited => "refused, the audit log could not be written",
        Verdict::Refused => "refused",
    }
}

/// Which agent answered, which version of it, and where its file is.
fn said_of_agent(agent: &RanAs, home: Option<&Path>) -> Line {
    let from = agent.from.as_ref().map(|from| {
        let whose = match from.source {
            AgentSource::Project => "the project's, ",
            _ => "",
        };
        format!(" · {whose}{}", make_safe(&from_home(&from.path, home)))
    });
    let version = format!(" · version …{}", agent.id.short());
    let about = [Some(version), from].into_iter().flatten();
    Line::plain(make_safe(&agent.name)).with(Tone::Dim, about.collect::<String>())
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
    let sent = usage.sent_tokens();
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
pub(crate) fn grouped(number: u64) -> String {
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
    use crate::agents::{AgentFile, AgentFrom};
    use crate::approval::desk::DecidedBy;
    use crate::policy::Decider;
    use crate::record::{AnsweredBy, DecidedCall, Setup};

    fn receipt(calls: &[(&str, bool, Option<DecidedBy>, Decider)]) -> Receipt {
        let turn = TurnId::parse("turn_01maqgm5z0e9nv59tdwh9edd1r").expect("a turn's id");
        let mut took = TurnReceipt::empty(&turn);
        took.requests = 4;
        took.duration_ms = 38_400;
        took.answered_by = vec![AnsweredBy {
            model: "sonnet".to_string(),
            provider: "claude".to_string(),
        }];
        took.calls = calls
            .iter()
            .map(|(name, ran, decided_by, decider)| DecidedCall {
                id: String::new(),
                name: (*name).to_string(),
                ran: *ran,
                decided_by: *decided_by,
                decider: Some(*decider),
            })
            .collect();
        took.usage = Usage {
            input_tokens: 14_210,
            output_tokens: 1_932,
            ..Usage::default()
        };
        took.cost_microusd = Some(41_300);
        took.setups = vec![setup("setup_4yctm7dkwra53rjf4j5rtbpvdw", "claude")];
        Receipt {
            took,
            record: Ok(turns().join("turn_01maqgm5z0e9nv59tdwh9edd1r.json")),
        }
    }

    /// A setup as a record holds it.
    fn setup(id: &str, provider: &str) -> Setup {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "provider": provider,
            "parts": {}
        }))
        .expect("a setup")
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
    fn an_agent_is_said_with_its_version_and_its_file() {
        let agent = AgentFile::new("pirate", "Talks like one.");
        let version = agent.id().short();
        let at = home().join(".agents").join("agents").join("pirate.md");
        let said = |source| {
            let from: AgentFrom = serde_json::from_value(serde_json::json!({
                "source": source,
                "path": at,
            }))
            .expect("it reads");
            said_of_agent(&RanAs::new(&agent, Some(from)), Some(&home())).text()
        };
        let place = from_home(&at, Some(&home()));
        assert_eq!(
            said("own"),
            format!("pirate · version …{version} · {place}")
        );
        assert!(said("project").ends_with(&format!(" · the project's, {place}")));
        let made_by_code = said_of_agent(&RanAs::new(&agent, None), None).text();
        assert_eq!(made_by_code, format!("pirate · version …{version}"));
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
            estimated: false,
            unpriced: false,
            one_provider: false,
        };
        assert_eq!(capped.said(), "$0.31 of $5");
        let free = Spend {
            spent_microusd: 310_000,
            cap_microusd: None,
            estimated: false,
            unpriced: false,
            one_provider: false,
        };
        assert_eq!(free.said(), "$0.31");

        // The cap on the provider in use, when that refuses first.
        let own = Spend {
            one_provider: true,
            ..capped
        };
        assert_eq!(own.said(), "$0.31 of $5 provider cap");
        let spends = Spends {
            all: Some(free),
            on: BTreeMap::from([("claude".to_string(), own)]),
        };
        assert_eq!(spends.while_on("claude"), Some(own));
        assert_eq!(spends.while_on("local"), Some(free));
    }

    #[test]
    fn the_line_shows_a_cost_or_else_the_tokens_and_then_the_record() {
        let priced = receipt(&[]).brief();
        assert_eq!(
            priced.parts(Some("14k tokens in, 1.9k out".to_string())),
            ["$0.04", "recorded …9edd1r"]
        );

        let mut unpriced = receipt(&[]);
        unpriced.took.cost_microusd = None;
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
        assert_eq!(lost.record, Err("disk full".to_string()));
    }

    /// The known part looked like all of it.
    #[test]
    fn a_cost_that_is_not_known_in_full_says_so() {
        let mut partly = receipt(&[]);
        partly.took.cost_microusd = None;
        partly.took.at_least_microusd = Some(2_900);
        partly.took.unreported = 1;
        assert_eq!(
            partly.brief().parts(Some("14k tokens in".to_string())),
            ["at least $0.0029", "recorded …9edd1r"]
        );
        let lines: Vec<String> = partly
            .lines(&Spends::default(), &Plans::default())
            .iter()
            .map(Line::text)
            .collect();
        let at = lines
            .iter()
            .position(|line| line.contains("at least 14,210 in"));
        assert!(lines.iter().any(|line| line.contains("at least $0.0029")));
        let next = &lines[at.expect("the tokens") + 1];
        assert!(
            next.contains("1 of 4 requests did not report all their tokens"),
            "{lines:?}"
        );

        // A provider without a price says nothing of a least cost.
        partly.took.unreported = 0;
        assert_eq!(partly.brief().at_least_microusd, None);
    }

    #[test]
    fn the_receipt_says_who_let_each_call_run() {
        let receipt = receipt(&[
            (
                "read_file",
                true,
                Some(DecidedBy::ReadOnly),
                Decider::Callback,
            ),
            (
                "read_file",
                true,
                Some(DecidedBy::ReadOnly),
                Decider::Callback,
            ),
            // An older record, which does not say who.
            ("grep", true, None, Decider::Callback),
            ("bash", true, Some(DecidedBy::Person), Decider::Callback),
            ("bash", false, Some(DecidedBy::Declined), Decider::Callback),
            ("fetch", false, Some(DecidedBy::Rule), Decider::Denylist),
        ]);
        let spend = Spend {
            spent_microusd: 310_000,
            cap_microusd: Some(5_000_000),
            estimated: false,
            unpriced: false,
            one_provider: false,
        };
        let within = PathBuf::from("~")
            .join("data")
            .join("turns")
            .join("conv_01abc");
        assert_eq!(
            text(&receipt.lines_from(&Some(spend).into(), &Plans::new(), Some(home()))),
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
        failed_over
            .took
            .setups
            .push(setup("setup_5h3q0c2n8x9j7m4k6t1v0w2y3z", "backup"));
        let lines = text(&failed_over.lines_from(&Spends::default(), &Plans::new(), Some(home())));
        assert_eq!(
            lines[2..4],
            [
                "    setup    setup_4yctm7dkwra53rjf4j5rtbpvdw",
                "             setup_5h3q0c2n8x9j7m4k6t1v0w2y3z for provider backup",
            ]
        );

        // A record somewhere else is shown where it is.
        let elsewhere = receipt.lines_from(
            &Spends::default(),
            &Plans::new(),
            Some(PathBuf::from("other").join("home")),
        );
        assert_eq!(
            elsewhere.last().map(Line::text),
            Some(format!("             in {}", turns().display()))
        );
    }

    #[test]
    fn a_turn_without_a_price_says_so_and_shows_no_dollars() {
        let mut receipt = receipt(&[]);
        receipt.took.cost_microusd = None;
        let lines = text(&receipt.lines(&Spends::default(), &Plans::new()));
        assert!(
            lines.contains(
                &"    cost     not known: a provider that answered has no price in your config"
                    .to_string()
            ),
            "{lines:?}"
        );
        assert!(lines.iter().all(|line| !line.contains('$')), "{lines:?}");
    }

    fn plan(used_tokens: u64, cap_tokens: Option<u64>) -> Plans {
        Plans::from([(
            "claude".to_string(),
            PlanUse {
                used_tokens,
                cap_tokens,
                shared: false,
                whole_provider: false,
            },
        )])
    }

    #[test]
    fn a_plan_is_said_in_tokens_and_against_its_cap_when_it_has_one() {
        let said = |used, cap| {
            PlanUse {
                used_tokens: used,
                cap_tokens: cap,
                shared: false,
                whole_provider: false,
            }
            .said()
        };
        assert_eq!(said(0, None), "ChatGPT plan");
        assert_eq!(said(412_000, None), "ChatGPT plan · 412k tokens");
        assert_eq!(
            said(412_000, Some(2_000_000)),
            "ChatGPT plan · 412k of 2.0M tokens"
        );
        // A cap is shown from the start: it is what the person set.
        assert_eq!(said(0, Some(2_000_000)), "ChatGPT plan · 0 of 2.0M tokens");

        let at = |used, cap| {
            PlanUse {
                used_tokens: used,
                cap_tokens: cap,
                shared: false,
                whole_provider: false,
            }
            .at_cap()
        };
        assert!(!at(1_999_999, Some(2_000_000)));
        assert!(at(2_000_000, Some(2_000_000)));
        assert!(!at(u64::MAX, None));
    }

    #[test]
    fn a_turn_on_a_plan_says_so_where_a_cost_would_be() {
        let mut receipt = receipt(&[]);
        receipt.took.cost_microusd = None;

        let lines = text(&receipt.lines(&Spends::default(), &plan(412_000, Some(2_000_000))));
        let at = lines
            .iter()
            .position(|line| line.starts_with("    cost "))
            .expect("a cost row");
        assert_eq!(
            lines[at],
            "    cost     ChatGPT plan · counts against your plan's limits, not dollars"
        );
        assert_eq!(lines[at + 1], "             412k of your 2.0M token cap");
        assert!(
            lines.iter().all(|line| !line.contains("no price")),
            "{lines:?}"
        );

        // Without a cap the tokens are this session's.
        let lines = text(&receipt.lines(&Spends::default(), &plan(412_000, None)));
        assert!(
            lines.contains(&"             412k tokens this session".to_string()),
            "{lines:?}"
        );

        // A turn another provider had a part in is a matter of prices.
        receipt.took.answered_by.push(AnsweredBy {
            model: "m".to_string(),
            provider: "local".to_string(),
        });
        let lines = text(&receipt.lines(&Spends::default(), &plan(412_000, None)));
        assert!(
            lines
                .iter()
                .any(|line| line.contains("no price in your config")),
            "{lines:?}"
        );
        assert!(
            lines.iter().all(|line| !line.contains("ChatGPT")),
            "{lines:?}"
        );
    }

    #[test]
    fn a_turn_that_was_not_recorded_says_why() {
        let turn = TurnId::new();
        let receipt = Receipt::unrecorded(&turn, "no place to keep it".to_string());
        let lines = text(&receipt.lines(&Spends::default(), &Plans::new()));
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains(&turn.to_string()));
        assert_eq!(lines[1], "    record   none: no place to keep it");
    }
}
