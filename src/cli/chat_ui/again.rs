//! What `/again` says: what it is about to do, each run as it comes in,
//! and what the runs add up to.
//!
//! The runs are the library's: [`RunsAgain`](crate::again::RunsAgain)
//! plans and makes them. Everything here is plain data in and lines out,
//! but for [`Ear`], which hears the runs' reports for the chat's loop.

use std::path::Path;

use acton_reactive::prelude::*;
use tokio::sync::mpsc;

use crate::again::{
    Compared, Difference, NeedsYes, NotOnRecord, PassRate, PromptChange, PromptFrom, RateChange,
    Run, RunEnding, RunFinished, RunPlan, RunSet, RunsFinished, Tally, ToolsRun, WhyNoCopy,
};
use crate::approval::{make_safe, Change, Extent, Limits};
use crate::case::CheckFailure;
use crate::cli::commands::eval::doubted;
use crate::cli::output::CUT_OFF_IN_CHAT;
use crate::cli::settings::tilde;
use crate::facade::ActonAI;
use crate::providers::ProviderLocation;

use super::receipt::{tokens_in_short, usd};
use super::text::{elapsed, truncate, width, Line, Tone};

/// How much of a setting's value is shown.
const VALUE: usize = 40;

/// How wide a run's row is, so that its figures end in one column.
const ROW: usize = 78;

/// What the runs report.
#[derive(Debug, Clone)]
pub(crate) enum Report {
    Ran(Run),
    Over(RunsFinished),
}

/// Hears the runs' reports and hands them to the chat's loop, which waits
/// for them and for the keyboard at once.
#[acton_actor]
pub(crate) struct Ear {
    tell: Option<mpsc::UnboundedSender<Report>>,
}

impl Ear {
    /// Starts one, with where its reports come out. That end closes when
    /// the runtime goes down.
    pub(crate) async fn open(ai: &ActonAI) -> (ActorHandle, mpsc::UnboundedReceiver<Report>) {
        let (tell, reports) = mpsc::unbounded_channel();
        let mut runtime = ai.runtime().clone();
        let mut ear = runtime.new_actor::<Self>();
        ear.model.tell = Some(tell);
        ear.act_on_sync::<RunFinished>(|ear, ctx| {
            ear.model.pass(Report::Ran(ctx.message().run.clone()));
        });
        ear.act_on_sync::<RunsFinished>(|ear, ctx| {
            ear.model.pass(Report::Over(ctx.message().clone()));
        });
        (ear.start().await, reports)
    }

    fn pass(&self, report: Report) {
        if let Some(tell) = &self.tell {
            // A loop that has gone waits for nothing.
            let _ = tell.send(report);
        }
    }
}

/// The parts of a turn's request that its record does not hold, by the
/// names the person is told.
fn named(missing: &[NotOnRecord]) -> String {
    let names: Vec<&str> = missing
        .iter()
        .map(|part| match part {
            NotOnRecord::SystemPrompt => "system prompt",
            NotOnRecord::ModelSettings => "model settings",
            NotOnRecord::ToolRounds => "limit on tool rounds",
        })
        .collect();
    names.join(", ")
}

/// Where a provider is.
fn place(location: &ProviderLocation) -> String {
    match location {
        ProviderLocation::ThisMachine => "on this machine".to_string(),
        other => match other.host() {
            Some(host) => format!("at {host}"),
            None => "at an address its client doesn't tell".to_string(),
        },
    }
}

/// That the turn goes to `location`, which it was not sent to.
fn goes_to(location: &ProviderLocation) -> Line {
    Line::plain(format!(
        "    the turn and the conversation before it go {}, where this turn was not sent",
        match location.host() {
            Some(host) => format!("to {host}"),
            None => "to that address".to_string(),
        }
    ))
}

/// What the runs as set now are sent otherwise than those as recorded, a
/// line to each thing.
fn differences(plan: &RunPlan, now: &Compared) -> Vec<Line> {
    let mut said: Vec<(String, String)> = Vec::new();
    let mut prompt = Vec::new();
    let or_unset = |value: &Option<String>| match value {
        Some(value) => truncate(value, VALUE),
        None => "not set".to_string(),
    };
    let asks = |model: &str, location| format!("{model} {}", place(location));
    let (was, is) = (
        asks(&plan.model, &plan.location),
        asks(&now.model, &now.location),
    );
    if was != is {
        said.push(("model".to_string(), format!("{was} → {is}")));
    }
    for difference in &now.differs {
        match difference {
            Difference::Agent { from, to } => {
                let name = |agent: &Option<String>| match agent {
                    Some(name) => truncate(&make_safe(name), VALUE),
                    None => "none".to_string(),
                };
                said.push((
                    "agent".to_string(),
                    format!("{} → {}", name(from), name(to)),
                ));
            }
            Difference::Provider { from, to } if was == is => {
                said.push(("provider".to_string(), format!("{from} → {to}")));
            }
            Difference::Setting { name, from, to } => said.push((
                match name.as_str() {
                    "reasoning_effort" => "effort".to_string(),
                    name => name.replace('_', " "),
                },
                format!("{} → {}", or_unset(from), or_unset(to)),
            )),
            Difference::ToolRounds { from, to } => {
                said.push(("tool rounds".to_string(), format!("{from} → {to}")));
            }
            Difference::Prompt(change) => prompt.push(prompt_change(change)),
            // The line on the model says it.
            _ => {}
        }
    }
    said.append(&mut prompt);
    let column = said.iter().map(|(what, _)| width(what)).max().unwrap_or(0);
    said.into_iter()
        .map(|(what, how)| {
            let gap = " ".repeat(column - width(&what) + 2);
            Line::dim(format!("    {what}{gap}")).with(Tone::Plain, how)
        })
        .collect()
}

fn is_of_instructions(difference: &Difference) -> bool {
    matches!(difference, Difference::Prompt(change) if change.part == PromptFrom::Instructions)
}

/// What changed in a part of the prompt: how many lines, or the day.
fn prompt_change(change: &PromptChange) -> (String, String) {
    let what = match change.part {
        PromptFrom::Instructions => "AGENTS.md",
        PromptFrom::Memory => "saved facts",
        PromptFrom::Date => "date",
        _ => "system prompt",
    };
    let how = match (&*change.from, &*change.to) {
        ("", to) => match to.lines().count() {
            _ if change.part == PromptFrom::Date => format!("not told → {}", day(to)),
            1 => "added, 1 line".to_string(),
            lines => format!("added, {lines} lines"),
        },
        (from, "") if change.part == PromptFrom::Date => format!("{} → not told", day(from)),
        // The file may be gone, or left out as the person said.
        (_, "") if change.part == PromptFrom::Instructions => "not sent now".to_string(),
        (_, "") => "taken out".to_string(),
        (from, to) if change.part == PromptFrom::Date => format!("{} → {}", day(from), day(to)),
        (from, to) => {
            let change = Change::between(from, to, Extent::Whole, &Limits::default());
            let (added, removed) = (change.added, change.removed);
            format!("changed: +{added} −{removed} lines")
        }
    };
    (what.to_string(), how)
}

/// The day that the line with the date names.
fn day(line: &str) -> &str {
    let line = line.strip_prefix("Today's date is ").unwrap_or(line);
    line.split_once('.').map_or(line, |(day, _)| day)
}

/// Whom the runs ask, and whom the turn asked when that is not the same.
/// Where the conversation goes to a service that it did not go to, that
/// stands out.
fn asks(plan: &RunPlan) -> Vec<Line> {
    let dim = |text: String| Line::dim(format!("    {text}"));
    let turn = &plan.turn_asked;
    let whom = format!(
        "asks {}: {} {}",
        plan.provider,
        plan.model,
        place(&plan.location)
    );
    let same =
        turn.model.as_ref() == Some(&plan.model) && turn.location.as_ref() == Some(&plan.location);
    if same {
        return vec![dim(format!("{whom}, as the turn did"))];
    }
    let mut lines = vec![dim(whom)];
    lines.push(dim(match (&turn.provider, &turn.model) {
        (Some(provider), Some(model)) => {
            let at = turn
                .location
                .as_ref()
                .map_or_else(|| "its record doesn't say where".to_string(), place);
            format!("the turn asked {provider}: {model}, {at}")
        }
        (Some(provider), None) => format!("the turn asked {provider}, and got no answer"),
        _ => "the turn reached no model".to_string(),
    }));
    if plan.compared.is_none() && plan.needs_yes.contains(&NeedsYes::GoesElsewhere) {
        lines.push(goes_to(&plan.location));
    }
    if plan.needs_yes.contains(&NeedsYes::AnotherModel) {
        lines.push(dim(
            "so the runs say how this model does, not how steady the turn's was".to_string(),
        ));
    }
    lines
}

/// What `/again` is about to do, said before it starts. `check` is the
/// check as the person or the model wrote it, and `cases` the file that a run
/// can find it in.
pub(crate) fn brief(plan: &RunPlan, check: Option<&str>, cases: Option<&str>) -> Vec<Line> {
    let turn = plan.turn.to_string();
    let turn = &turn[turn.len().saturating_sub(6)..];
    let times = if plan.times == 1 {
        "once more".to_string()
    } else {
        format!("{} more times", plan.times)
    };
    let folder = tilde(&plan.workspace);
    let files = if plan.copies {
        "each run on its own copy of the files"
    } else {
        "in place"
    };
    let mut lines = Vec::new();
    if let Some(now) = &plan.compared {
        lines.push(Line::plain(format!(
            "  Turn …{turn} runs {} more times: {} as recorded, {} as this chat is set now",
            plan.runs(),
            plan.times,
            plan.times
        )));
        lines.extend(differences(plan, now));
        // The one yes is for either. The turn went to one of the two at most.
        if plan.needs_yes.contains(&NeedsYes::GoesElsewhere) {
            let turn = &plan.turn_asked;
            // Two places that nobody knows are one when it is the same
            // provider.
            let was_there = |provider: &String, place: &ProviderLocation| {
                turn.location.as_ref() == Some(place)
                    && (*place != ProviderLocation::Unknown
                        || turn.provider.as_ref() == Some(provider))
            };
            let asked = [
                (&plan.provider, &plan.location),
                (&now.provider, &now.location),
            ];
            let mut places: Vec<_> = asked
                .into_iter()
                .filter(|(provider, place)| {
                    **place != ProviderLocation::ThisMachine && !was_there(provider, place)
                })
                .map(|(_, place)| place)
                .collect();
            places.dedup();
            lines.extend(places.into_iter().map(goes_to));
        }
        if now.raises_effort() {
            lines.push(Line::plain("    more effort can take each run much longer"));
        }
        lines.push(Line::dim(format!("    {files}")));
    } else {
        lines.push(Line::plain(format!("  Turn …{turn} runs {times}, {files}")));
        lines.extend(asks(plan));
    }
    let mut note = |text: String| lines.push(Line::dim(format!("    {text}")));
    if plan.copies {
        note(format!(
            "files as they are now in {folder} · a copy is removed when its run ends"
        ));
        note("files git ignores (dependencies, build output, .env) are not in a copy".to_string());
        match plan.tools {
            ToolsRun::Unasked => {
                note(
                    "tools run without asking: the sandbox refused a test write to your own files"
                        .to_string(),
                );
                note(
                    "a command can still reach the network · web_fetch needs [tool_policy]"
                        .to_string(),
                );
            }
            ToolsRun::Allowlist => {
                note("[tool_policy] decides which tools run, as in this chat".to_string());
            }
            ToolsRun::Refused => note(
                "a tool call that could change something is refused, as in this chat".to_string(),
            ),
            ToolsRun::Unproven => note(
                "no proof the sandbox protects your files here, so changes need [tool_policy]"
                    .to_string(),
            ),
            _ => note(
                "the sandbox is off, so a tool that can change something needs [tool_policy]"
                    .to_string(),
            ),
        }
    } else {
        note(match plan.no_copy {
            Some(WhyNoCopy::LeftOutByGit) => {
                format!("git ignores {folder} or has no file in it, so a copy would be without it")
            }
            _ => format!("{folder} is not in a git repository, so there is no copy to make"),
        });
        note("a tool call that could change something is refused".to_string());
    }
    if let Some(now) = &plan.compared {
        note("both are sent the same question, and what was said and read before it".to_string());
        // Only what is sent can be as it was. The files are today's.
        if now.differs.iter().any(is_of_instructions) {
            note("a run as recorded that opens AGENTS.md finds it as it is now".to_string());
        }
    } else if plan.not_on_record.is_empty() {
        note("sent as the turn was: its system prompt and its model settings".to_string());
    } else {
        note(format!(
            "not on record, so your config's is used: {}",
            named(&plan.not_on_record)
        ));
    }
    if plan.credential_replaced {
        note(
            "a credential in the system prompt is not on record: the runs are sent [redacted]"
                .to_string(),
        );
    }
    note("no MCP server, skill, session or memory tool".to_string());
    if !plan.left_out.is_empty() {
        note(format!(
            "the turn called {}, which the runs do not have",
            plan.left_out.join(", ")
        ));
    }
    if !plan.skills.is_empty() {
        note(format!(
            "the turn read the skill {}, which no run can",
            plan.skills.join(", ")
        ));
    }
    if plan.images > 0 {
        note(format!(
            "the turn was sent {} image(s), which the runs are not",
            plan.images
        ));
    }
    if !plan.live_tools.is_empty() {
        note(format!(
            "the turn called {}, and the runs do not have {}",
            plan.live_tools.join(" and "),
            if plan.live_tools.len() == 1 {
                "it"
            } else {
                "them"
            }
        ));
    }
    note(match check {
        Some(check) => format!("check: {check}"),
        None => {
            "no check: each answer's first line is shown to compare. /case proposes one".to_string()
        }
    });
    if let Some(cases) = cases.filter(|_| check.is_some()) {
        note(match plan.copies {
            true => format!("a run can open {cases}, with the check in it, unless git ignores it"),
            false => format!("a run can open {cases}, with the check in it"),
        });
    }
    let now_priced = plan.compared.as_ref().filter(|now| now.priced);
    if plan.priced || now_priced.is_some() {
        let same_model = plan.turn_asked.model.as_ref() == Some(&plan.model);
        // Two sets that ask the same provider cost alike, as far as anybody
        // can tell.
        let (now_priced, times) = match now_priced {
            Some(now) if now.provider == plan.provider => (None, plan.runs()),
            now => (now, plan.times),
        };
        let recorded = match plan.turn_cost_microusd.filter(|_| same_model) {
            Some(cost) => format!(
                "the turn cost {}, so {} like it is about {}",
                usd(cost),
                times,
                usd(cost.saturating_mul(times as u64))
            ),
            None if same_model => "what the turn cost is not known".to_string(),
            None => "what the turn costs with this model is not known".to_string(),
        };
        let now = now_priced.map(|now| match now.cost_microusd {
            Some(cost) => format!(
                "a turn like it costs about {} with {}, so {times} {} about {}",
                usd(cost),
                now.model,
                if times == 1 { "is" } else { "are" },
                usd(cost.saturating_mul(times as u64))
            ),
            None => format!("what a turn like it costs with {} is not known", now.model),
        });
        let about = match now {
            Some(now) => {
                if plan.priced {
                    note(recorded);
                }
                now
            }
            None => recorded,
        };
        note(match plan.left_of_cap_microusd {
            Some(left) => format!("{about} · at most {}, what is left of your cap", usd(left)),
            None => format!("{about} · no cap is set, so nothing bounds it"),
        });
    }
    if !plan.needs_yes.is_empty() {
        lines.push(
            Line::dim("  Start with ")
                .with(Tone::Accent, "/again go")
                .with(Tone::Dim, " · Ctrl+C stops the runs"),
        );
    } else if plan.at_once == 1 && plan.runs() > 1 {
        note("one run at a time · Ctrl+C stops the runs".to_string());
    } else {
        note("Ctrl+C stops the runs".to_string());
    }
    lines
}

/// What stands around what a run said in its row.
struct Frame {
    /// The number, and the set when there are two.
    head: String,
    /// What the run took, at the right.
    took: String,
    /// The columns left for what it said.
    room: usize,
}

impl Frame {
    fn of(run: &Run, compared: bool) -> Self {
        let mut took = vec![match run.tool_calls.len() {
            1 => "1 tool call".to_string(),
            calls => format!("{calls} tool calls"),
        }];
        took.push(elapsed(run.took.as_secs()));
        match run.cost_microusd {
            Some(cost) => took.push(usd(cost)),
            // A run that asked no model took no tokens worth a column.
            None if run.usage.is_empty() => {}
            None => took.push(tokens_in_short(
                run.usage.sent_tokens(),
                run.usage.output_tokens,
            )),
        }
        let took = took.join(" · ");
        let head = match run.set {
            RunSet::Now if compared => format!("    {:>2}  set now   ", run.number),
            _ if compared => format!("    {:>2}  recorded  ", run.number),
            _ => format!("    {:>2}  ", run.number),
        };
        // What it took keeps its place at the right; what it said gives way.
        let room = ROW.saturating_sub(width(&head) + 2 + 2 + width(&took));
        Self { head, took, room }
    }
}

/// Whether two answers begin with other lines and look the same in their
/// rows, which are cut before the difference.
fn differ_unseen(runs: &[Run], compared: bool) -> bool {
    let mut seen: Vec<(String, &str)> = Vec::new();
    for run in runs.iter().filter(|run| run.ending == RunEnding::Answered) {
        let Some(line) = run.first_line() else {
            continue;
        };
        let shown = truncate(line, Frame::of(run, compared).room.max(8));
        if seen
            .iter()
            .any(|(row, whole)| *row == shown && *whole != line)
        {
            return true;
        }
        seen.push((shown, line));
    }
    false
}

/// How many answers have the same first line.
fn alike(tally: &Tally) -> String {
    let of = tally.answered;
    match tally.began_alike {
        _ if of == 1 => "1 run answered".to_string(),
        0 | 1 => format!("no two of {of} answers have the same first line"),
        2 if of == 2 => "both answers have the same first line".to_string(),
        same if same == of => format!("all {of} answers have the same first line"),
        same => format!("{same} of {of} answers have the same first line"),
    }
}

/// One run's row: its number, how it ended, and what it took. Why a run
/// failed is never cut short: a reason too long for the row is given whole
/// on the lines under it. `compared` says that there are two sets, so that
/// each row names its own.
pub(crate) fn row(run: &Run, compared: bool) -> Vec<Line> {
    let Frame { head, took, room } = Frame::of(run, compared);

    let (mark, tone, mut said) = match &run.ending {
        RunEnding::Passed => ("✓", Tone::Good, "passed".to_string()),
        RunEnding::Answered => (
            "·",
            Tone::Dim,
            run.first_line().unwrap_or("(no text)").to_string(),
        ),
        RunEnding::Failed(failures) => ("✗", Tone::Bad, what_was_wrong(failures)),
        RunEnding::Broke { why } => ("✗", Tone::Bad, format!("did not finish: {why}")),
        _ => ("·", Tone::Dim, "stopped".to_string()),
    };
    // Where a line under the row begins.
    let margin = width(&head) + 2;
    let mut under = Vec::new();
    match &run.ending {
        // What was missing is the point of a failed row.
        RunEnding::Failed(_) | RunEnding::Broke { .. } if width(&said) > room => {
            let whole = std::mem::replace(
                &mut said,
                if matches!(run.ending, RunEnding::Failed(_)) {
                    "failed".to_string()
                } else {
                    "did not finish".to_string()
                },
            );
            let whole = whole
                .strip_prefix("did not finish: ")
                .unwrap_or(&whole)
                .to_string();
            let indent = " ".repeat(margin);
            under.extend(
                wrapped(&whole, ROW.saturating_sub(width(&indent)))
                    .into_iter()
                    .map(|part| Line::dim(format!("{indent}{part}"))),
            );
        }
        _ => said = truncate(&said, room.max(8)),
    }
    let gap = ROW.saturating_sub(width(&head) + 2 + width(&said) + width(&took));
    let mut lines = vec![Line::dim(head)
        .with(tone, format!("{mark} "))
        .with(Tone::Plain, said)
        .with(Tone::Dim, format!("{}{took}", " ".repeat(gap.max(2))))];
    lines.append(&mut under);
    if run.cut_off {
        let indent = " ".repeat(margin);
        lines.push(Line::of(Tone::Busy, format!("{indent}{CUT_OFF_IN_CHAT}")));
    }
    lines
}

fn what_was_wrong(failures: &[CheckFailure]) -> String {
    let said: Vec<String> = failures.iter().map(ToString::to_string).collect();
    said.join("; ")
}

/// `text` broken at spaces into lines no wider than `room`. A word wider
/// than that has a line to itself.
fn wrapped(text: &str, room: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(line) if width(line) + 1 + width(word) <= room => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_string()),
        }
    }
    lines
}

/// How often the runs of a set passed, and how far to trust that. `None`
/// where `tally` holds no answer. `checked` says that the answers were held
/// to a check.
fn passed(rate: Option<PassRate>, tally: &Tally, checked: bool) -> Option<String> {
    let mut said = match rate.filter(|_| checked) {
        _ if tally.answered == 0 => return None,
        // The rate leaves out what the token limit cut off.
        None if checked => "no answer is complete".to_string(),
        Some(rate) if rate.of > 1 => format!(
            "{} of {} passed, pass rate {:.1}% ({})",
            rate.passed,
            rate.of,
            rate.rate * 100.0,
            doubted(rate.doubt, (rate.of, "run"))
        ),
        Some(rate) => format!("{} of {} passed", rate.passed, rate.of),
        // Without a check, how alike the answers began is what can be said.
        None => alike(tally),
    };
    if tally.broke > 0 {
        said.push_str(&format!(" · {} did not finish", tally.broke));
    }
    if tally.stopped > 0 {
        said.push_str(&format!(" · {} stopped", tally.stopped));
    }
    Some(said)
}

/// From the rate as recorded to the one as set now. A difference that so few
/// runs can show by chance is not called one.
fn change(change: &RateChange) -> Line {
    // A minus of its own for a figure that rounds to nothing says nothing.
    let points = |part: f64| {
        let points = (part * 100.0).round();
        format!("{:+.0}", if points == 0.0 { 0.0 } else { points })
    };
    let (tone, shown) = match change.is_shown() {
        true if change.change > 0.0 => (Tone::Good, "better"),
        true => (Tone::Bad, "worse"),
        false => (Tone::Plain, "no difference is shown"),
    };
    Line::plain(format!(
        "  change {} points (95% interval {} to {}): ",
        points(change.change),
        points(change.low),
        points(change.high)
    ))
    .with(tone, shown)
}

/// That the token limit cut off `count` answers of the runs `set`, in the
/// words `eval` uses. A check that fails on such an answer may have failed
/// for want of room, so the pass rate leaves it out.
fn not_complete(count: usize, set: &str, checked: bool) -> Option<Line> {
    let answers = match count {
        0 => return None,
        1 => format!("1 run's answer{set} is not"),
        count => format!("{count} runs' answers{set} are not"),
    };
    let left_out = match count {
        _ if !checked => "",
        1 => ". The pass rate leaves it out",
        _ => ". The pass rate leaves them out",
    };
    Some(Line::of(
        Tone::Busy,
        format!("  {answers} complete: the token limit (max_tokens) was reached{left_out}"),
    ))
}

/// What two sets of runs add up to, side by side.
fn both(over: &RunsFinished, checked: bool) -> Vec<Line> {
    let mut lines = Vec::new();
    for (set, name, rate) in [
        (RunSet::Recorded, "as recorded", over.rate),
        (RunSet::Now, "as set now ", over.rate_now),
    ] {
        let said = passed(rate, &over.tally_in(set), checked);
        let said = said.unwrap_or_else(|| "no run finished".to_string());
        lines.push(Line::plain(format!("  {name}   {said}")));
    }
    for (set, name) in [
        (RunSet::Recorded, " as recorded"),
        (RunSet::Now, " as set now"),
    ] {
        lines.extend(not_complete(over.tally_in(set).cut_off, name, checked));
    }
    lines.extend(over.change.as_ref().map(change));
    lines
}

/// What every run took together, those that did not finish too. Nothing when
/// none of them asked a model anything.
fn spent(tally: &Tally) -> Vec<Line> {
    let least = if tally.unreported > 0 {
        "at least "
    } else {
        ""
    };
    let mut lines = Vec::new();
    match tally.cost_microusd {
        Some(cost) => lines.push(format!(
            "  {least}{} · counted in what you have spent",
            usd(cost)
        )),
        None if tally.usage.is_empty() => {}
        None => {
            let (sent, received) = (tally.usage.sent_tokens(), tally.usage.output_tokens);
            lines.push(format!("  {least}{}", tokens_in_short(sent, received)));
        }
    }
    if tally.stopped > 0 && tally.unreported > 0 && !lines.is_empty() {
        // A request cut off may have been served, so the books keep the
        // most it could have cost rather than nothing.
        lines.push(
            "  a stopped run's request counts at the most it could have cost, since the \
             provider may bill it"
                .to_string(),
        );
    }
    lines.into_iter().map(Line::dim).collect()
}

/// What the runs add up to. `compared` says that there are two sets.
pub(crate) fn summary(
    over: &RunsFinished,
    checked: bool,
    compared: bool,
    home: Option<&Path>,
) -> Vec<Line> {
    let tally = over.tally();
    let Tally {
        answered,
        broke: errored,
        stopped,
        ..
    } = tally;
    let mut lines = Vec::new();
    if answered == 0 {
        lines.push(Line::dim(match (errored, stopped) {
            (0, _) => "  Stopped before a run finished.".to_string(),
            (errored, 0) => format!("  None of the {errored} runs finished."),
            (errored, stopped) => {
                format!("  No run finished: {errored} failed to and {stopped} stopped.")
            }
        }));
        lines.extend(spent(&tally));
        return lines;
    }
    if compared {
        lines.append(&mut both(over, checked));
    } else {
        let said = passed(over.rate, &tally, checked);
        lines.extend(said.map(|said| Line::plain(format!("  {said}"))));
        lines.extend(not_complete(tally.cut_off, "", checked));
    }
    if differ_unseen(&over.runs, compared) {
        lines.push(Line::dim(
            "  rows that look the same are cut before their answers differ",
        ));
    }

    lines.extend(spent(&tally));
    lines.push(Line::dim(format!(
        "  records in {}",
        super::receipt::from_home(&over.folder, home)
    )));
    if compared && checked {
        lines.push(Line::dim(
            "  one turn is one case: /case keep keeps it, and `acton-ai eval chat --baseline` \
             compares over many",
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use crate::again::TurnAsked;
    use std::path::PathBuf;
    use std::time::Duration;

    use super::*;
    use crate::types::BatchId;

    fn run(number: usize, ending: RunEnding, answer: &str) -> Run {
        let mut run = Run::new(number, ending);
        run.answer = Some(answer.to_string());
        run.tool_calls = vec!["bash".to_string(), "read_file".to_string()];
        run.took = Duration::from_secs(48);
        run.cost_microusd = Some(90_000);
        run.usage.input_tokens = 100;
        run.usage.cache_read_tokens = 900;
        run.usage.output_tokens = 12;
        run
    }

    fn missing_text(missing: &str) -> RunEnding {
        RunEnding::Failed(vec![CheckFailure::Missing(missing.to_string())])
    }

    fn broke(why: &str) -> RunEnding {
        let why = why.to_string();
        RunEnding::Broke { why }
    }

    fn over(runs: &[Run], folder: &Path) -> RunsFinished {
        let passed = runs
            .iter()
            .filter(|run| run.ending == RunEnding::Passed)
            .count();
        let failed = runs
            .iter()
            .filter(|run| matches!(run.ending, RunEnding::Failed(_)))
            .count();
        RunsFinished {
            batch: BatchId::new(),
            runs: runs.to_vec(),
            rate: PassRate::of(passed, passed + failed),
            rate_now: None,
            change: None,
            folder: folder.to_path_buf(),
            removed: 0,
            removed_bytes: 0,
        }
    }

    /// Three runs in place, on a model with no price.
    fn asked(provider: &str, model: &str, location: Option<ProviderLocation>) -> TurnAsked {
        TurnAsked {
            provider: Some(provider.to_string()),
            model: Some(model.to_string()),
            location,
        }
    }

    #[test]
    fn answers_that_differ_past_their_rows_are_not_left_to_look_the_same() {
        let long = "The parser drops the last field when a line ends in a comma, ";
        let ends = |ends: &[&str]| -> Vec<String> {
            let answer = |(at, end): (usize, &&str)| {
                run(at + 1, RunEnding::Answered, &format!("{long}{end}"))
            };
            let runs: Vec<Run> = ends.iter().enumerate().map(answer).collect();
            text(&summary(&over(&runs, Path::new("/x")), false, false, None))
        };
        let note = "  rows that look the same are cut before their answers differ";

        let said = ends(&["always", "always", "at times"]);
        assert_eq!(said[0], "  2 of 3 answers have the same first line");
        assert_eq!(said[1], note);

        let said = ends(&["always", "at times", "never"]);
        assert_eq!(said[0], "  no two of 3 answers have the same first line");

        let said = ends(&["always", "always", "always"]);
        assert_eq!(said[0], "  all 3 answers have the same first line");
        assert!(!said.contains(&note.to_string()), "{said:#?}");

        let said = ends(&["always"]);
        assert_eq!(said[0], "  1 run answered");
    }

    #[test]
    fn another_model_and_another_place_are_said_before_the_runs_start() {
        let same = text(&brief(&plan(), None, None));
        assert!(same[1].ends_with("asks local: qwen3:8b on this machine, as the turn did"));

        let host = "api.example.com".to_string();
        let elsewhere = RunPlan {
            provider: "big".to_string(),
            model: "large".to_string(),
            location: ProviderLocation::Hosted { host },
            needs_yes: vec![
                NeedsYes::GoesElsewhere,
                NeedsYes::AnotherModel,
                NeedsYes::Cost,
            ],
            priced: true,
            turn_cost_microusd: Some(140_000),
            ..plan()
        };
        let shown = text(&brief(&elsewhere, None, None));
        assert_eq!(
            shown[1..5],
            [
                "    asks big: large at api.example.com",
                "    the turn asked local: qwen3:8b, on this machine",
                "    the turn and the conversation before it go to api.example.com, where this turn \
                 was not sent",
                "    so the runs say how this model does, not how steady the turn's was",
            ]
        );
        // What the other model took says nothing of this one.
        assert!(!shown.iter().any(|l| l.contains("$0.14")), "{shown:#?}");
        assert!(shown.last().expect("a line").contains("/again go"));

        let unsaid = RunPlan {
            turn_asked: asked("big", "large", None),
            needs_yes: vec![NeedsYes::GoesElsewhere],
            ..elsewhere
        };
        let shown = text(&brief(&unsaid, None, None));
        assert!(shown[2].ends_with("big: large, its record doesn't say where"));
    }

    fn plan() -> RunPlan {
        RunPlan {
            batch: BatchId::new(),
            turn: "turn_01mar6580se9bbqm1t3c98pbsk"
                .parse()
                .expect("a turn's ID"),
            times: 3,
            at_once: 1,
            workspace: PathBuf::from("/work/shop"),
            copies: false,
            no_copy: Some(WhyNoCopy::NotInGit),
            tools: ToolsRun::NoSandbox,
            needs_yes: Vec::new(),
            expect: None,
            provider: "local".to_string(),
            model: "qwen3:8b".to_string(),
            location: ProviderLocation::ThisMachine,
            turn_asked: asked("local", "qwen3:8b", Some(ProviderLocation::ThisMachine)),
            live_tools: Vec::new(),
            left_out: Vec::new(),
            skills: Vec::new(),
            images: 0,
            not_on_record: Vec::new(),
            credential_replaced: false,
            priced: false,
            turn_cost_microusd: None,
            left_of_cap_microusd: None,
            folder: PathBuf::from("/data/again"),
            compared: None,
        }
    }

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn a_hosted_model_is_asked_about_first_with_what_it_can_cost() {
        let plan = RunPlan {
            times: 5,
            at_once: 3,
            copies: true,
            no_copy: None,
            tools: ToolsRun::Unasked,
            needs_yes: vec![NeedsYes::Cost, NeedsYes::UnaskedCommands],
            turn_cost_microusd: Some(140_000),
            left_of_cap_microusd: Some(4_500_000),
            priced: true,
            left_out: vec!["github_search".to_string()],
            live_tools: vec!["web_search".to_string()],
            images: 1,
            ..plan()
        };
        let shown = text(&brief(&plan, Some(r#"{"contains":"16"}"#), None));

        assert!(shown
            .iter()
            .any(|l| l.contains("sent 1 image(s), which the runs are not")));
        assert!(shown[0].contains("Turn …98pbsk runs 5 more times, each run on its own copy"));
        assert!(shown.iter().any(|l| l.contains(".env) are not in a copy")));
        assert!(shown
            .iter()
            .any(|l| l.contains("the sandbox refused a test write to your own files")));
        assert!(shown
            .iter()
            .any(|l| l.contains("can still reach the network · web_fetch needs [tool_policy]")));
        assert!(shown
            .iter()
            .any(|l| l.contains("called github_search, which the runs do not")));
        assert!(shown
            .iter()
            .any(|l| l.contains("the turn called web_search, and the runs do not have it")));
        assert!(shown
            .iter()
            .any(|l| l.contains(r#"check: {"contains":"16"}"#)));
        assert!(
            shown.iter().any(
                |l| l.contains("the turn cost $0.14, so 5 like it is about $0.70")
                    && l.contains("at most $4.50, what is left of your cap")
            ),
            "{shown:#?}"
        );
        assert!(shown
            .last()
            .expect("a line")
            .contains("Start with /again go"));
        assert!(shown.iter().all(|l| width(l) <= 100), "{shown:#?}");
    }

    #[test]
    fn what_the_turns_record_lacks_is_said_before_the_runs_start() {
        assert!(text(&brief(&plan(), None, None))
            .iter()
            .any(|l| l.contains("sent as the turn was: its system prompt")));

        let lacking = RunPlan {
            not_on_record: vec![
                NotOnRecord::SystemPrompt,
                NotOnRecord::ModelSettings,
                NotOnRecord::ToolRounds,
            ],
            credential_replaced: true,
            ..plan()
        };
        let shown = text(&brief(&lacking, None, None));
        assert!(!shown.iter().any(|l| l.contains("sent as the turn was")));
        assert!(
            shown.iter().any(|l| l.contains(
                "your config's is used: system prompt, model settings, limit on tool rounds"
            )),
            "{shown:#?}"
        );
        assert!(shown.iter().any(|l| l.contains("sent [redacted]")));
        assert!(shown.iter().all(|l| width(l) <= 100), "{shown:#?}");
    }

    #[test]
    fn a_model_on_this_machine_starts_at_once_and_a_plain_folder_is_left_alone() {
        let shown = text(&brief(&plan(), None, None));

        assert!(shown[0].ends_with("in place"), "{shown:#?}");
        assert!(shown
            .iter()
            .any(|l| l.contains("/work/shop is not in a git repository")));
        let left_out = RunPlan {
            no_copy: Some(WhyNoCopy::LeftOutByGit),
            ..plan()
        };
        let left_out = text(&brief(&left_out, None, None));
        assert!(left_out
            .iter()
            .any(|l| l.contains("git ignores /work/shop or has no file in it")));
        assert!(shown
            .iter()
            .any(|l| l.contains("could change something is refused")));
        assert!(shown.iter().any(|l| l.contains("no check")));
        assert!(shown.iter().any(|l| l.contains("one run at a time")));
        assert!(!shown.iter().any(|l| l.contains("/again go")));
    }

    #[test]
    fn a_row_keeps_what_the_run_took_at_the_right() {
        let passed = row(&run(1, RunEnding::Passed, "It has 16 lines."), false)[0].text();
        assert!(passed.contains("✓ passed"), "{passed}");
        assert!(passed.ends_with("2 tool calls · 48s · $0.09"), "{passed}");

        // A reason that fits stays in the row.
        let short = row(&run(3, missing_text("16"), "x"), false);
        assert_eq!(short.len(), 1);
        assert!(short[0]
            .text()
            .contains("3  ✗ the answer does not contain \"16\""));

        // One that does not is given whole under it, never cut.
        let long_text = "the config file has sixteen lines in all";
        let long = format!("the answer does not contain \"{long_text}\"");
        let failed = text(&row(&run(12, missing_text(long_text), "x"), false));
        assert!(failed[0].contains("12  ✗ failed"), "{failed:#?}");
        assert!(failed[0].ends_with("$0.09"), "{failed:#?}");
        assert!(failed.iter().all(|line| width(line) <= ROW), "{failed:#?}");
        let under: Vec<&str> = failed[1..].iter().map(|line| line.trim()).collect();
        assert_eq!(under.join(" "), long);

        // Without a check the answer's first line stands where the verdict would.
        let shown = row(&run(2, RunEnding::Answered, "It has 16 lines."), false)[0].text();
        assert!(shown.contains("· It has 16 lines."), "{shown}");
    }

    #[test]
    fn the_sum_holds_what_runs_that_did_not_finish_used() {
        let used = |number, ending| {
            let mut run = run(number, ending, "");
            run.cost_microusd = None;
            run
        };
        let broke = || RunEnding::Broke { why: "x".into() };
        let some = [used(1, RunEnding::Passed), used(2, broke())];
        let said = text(&summary(&over(&some, Path::new("/x")), true, false, None));
        assert!(said[0].ends_with("1 did not finish"), "{said:#?}");
        assert_eq!(said[1].trim(), tokens_in_short(2_000, 24), "{said:#?}");

        // Also when that is all of them.
        let none = [used(1, broke())];
        let said = text(&summary(&over(&none, Path::new("/x")), true, false, None));
        assert_eq!(said[1].trim(), tokens_in_short(1_000, 12), "{said:#?}");
    }

    #[test]
    fn the_summary_is_a_pass_rate_with_a_check_and_a_likeness_without() {
        let runs = vec![
            run(1, RunEnding::Passed, "16"),
            run(2, missing_text("no"), "15"),
            run(3, RunEnding::Passed, "16"),
            // Its one request was cut off, and nobody knows what it used.
            Run {
                unreported: true,
                ..Run::new(4, RunEnding::Stopped)
            },
        ];
        let home = Some(Path::new("/data"));
        // Joined, so the folder is written the way this system writes one.
        let records = Path::new("/data").join("again").join("t");
        let checked = text(&summary(&over(&runs, &records), true, false, home));
        assert!(
            checked[0].contains("2 of 3 passed, pass rate 66.7% (standard error 27.2 points)"),
            "{checked:#?}"
        );
        assert!(checked[0].ends_with("1 stopped"));
        assert!(checked[1].contains("at least $0.27 · counted in what you have spent"));
        assert!(
            checked[2].contains("a stopped run's request counts at the most it could have cost"),
            "{checked:#?}"
        );
        let from_home = Path::new("~").join("again").join("t");
        assert!(
            checked[3].contains(&format!("records in {}", from_home.display())),
            "{checked:#?}"
        );

        // Five of five is not certainty.
        let all: Vec<Run> = (1..=5).map(|n| run(n, RunEnding::Passed, "16")).collect();
        let said = text(&summary(&over(&all, Path::new("/x")), true, false, None));
        assert!(
            said[0].contains(
                "5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as low as 57%)"
            ),
            "{said:#?}"
        );

        let unchecked = text(&summary(
            &over(&runs, Path::new("/data/again/t")),
            false,
            false,
            None,
        ));
        assert!(unchecked[0].contains("2 of 3 answers have the same first line"));

        let none = text(&summary(
            &over(&runs[3..], Path::new("/x")),
            true,
            false,
            None,
        ));
        assert_eq!(none, vec!["  Stopped before a run finished.".to_string()]);

        let broken = vec![
            run(1, broke("no answer"), ""),
            run(2, RunEnding::Passed, "16"),
        ];
        let said = text(&summary(&over(&broken, Path::new("/x")), true, false, None));
        assert!(
            said[0].contains("1 of 1 passed · 1 did not finish"),
            "{said:#?}"
        );
        let said = text(&summary(
            &over(&broken[..1], Path::new("/x")),
            true,
            false,
            None,
        ));
        assert_eq!(
            said,
            [
                "  None of the 1 runs finished.",
                "  $0.09 · counted in what you have spent"
            ]
        );
    }

    /// The runs of a turn that a small model here answered, and as many with
    /// a hosted one, a changed prompt and a changed setting.
    #[test]
    fn a_comparison_is_described_by_what_differs_and_where_it_goes() {
        let host = "api.example.com".to_string();
        let mut compared = plan();
        compared.needs_yes = vec![NeedsYes::GoesElsewhere, NeedsYes::Cost];
        compared.skills = vec!["notes".to_string()];
        let prompt = |part, from: &str, to: &str| {
            Difference::Prompt(PromptChange {
                part,
                from: from.to_string(),
                to: to.to_string(),
            })
        };
        let late = " Your training data ends before.";
        compared.compared = Some(Compared {
            differs: vec![
                Difference::Agent {
                    from: None,
                    to: Some("pirate".to_string()),
                },
                Difference::Provider {
                    from: "local".to_string(),
                    to: "big".to_string(),
                },
                Difference::Model {
                    from: "qwen3:8b".to_string(),
                    to: "large".to_string(),
                },
                prompt(PromptFrom::Instructions, "a\nb\nc", "a\nd\ne\nc"),
                prompt(PromptFrom::Memory, "", "- a fact"),
                prompt(
                    PromptFrom::Date,
                    &format!("Today's date is Saturday, 2026-12-26.{late}"),
                    &format!("Today's date is Sunday, 2026-12-27.{late}"),
                ),
                Difference::Setting {
                    name: "reasoning_effort".to_string(),
                    from: None,
                    to: Some("high".to_string()),
                },
            ],
            provider: "big".to_string(),
            model: "large".to_string(),
            location: ProviderLocation::Hosted { host },
            priced: true,
            cost_microusd: Some(50_000),
        });
        let shown = text(&brief(&compared, Some("{}"), None));
        assert!(
            shown[0].ends_with("runs 6 more times: 3 as recorded, 3 as this chat is set now"),
            "{shown:#?}"
        );
        assert_eq!(
            shown[1..10],
            [
                "    model        qwen3:8b on this machine → large at api.example.com",
                "    agent        none → pirate",
                "    effort       not set → high",
                "    AGENTS.md    changed: +2 −1 lines",
                "    saved facts  added, 1 line",
                "    date         Saturday, 2026-12-26 → Sunday, 2026-12-27",
                "    the turn and the conversation before it go to api.example.com, where this turn \
                 was not sent",
                "    more effort can take each run much longer",
                "    in place",
            ]
        );
        let all = shown.join("\n");
        for said in [
            "the turn read the skill notes, which no run can",
            "a run as recorded that opens AGENTS.md finds it as it is now",
            "a turn like it costs about $0.05 with large, so 3 are about $0.15 · no cap is set",
            "Start with /again go",
        ] {
            assert!(all.contains(said), "{said}: {all}");
        }
        assert!(!all.contains("cases.jsonl"), "{all}");
        // The file with the cases is named where there is one, and a check.
        let with_cases = |check| {
            let lines = text(&brief(&compared, check, Some("cases.jsonl")));
            lines.join("\n").contains("a run can open cases.jsonl")
        };
        assert!(with_cases(Some("{}")) && !with_cases(None));
        // The recorded runs cost nothing here, so nothing is said of them.
        assert!(!all.contains("what the turn cost"), "{all}");

        // Nobody knows where either provider is, so the other one may be
        // elsewhere, and the yes for it has its line.
        compared.location = ProviderLocation::Unknown;
        compared.turn_asked.location = Some(ProviderLocation::Unknown);
        let now = compared.compared.as_mut().expect("it compares");
        now.location = ProviderLocation::Unknown;
        let shown = text(&brief(&compared, None, None));
        let goes = |shown: &[String]| shown.iter().filter(|l| l.contains("was not sent")).count();
        assert_eq!(goes(&shown), 1, "{shown:#?}");
        let now = compared.compared.as_mut().expect("it compares");
        now.provider = compared.provider.clone();
        assert_eq!(goes(&text(&brief(&compared, None, None))), 0);
    }

    #[test]
    fn two_sets_are_told_apart_and_a_change_that_chance_can_make_is_not_called_one() {
        let set_of = |set, passed: usize, of: usize| {
            (1..=of).map(move |number| {
                let ending = if number <= passed {
                    RunEnding::Passed
                } else {
                    missing_text("16")
                };
                let mut run = run(number, ending, "16 lines");
                run.set = set;
                run
            })
        };
        let compared = |was: usize, is: usize| {
            let rate = |passed| PassRate::of(passed, 5);
            let runs = set_of(RunSet::Recorded, was, 5).chain(set_of(RunSet::Now, is, 5));
            let mut over = over(&runs.collect::<Vec<_>>(), Path::new("/x"));
            (over.rate, over.rate_now) = (rate(was), rate(is));
            over.change = rate(was)
                .zip(rate(is))
                .map(|(was, is)| RateChange::between(was, is));
            over
        };
        let said = text(&summary(&compared(3, 5), true, true, None));
        assert_eq!(
            said[..3],
            [
                "  as recorded   3 of 5 passed, pass rate 60.0% (standard error 21.9 points)",
                "  as set now    5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as \
                 low as 57%)",
                "  change +40 points (95% interval -12 to +77): no difference is shown",
            ]
        );
        assert!(said.last().expect("a line").contains("--baseline"));
        let better = text(&summary(&compared(1, 5), true, true, None));
        assert!(better[2].ends_with(": better"), "{better:#?}");
        let worse = text(&summary(&compared(5, 1), true, true, None));
        assert!(worse[2].ends_with(": worse"), "{worse:#?}");
        let same = text(&summary(&compared(5, 5), true, true, None));
        assert!(same[2].starts_with("  change +0 points"), "{same:#?}");

        // An answer without its end is told apart from a wrong one.
        let mut short = compared(3, 5);
        short.runs[4].cut_off = true;
        let said = text(&summary(&short, true, true, None));
        assert_eq!(
            said[2],
            "  1 run's answer as recorded is not complete: the token limit (max_tokens) was \
             reached. The pass rate leaves it out"
        );
        let marked = text(&row(&short.runs[4], true));
        assert!(marked
            .last()
            .is_some_and(|line| line.trim() == CUT_OFF_IN_CHAT));
        short.runs.iter_mut().for_each(|run| run.cut_off = true);
        (short.rate, short.rate_now, short.change) = (None, None, None);
        let said = text(&summary(&short, true, true, None));
        assert_eq!(said[0], "  as recorded   no answer is complete");

        // A row says which set it is of, and is as wide as any other.
        let mut now = run(2, RunEnding::Passed, "16 lines");
        now.set = RunSet::Now;
        let shown = row(&now, true)[0].text();
        assert!(shown.starts_with("     2  set now   ✓ passed"), "{shown}");
        assert_eq!(width(&shown), ROW);
    }
}
