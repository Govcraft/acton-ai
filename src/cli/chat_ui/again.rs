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
    NeedsYes, NotOnRecord, Run, RunEnding, RunFinished, RunPlan, RunsFinished, Tally, ToolsRun,
};
use crate::case::CheckFailure;
use crate::cli::commands::eval::doubted;
use crate::cli::settings::tilde;
use crate::facade::ActonAI;
use crate::providers::ProviderLocation;

use super::receipt::{tokens_in_short, usd};
use super::text::{elapsed, truncate, width, Line, Tone};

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

/// Whom the runs ask, and whom the turn asked when that is not the same.
/// Where the conversation goes to a service that it did not go to, that
/// stands out.
fn asks(plan: &RunPlan) -> Vec<Line> {
    let place = |location: &ProviderLocation| match location {
        ProviderLocation::ThisMachine => "on this machine".to_string(),
        other => match other.host() {
            Some(host) => format!("at {host}"),
            None => "at an address its client doesn't tell".to_string(),
        },
    };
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
    if plan.needs_yes.contains(&NeedsYes::GoesElsewhere) {
        lines.push(Line::plain(format!(
            "    the turn and the conversation before it go {}, where this turn was not sent",
            match plan.location.host() {
                Some(host) => format!("to {host}"),
                None => "to that address".to_string(),
            }
        )));
    }
    if plan.needs_yes.contains(&NeedsYes::AnotherModel) {
        lines.push(dim(
            "so the runs say how this model does, not how steady the turn's was".to_string(),
        ));
    }
    lines
}

/// What `/again` is about to do, said before it starts. `check` is the
/// check as the person or the model wrote it.
pub(crate) fn brief(plan: &RunPlan, check: Option<&str>) -> Vec<Line> {
    let turn = plan.turn.to_string();
    let turn = &turn[turn.len().saturating_sub(6)..];
    let times = if plan.times == 1 {
        "once more".to_string()
    } else {
        format!("{} more times", plan.times)
    };
    let folder = tilde(&plan.workspace);
    let mut lines = vec![Line::plain(format!(
        "  Turn …{} runs {times}, {}",
        turn,
        if plan.copies {
            "each run on its own copy of the files"
        } else {
            "in place"
        }
    ))];
    lines.extend(asks(plan));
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
        note(format!(
            "{folder} is not in a git repository, so there is no copy to make"
        ));
        note("a tool call that could change something is refused".to_string());
    }
    if plan.not_on_record.is_empty() {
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
    if plan.priced {
        let same_model = plan.turn_asked.model.as_ref() == Some(&plan.model);
        let about = match plan.turn_cost_microusd.filter(|_| same_model) {
            Some(cost) => format!(
                "the turn cost {}, so {} like it is about {}",
                usd(cost),
                plan.times,
                usd(cost.saturating_mul(plan.times as u64))
            ),
            None if same_model => "what the turn cost is not known".to_string(),
            None => "what the turn costs with this model is not known".to_string(),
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
    } else if plan.at_once == 1 && plan.times > 1 {
        note("one run at a time · Ctrl+C stops the runs".to_string());
    } else {
        note("Ctrl+C stops the runs".to_string());
    }
    lines
}

/// One run's row: its number, how it ended, and what it took. Why a run
/// failed is never cut short: a reason too long for the row is given whole
/// on the lines under it.
pub(crate) fn row(run: &Run) -> Vec<Line> {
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
    let head = format!("    {:>2}  ", run.number);
    // What it took keeps its place at the right; what it said gives way.
    let room = ROW.saturating_sub(width(&head) + 2 + 2 + width(&took));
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
            let indent = " ".repeat(width(&head) + 2);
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

/// What the runs add up to.
pub(crate) fn summary(over: &RunsFinished, checked: bool, home: Option<&Path>) -> Vec<Line> {
    let Tally {
        answered,
        broke: errored,
        stopped,
        began_alike,
        usage,
        cost_microusd,
        ..
    } = over.tally();
    let mut lines = Vec::new();
    if answered == 0 {
        lines.push(Line::dim(match (errored, stopped) {
            (0, _) => "  Stopped before a run finished.".to_string(),
            (errored, 0) => format!("  None of the {errored} runs finished."),
            (errored, stopped) => {
                format!("  No run finished: {errored} failed to and {stopped} stopped.")
            }
        }));
        return lines;
    }
    let mut said = match &over.rate {
        Some(rate) if checked && rate.of > 1 => format!(
            "  {} of {} passed, pass rate {:.1}% ({})",
            rate.passed,
            rate.of,
            rate.rate * 100.0,
            doubted(rate.doubt, (rate.of, "runs"))
        ),
        Some(rate) if checked => format!("  {} of {} passed", rate.passed, rate.of),
        // Without a check, how alike the answers began is what can be said.
        _ => format!("  {began_alike} of {answered} answers began the same way"),
    };
    if errored > 0 {
        said.push_str(&format!(" · {errored} did not finish"));
    }
    if stopped > 0 {
        said.push_str(&format!(" · {stopped} stopped"));
    }
    lines.push(Line::plain(said));

    let spent = match cost_microusd {
        Some(cost) => format!("{} · counted in what you have spent", usd(cost)),
        None => tokens_in_short(usage.sent_tokens(), usage.output_tokens),
    };
    lines.push(Line::dim(format!("  {spent}")));
    if stopped > 0 {
        // A request cut off may have been served, so the books keep the
        // most it could have cost rather than nothing.
        lines.push(Line::dim(
            "  a stopped run's request counts at the most it could have cost, since the \
             provider may bill it",
        ));
    }
    lines.push(Line::dim(format!(
        "  records in {}",
        super::receipt::from_home(&over.folder, home)
    )));
    lines
}

#[cfg(test)]
mod tests {
    use crate::again::{PassRate, TurnAsked};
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
    fn another_model_and_another_place_are_said_before_the_runs_start() {
        let same = text(&brief(&plan(), None));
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
        let shown = text(&brief(&elsewhere, None));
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
        let shown = text(&brief(&unsaid, None));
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
        let shown = text(&brief(&plan, Some(r#"{"contains":"16"}"#)));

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
        assert!(text(&brief(&plan(), None))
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
        let shown = text(&brief(&lacking, None));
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
        let shown = text(&brief(&plan(), None));

        assert!(shown[0].ends_with("in place"), "{shown:#?}");
        assert!(shown
            .iter()
            .any(|l| l.contains("/work/shop is not in a git repository")));
        assert!(shown
            .iter()
            .any(|l| l.contains("could change something is refused")));
        assert!(shown.iter().any(|l| l.contains("no check")));
        assert!(shown.iter().any(|l| l.contains("one run at a time")));
        assert!(!shown.iter().any(|l| l.contains("/again go")));
    }

    #[test]
    fn a_row_keeps_what_the_run_took_at_the_right() {
        let passed = row(&run(1, RunEnding::Passed, "It has 16 lines."))[0].text();
        assert!(passed.contains("✓ passed"), "{passed}");
        assert!(passed.ends_with("2 tool calls · 48s · $0.09"), "{passed}");

        // A reason that fits stays in the row.
        let short = row(&run(3, missing_text("16"), "x"));
        assert_eq!(short.len(), 1);
        assert!(short[0]
            .text()
            .contains("3  ✗ the answer does not contain \"16\""));

        // One that does not is given whole under it, never cut.
        let long_text = "the config file has sixteen lines in all";
        let long = format!("the answer does not contain \"{long_text}\"");
        let failed = text(&row(&run(12, missing_text(long_text), "x")));
        assert!(failed[0].contains("12  ✗ failed"), "{failed:#?}");
        assert!(failed[0].ends_with("$0.09"), "{failed:#?}");
        assert!(failed.iter().all(|line| width(line) <= ROW), "{failed:#?}");
        let under: Vec<&str> = failed[1..].iter().map(|line| line.trim()).collect();
        assert_eq!(under.join(" "), long);

        // Without a check the answer's first line stands where the verdict would.
        let shown = row(&run(2, RunEnding::Answered, "It has 16 lines."))[0].text();
        assert!(shown.contains("· It has 16 lines."), "{shown}");
    }

    #[test]
    fn the_summary_is_a_pass_rate_with_a_check_and_a_likeness_without() {
        let runs = vec![
            run(1, RunEnding::Passed, "16"),
            run(2, missing_text("no"), "15"),
            run(3, RunEnding::Passed, "16"),
            run(4, RunEnding::Stopped, ""),
        ];
        let home = Some(Path::new("/data"));
        // Joined, so the folder is written the way this system writes one.
        let records = Path::new("/data").join("again").join("t");
        let checked = text(&summary(&over(&runs, &records), true, home));
        assert!(
            checked[0].contains("2 of 3 passed, pass rate 66.7% (standard error 27.2 points)"),
            "{checked:#?}"
        );
        assert!(checked[0].ends_with("1 stopped"));
        assert!(checked[1].contains("$0.27 · counted in what you have spent"));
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
        let said = text(&summary(&over(&all, Path::new("/x")), true, None));
        assert!(
            said[0].contains(
                "5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as low as 57%)"
            ),
            "{said:#?}"
        );

        let unchecked = text(&summary(
            &over(&runs, Path::new("/data/again/t")),
            false,
            None,
        ));
        assert!(unchecked[0].contains("2 of 3 answers began the same way"));

        let none = text(&summary(&over(&runs[3..], Path::new("/x")), true, None));
        assert_eq!(none, vec!["  Stopped before a run finished.".to_string()]);

        let broken = vec![
            run(1, broke("no answer"), ""),
            run(2, RunEnding::Passed, "16"),
        ];
        let said = text(&summary(&over(&broken, Path::new("/x")), true, None));
        assert!(
            said[0].contains("1 of 1 passed · 1 did not finish"),
            "{said:#?}"
        );
        let said = text(&summary(&over(&broken[..1], Path::new("/x")), true, None));
        assert_eq!(said, vec!["  None of the 1 runs finished.".to_string()]);
    }
}
