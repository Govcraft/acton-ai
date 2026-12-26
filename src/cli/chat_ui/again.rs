//! What `/again` says: what it is about to do, each run as it comes in,
//! and what the runs add up to.
//!
//! Everything here is plain data in and lines out. The runs themselves are
//! made in [`crate::cli::commands::eval::again`].

use std::path::Path;

use crate::cli::commands::eval::again::{pass_rate, Ending, Run, ToolsRun};
use crate::cli::commands::run_job::AsRecorded;

use super::receipt::{tokens_in_short, usd};
use super::text::{elapsed, truncate, width, Line, Tone};

/// How wide a run's row is, so that its figures end in one column.
const ROW: usize = 78;

/// What `/again` is about to do, said before it starts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Brief {
    /// The end of the turn's id.
    pub(crate) turn: String,
    pub(crate) times: usize,
    /// How many runs are out at once.
    pub(crate) at_once: usize,
    /// Whether each run has its own copy of the files.
    pub(crate) copies: bool,
    /// How the runs' tools are ruled on.
    pub(crate) tools: ToolsRun,
    /// Whether the runs wait for `/again go`: they cost money, or their
    /// commands run with nobody asked.
    pub(crate) asks_first: bool,
    /// The check each answer is held to, as written.
    pub(crate) check: Option<String>,
    /// The tools the turn called whose answers change from day to day,
    /// which the runs do not have.
    pub(crate) live: Vec<String>,
    /// Tools the turn called that the runs are not given.
    pub(crate) left_out: Vec<String>,
    /// What the turn was sent with that its record does not hold, so that
    /// the runs may differ from it.
    pub(crate) not_on_record: Vec<&'static str>,
    /// Whether a credential in the turn's system prompt was replaced in
    /// its record, so that the runs are sent the replacement.
    pub(crate) credential_replaced: bool,
    /// What the turn cost, when it could be priced.
    pub(crate) turn_cost: Option<u64>,
    /// What is left of the cap on spending, when there is one.
    pub(crate) left_of_cap: Option<u64>,
    /// Whether the model is paid for by the request, so that the person
    /// is asked before the runs start.
    pub(crate) priced: bool,
}

/// The parts of a turn's request that its record does not hold, by the
/// names the person is told.
pub(crate) fn not_on_record(sent: &AsRecorded) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if sent.system.is_none() {
        missing.push("system prompt");
    }
    if sent.sampling.is_none() {
        missing.push("model settings");
    }
    if sent.max_rounds.is_none() {
        missing.push("limit on tool rounds");
    }
    missing
}

impl Brief {
    pub(crate) fn lines(&self) -> Vec<Line> {
        let times = if self.times == 1 {
            "once more".to_string()
        } else {
            format!("{} more times", self.times)
        };
        let mut lines = vec![Line::plain(format!(
            "  Turn …{} runs {times}, {}",
            self.turn,
            if self.copies {
                "each run on its own copy of the files"
            } else {
                "in place"
            }
        ))];
        let mut note = |text: String| lines.push(Line::dim(format!("    {text}")));
        if self.copies {
            note("files as they are now · a copy is removed when its run ends".to_string());
            note(
                "files git ignores (dependencies, build output, .env) are not in a copy"
                    .to_string(),
            );
            match self.tools {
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
                    "a tool call that could change something is refused, as in this chat"
                        .to_string(),
                ),
                ToolsRun::Unproven => note(
                    "no proof the sandbox protects your files here, so changes need [tool_policy]"
                        .to_string(),
                ),
                ToolsRun::NoSandbox => note(
                    "the sandbox is off, so a tool that can change something needs [tool_policy]"
                        .to_string(),
                ),
            }
        } else {
            note("this folder is not in a git repository, so there is no copy to make".to_string());
            note("a tool call that could change something is refused".to_string());
        }
        if self.not_on_record.is_empty() {
            note("sent as the turn was: its system prompt and its model settings".to_string());
        } else {
            note(format!(
                "not on record, so your config's is used: {}",
                self.not_on_record.join(", ")
            ));
        }
        if self.credential_replaced {
            note(
                "a credential in the system prompt is not on record: the runs are sent [redacted]"
                    .to_string(),
            );
        }
        note("no MCP server, skill, session or memory tool".to_string());
        if !self.left_out.is_empty() {
            note(format!(
                "the turn called {}, which the runs do not have",
                self.left_out.join(", ")
            ));
        }
        if !self.live.is_empty() {
            note(format!(
                "the turn called {}, and the runs do not have {}",
                self.live.join(" and "),
                if self.live.len() == 1 { "it" } else { "them" }
            ));
        }
        note(match &self.check {
            Some(check) => format!("check: {check}"),
            None => "no check: each answer's first line is shown to compare. /case proposes one"
                .to_string(),
        });
        if self.priced {
            let about = match self.turn_cost {
                Some(cost) => format!(
                    "the turn cost {}, so {} like it is about {}",
                    usd(cost),
                    self.times,
                    usd(cost.saturating_mul(self.times as u64))
                ),
                None => "what the turn cost is not known".to_string(),
            };
            note(match self.left_of_cap {
                Some(left) => format!("{about} · at most {}, what is left of your cap", usd(left)),
                None => format!("{about} · no cap is set, so nothing bounds it"),
            });
        }
        if self.asks_first {
            lines.push(
                Line::dim("  Start with ")
                    .with(Tone::Accent, "/again go")
                    .with(Tone::Dim, " · Ctrl+C stops the runs"),
            );
        } else if self.at_once == 1 && self.times > 1 {
            note("one run at a time · Ctrl+C stops the runs".to_string());
        } else {
            note("Ctrl+C stops the runs".to_string());
        }
        lines
    }
}

/// One run's row: its number, how it ended, and what it took. Why a run
/// failed is never cut short: a reason too long for the row is given whole
/// on the lines under it.
pub(crate) fn row(run: &Run, checked: bool) -> Vec<Line> {
    let mut took = vec![match run.tool_calls {
        1 => "1 tool call".to_string(),
        calls => format!("{calls} tool calls"),
    }];
    took.push(elapsed(run.duration_ms / 1000));
    match run.cost_microusd {
        Some(cost) => took.push(usd(cost)),
        // A run that asked no model took no tokens worth a column.
        None if run.tokens == (0, 0) => {}
        None => took.push(tokens_in_short(run.tokens.0, run.tokens.1)),
    }
    let took = took.join(" · ");

    let (mark, tone, mut said) = match &run.ending {
        Ending::Passed if checked => ("✓", Tone::Good, "passed".to_string()),
        Ending::Passed => (
            "·",
            Tone::Dim,
            run.answer
                .clone()
                .unwrap_or_else(|| "(no text)".to_string()),
        ),
        Ending::Failed(why) => ("✗", Tone::Bad, why.clone()),
        Ending::Errored(why) => ("✗", Tone::Bad, format!("did not finish: {why}")),
        Ending::Stopped => ("·", Tone::Dim, "stopped".to_string()),
    };
    let head = format!("    {:>2}  ", run.number);
    // What it took keeps its place at the right; what it said gives way.
    let room = ROW.saturating_sub(width(&head) + 2 + 2 + width(&took));
    let mut under = Vec::new();
    match &run.ending {
        // What was missing is the point of a failed row.
        Ending::Failed(_) | Ending::Errored(_) if width(&said) > room => {
            let whole = std::mem::replace(
                &mut said,
                if matches!(run.ending, Ending::Failed(_)) {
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
pub(crate) fn summary(
    runs: &[Run],
    checked: bool,
    records: &Path,
    home: Option<&Path>,
) -> Vec<Line> {
    // A run that did not finish says nothing about the answer. It is
    // counted apart, as a stopped one is.
    let finished: Vec<&Run> = runs
        .iter()
        .filter(|run| matches!(run.ending, Ending::Passed | Ending::Failed(_)))
        .collect();
    let stopped = runs
        .iter()
        .filter(|run| run.ending == Ending::Stopped)
        .count();
    let errored = runs.len() - finished.len() - stopped;
    let mut lines = Vec::new();
    if finished.is_empty() {
        lines.push(Line::dim(match (errored, stopped) {
            (0, _) => "  Stopped before a run finished.".to_string(),
            (errored, 0) => format!("  None of the {errored} runs finished."),
            (errored, stopped) => {
                format!("  No run finished: {errored} failed to and {stopped} stopped.")
            }
        }));
        return lines;
    }
    let mut said = if checked {
        let passed = finished
            .iter()
            .filter(|run| run.ending == Ending::Passed)
            .count();
        match pass_rate(passed, finished.len()) {
            Some((rate, Some(trust))) if finished.len() > 1 => format!(
                "  {passed} of {} passed, pass rate {rate:.1}% ({trust})",
                finished.len()
            ),
            _ => format!("  {passed} of {} passed", finished.len()),
        }
    } else {
        // Without a check, how alike the answers began is what can be said.
        let mut firsts: Vec<&str> = finished
            .iter()
            .filter_map(|run| run.answer.as_deref())
            .collect();
        firsts.sort_unstable();
        let most = firsts
            .chunk_by(|a, b| a == b)
            .map(<[&str]>::len)
            .max()
            .unwrap_or(0);
        format!("  {most} of {} answers began the same way", finished.len())
    };
    if errored > 0 {
        said.push_str(&format!(" · {errored} did not finish"));
    }
    if stopped > 0 {
        said.push_str(&format!(" · {stopped} stopped"));
    }
    lines.push(Line::plain(said));

    let cost: Option<u64> = finished
        .iter()
        .map(|run| run.cost_microusd)
        .try_fold(0_u64, |sum, cost| cost.map(|cost| sum.saturating_add(cost)));
    let spent = match cost {
        Some(cost) => format!("{} · counted in what you have spent", usd(cost)),
        None => {
            let (tokens_in, tokens_out) = finished.iter().fold((0_u64, 0_u64), |sum, run| {
                (sum.0 + run.tokens.0, sum.1 + run.tokens.1)
            });
            tokens_in_short(tokens_in, tokens_out)
        }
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
        super::receipt::from_home(records, home)
    )));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(number: usize, ending: Ending, answer: &str) -> Run {
        Run {
            number,
            ending,
            answer: Some(answer.to_string()),
            tool_calls: 2,
            duration_ms: 48_000,
            cost_microusd: Some(90_000),
            tokens: (1_000, 12),
            record: None,
        }
    }

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn a_hosted_model_is_asked_about_first_with_what_it_can_cost() {
        let brief = Brief {
            turn: "98pbsk".to_string(),
            times: 5,
            at_once: 3,
            copies: true,
            tools: ToolsRun::Unasked,
            asks_first: true,
            check: Some(r#"{"contains":"16"}"#.to_string()),
            turn_cost: Some(140_000),
            left_of_cap: Some(4_500_000),
            priced: true,
            left_out: vec!["github_search".to_string()],
            live: vec!["web_search".to_string()],
            not_on_record: Vec::new(),
            credential_replaced: false,
        };
        let shown = text(&brief.lines());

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
        let whole = Brief::default();
        assert!(text(&whole.lines())
            .iter()
            .any(|l| l.contains("sent as the turn was: its system prompt")));

        let lacking = Brief {
            not_on_record: not_on_record(&AsRecorded::default()),
            credential_replaced: true,
            ..Brief::default()
        };
        let shown = text(&lacking.lines());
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
        let brief = Brief {
            turn: "98pbsk".to_string(),
            times: 3,
            at_once: 1,
            ..Brief::default()
        };
        let shown = text(&brief.lines());

        assert!(shown[0].ends_with("in place"), "{shown:#?}");
        assert!(shown.iter().any(|l| l.contains("not in a git repository")));
        assert!(shown
            .iter()
            .any(|l| l.contains("could change something is refused")));
        assert!(shown.iter().any(|l| l.contains("no check")));
        assert!(shown.iter().any(|l| l.contains("one run at a time")));
        assert!(!shown.iter().any(|l| l.contains("/again go")));
    }

    #[test]
    fn a_row_keeps_what_the_run_took_at_the_right() {
        let passed = row(&run(1, Ending::Passed, "It has 16 lines."), true)[0].text();
        assert!(passed.contains("✓ passed"), "{passed}");
        assert!(passed.ends_with("2 tool calls · 48s · $0.09"), "{passed}");

        // A reason that fits stays in the row.
        let short = row(&run(3, Ending::Failed("no \"16\"".to_string()), "x"), true);
        assert_eq!(short.len(), 1);
        assert!(short[0].text().contains("3  ✗ no \"16\""));

        // One that does not is given whole under it, never cut.
        let long = "the answer does not contain \"the config file has sixteen lines in all\"";
        let failed = text(&row(&run(12, Ending::Failed(long.to_string()), "x"), true));
        assert!(failed[0].contains("12  ✗ failed"), "{failed:#?}");
        assert!(failed[0].ends_with("$0.09"), "{failed:#?}");
        assert!(failed.iter().all(|line| width(line) <= ROW), "{failed:#?}");
        let under: Vec<&str> = failed[1..].iter().map(|line| line.trim()).collect();
        assert_eq!(under.join(" "), long);

        // Without a check the answer's first line stands where the verdict would.
        let shown = row(&run(2, Ending::Passed, "It has 16 lines."), false)[0].text();
        assert!(shown.contains("· It has 16 lines."), "{shown}");
    }

    #[test]
    fn the_summary_is_a_pass_rate_with_a_check_and_a_likeness_without() {
        let runs = vec![
            run(1, Ending::Passed, "16"),
            run(2, Ending::Failed("no".to_string()), "15"),
            run(3, Ending::Passed, "16"),
            run(4, Ending::Stopped, ""),
        ];
        let home = Some(Path::new("/data"));
        // Joined, so the folder is written the way this system writes one.
        let records = Path::new("/data").join("again").join("t");
        let checked = text(&summary(&runs, true, &records, home));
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
        let all: Vec<Run> = (1..=5).map(|n| run(n, Ending::Passed, "16")).collect();
        let said = text(&summary(&all, true, Path::new("/x"), None));
        assert!(
            said[0].contains(
                "5 of 5 passed, pass rate 100.0% (5 runs: the true rate may be as low as 57%)"
            ),
            "{said:#?}"
        );

        let unchecked = text(&summary(&runs, false, Path::new("/data/again/t"), None));
        assert!(unchecked[0].contains("2 of 3 answers began the same way"));

        let none = text(&summary(&runs[3..], true, Path::new("/x"), None));
        assert_eq!(none, vec!["  Stopped before a run finished.".to_string()]);

        let broken = vec![
            run(1, Ending::Errored("no answer".to_string()), ""),
            run(2, Ending::Passed, "16"),
        ];
        let said = text(&summary(&broken, true, Path::new("/x"), None));
        assert!(
            said[0].contains("1 of 1 passed · 1 did not finish"),
            "{said:#?}"
        );
        let said = text(&summary(&broken[..1], true, Path::new("/x"), None));
        assert_eq!(said, vec!["  None of the 1 runs finished.".to_string()]);
    }
}
