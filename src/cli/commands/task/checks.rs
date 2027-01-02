//! What a terminal says of the check of a task's work.

use serde_json::{json, Value};

use super::words::line_of;
use crate::approval::make_safe;
use crate::cli::error::{CliError, CliErrorKind};
use crate::cli::program_name;
use crate::projects::work::{CheckFailure, CheckOutcome, TaskCheck, Undecided};
use crate::worktrees::Change;

/// The most lines of what a command printed that stand below an answer.
const FEW_LINES: usize = 20;

/// How much of what a command printed is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cli::commands) enum Printed {
    /// Nothing.
    No,
    /// The last lines.
    End,
    /// All that is kept.
    All,
}

/// Where the work was checked, which says what can be done next.
#[derive(Clone, Copy, Debug)]
pub(in crate::cli::commands) struct Of<'a> {
    /// The project, as its file is called.
    pub(in crate::cli::commands) project: &'a str,
    pub(in crate::cli::commands) task: u32,
    /// What the task changed by now, where that is known.
    pub(in crate::cli::commands) change: Option<&'a Change>,
}

/// What came of the check of a task's work. Nothing for a task that changed
/// no file.
pub(in crate::cli::commands) fn of_check(
    check: &TaskCheck,
    of: Of<'_>,
    printed: Printed,
) -> Vec<String> {
    let (program, number) = (program_name(), of.task);
    let by = by(check);
    let mut lines = match &check.outcome {
        CheckOutcome::NothingToCheck => return Vec::new(),
        CheckOutcome::Passed => {
            let after = sent_back(check.sent_back);
            let after = after.map_or_else(String::new, |times| {
                format!(" Its agent was sent back to work {times} before.")
            });
            vec![format!("Its check passed: {by}.{after}")]
        }
        CheckOutcome::Failed(failed) => {
            let after = sent_back(check.sent_back);
            let after = after.map_or_else(String::new, |times| {
                format!(" Its agent was sent back to work {times} and did not put it right.")
            });
            vec![match failed {
                CheckFailure::SaidSo => format!("Its check failed: {by}.{after}"),
                failed => {
                    let command = command(check);
                    format!("Its check failed: `{command}` {failed}.{after}")
                }
            }]
        }
        CheckOutcome::Undecided(why) => vec![undecided(why, &command(check), of)],
    };
    if let Some(said) = check.by_agent.as_ref().filter(|_| printed != Printed::No) {
        if !said.why.is_empty() {
            lines.push(format!("{} said why:", line_of(&said.agent)));
            let why = make_safe(&said.why).to_string();
            lines.extend(why.lines().map(|line| format!("  {line}")));
        }
        if !said.taken_back.is_empty() {
            lines.push(
                "It first said that the task did not ask for this, and took that back when it \
                 was asked again. Look at it yourself:"
                    .to_string(),
            );
            let places = said.taken_back.iter();
            lines.extend(places.map(|place| format!("  {}", line_of(place))));
        }
        if said.by_file {
            lines.push(
                "Very many places changed, so it was asked about each file, and not about each \
                 place. It looked less closely."
                    .to_string(),
            );
        }
    }
    lines.extend(said(check, printed, number));
    let is_known = !matches!(
        check.outcome,
        CheckOutcome::Undecided(Undecided::NotPutBack { .. })
    );
    if of.change.is_some_and(|now| has_changed(check, now)) && is_known {
        lines.push(format!(
            "Its files have changed since then. `{program} task check {number}` checks them again."
        ));
    }
    if !check.wrote.is_empty() {
        let wrote = check.wrote.iter();
        let wrote: Vec<_> = wrote.map(|file| line_of(&file.to_string_lossy())).collect();
        lines.push(format!(
            "The command itself changed {}, which the change has now.",
            wrote.join(", ")
        ));
    }
    if !check.deleted.is_empty() {
        let deleted = check.deleted.iter();
        let deleted: Vec<_> = deleted
            .map(|file| line_of(&file.to_string_lossy()))
            .collect();
        lines.push(format!(
            "While it ran without the change, the command deleted {}, which git does not have.",
            deleted.join(", ")
        ));
    }
    lines
}

fn command(check: &TaskCheck) -> String {
    line_of(check.command.as_deref().unwrap_or_default())
}

/// Who says that the work is right, or wrong.
fn by(check: &TaskCheck) -> String {
    let command = check
        .command
        .as_ref()
        .map(|_| format!("`{}`", command(check)));
    let agent = check
        .by_agent
        .as_ref()
        .map(|said| format!("the agent {}", line_of(&said.agent)));
    let wrong = matches!(check.outcome, CheckOutcome::Failed(CheckFailure::SaidSo));
    match (command, agent) {
        (None, Some(agent)) if wrong => format!("{agent} says that it is not right"),
        (Some(command), Some(agent)) if wrong => {
            format!("{command} passed, and {agent} says that the work is not right")
        }
        (None, Some(agent)) => format!("{agent} says that it is right"),
        (Some(command), Some(agent)) => format!("{command}, and {agent} says that it is right"),
        (Some(command), None) => command,
        (None, None) => String::new(),
    }
}

fn undecided(why: &Undecided, command: &str, of: Of<'_>) -> String {
    let (program, number, project) = (program_name(), of.task, of.project);
    match why {
        Undecided::NotAgreed => format!(
            "Its work was not checked, because you have not agreed to `{command}`. `{program} \
             project check {project}` shows what it does and asks you, and `{program} task check \
             {number}` checks this task then."
        ),
        Undecided::Stopped => format!(
            "Its work is not checked: that was stopped. `{program} task check {number}` checks it."
        ),
        Undecided::NotFinished { failed: None } => {
            let by = match command {
                "" => String::new(),
                command => format!(": `{command}`"),
            };
            format!("Its check has not finished, so nobody can tell whether the work is right{by}.")
        }
        Undecided::NotFinished {
            failed: Some(failed),
        } => format!(
            "Its check has failed: `{command}` {failed}. It was to run without the change too, \
             which would say whether that is why, and has not finished."
        ),
        Undecided::FailsWithoutToo(failed) => format!(
            "Its check says nothing: `{command}` {failed}, and it fails without the change too. \
             Its agent was not sent back to work."
        ),
        Undecided::NotPutBack { .. } => format!(
            "Its work is not checked: {}. Throwing the task away loses them.",
            line_of(&why.to_string())
        ),
        why => {
            let why = line_of(&why.to_string());
            format!("Nobody can tell from its check whether the work is right: {why}.")
        }
    }
}

fn sent_back(times: u8) -> Option<String> {
    match times {
        0 => None,
        1 => Some("once".to_string()),
        2 => Some("twice".to_string()),
        many => Some(format!("{many} times")),
    }
}

/// What the command printed, for a check that didn't pass.
fn said(check: &TaskCheck, most: Printed, number: u32) -> Vec<String> {
    let is_of_no_use = matches!(
        check.outcome,
        CheckOutcome::Passed | CheckOutcome::Failed(CheckFailure::SaidSo)
    );
    if most == Printed::No || is_of_no_use {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let without = check.printed_without.as_deref();
    let without = without.filter(|_| {
        let outcome = &check.outcome;
        matches!(outcome, CheckOutcome::Undecided(_))
    });
    let parts = [
        ("It printed:", Some(check.printed.as_str())),
        ("Without the change it printed:", without),
    ];
    for (what, printed) in parts {
        let printed = printed.map(str::trim_end).unwrap_or_default();
        if printed.trim().is_empty() {
            continue;
        }
        let all: Vec<_> = printed.lines().collect();
        let from = match most {
            Printed::End => all.len().saturating_sub(FEW_LINES),
            Printed::No | Printed::All => 0,
        };
        lines.push(what.to_string());
        if from > 0 {
            let program = program_name();
            lines.push(format!("  (`{program} task show {number}` has more)"));
        }
        let shown = all[from..].iter();
        lines.extend(shown.map(|line| format!("  {}", make_safe(&line.replace('\t', "    ")))));
    }
    lines
}

/// Whether the files are others than those that were checked.
fn has_changed(check: &TaskCheck, now: &Change) -> bool {
    check.of.as_ref().is_some_and(|of| *of != now.id)
}

/// A check as `--json` prints it, with what the task changed by now.
pub(in crate::cli::commands) fn told_check(check: &TaskCheck, now: Option<&Change>) -> Value {
    let outcome = match &check.outcome {
        CheckOutcome::Passed => "passed",
        CheckOutcome::Failed(_) => "failed",
        CheckOutcome::Undecided(_) => "undecided",
        CheckOutcome::NothingToCheck => "nothing_to_check",
    };
    json!({
        "outcome": outcome,
        "says": check.outcome.to_string(),
        "command": check.command,
        "by_agent": check.by_agent.as_ref().map(|said| json!({
            "agent": said.agent,
            "provider": said.provider,
            "why": said.why,
            "taken_back": said.taken_back,
            "by_file": said.by_file,
            "used_tokens": said.spent.total_tokens(),
        })),
        "printed": check.printed,
        "printed_without": check.printed_without,
        "sent_back": check.sent_back,
        "deleted": check.deleted,
        "wrote": check.wrote,
        "changed_since": now.map(|now| has_changed(check, now)),
    })
}

/// How a command ends that was there to check something. A script can tell
/// that the work is wrong from nobody knowing.
pub(in crate::cli::commands) fn ends_as(
    outcome: &CheckOutcome,
    what: &str,
) -> Result<(), CliError> {
    let kind = match outcome {
        CheckOutcome::Passed | CheckOutcome::NothingToCheck => return Ok(()),
        CheckOutcome::Failed(_) => CliErrorKind::CheckFailed {
            why: format!("the check of {what} failed"),
        },
        CheckOutcome::Undecided(_) => CliErrorKind::CheckUndecided {
            why: format!("the check of {what} says nothing"),
        },
    };
    Err(CliError { kind })
}
