//! What a terminal says of the check of a task's work.

use serde_json::{json, Value};

use super::words::line_of;
use crate::approval::make_safe;
use crate::cli::error::{CliError, CliErrorKind};
use crate::cli::program_name;
use crate::projects::work::{CheckOutcome, TaskCheck, Undecided};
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
    let command = line_of(&check.command);
    let mut lines = match &check.outcome {
        CheckOutcome::NothingToCheck => return Vec::new(),
        CheckOutcome::Passed => {
            let after = sent_back(check.sent_back);
            let after = after.map_or_else(String::new, |times| {
                format!(" Its agent was sent back to work {times} before.")
            });
            vec![format!("Its check passed: `{command}`.{after}")]
        }
        CheckOutcome::Failed(failed) => {
            let after = sent_back(check.sent_back);
            let after = after.map_or_else(String::new, |times| {
                format!(" Its agent was sent back to work {times} and did not put it right.")
            });
            vec![format!("Its check failed: `{command}` {failed}.{after}")]
        }
        CheckOutcome::Undecided(why) => vec![undecided(why, &command, of)],
    };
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
    if most == Printed::No || check.outcome == CheckOutcome::Passed {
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
