//! Whether the person can take a task's work as it is.
//!
//! Git knows whether a change fits on the branch, and the check whether the
//! work is right. Each of the two reads like a yes alone, so both are put
//! together here, once for every front end and for the coordinator.

use super::{CheckOutcome, Task, TaskCheck, TaskNow, TaskStage, TaskView};
use crate::worktrees::{Change, NotMerged};

/// Whether a task's change is ready to be merged.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Readiness {
    /// It fits on the branch, and nothing that looked at the work speaks
    /// against it. Say who looked.
    Ready(FoundRight),
    /// It is not, for all of these reasons.
    NotReady(Vec<WhyNotReady>),
}

/// Who found a task's work right.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FoundRight {
    /// The project's command, and the agent of this name where the project
    /// has one for that too.
    ByCommand(Option<String>),
    /// Only the agent of this name. It is a model and can be wrong.
    ByAgent(String),
    /// Nobody looked: the project has no check.
    ByNobody,
}

/// What keeps a task's change from being ready.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WhyNotReady {
    /// Its agent is at work, waits for the person, or is about to begin.
    AtWork,
    /// Its agent was stopped, failed, or broke off before it was done.
    NotFinished,
    /// The check failed, or nobody can tell from it whether the work is right.
    NotPassed(CheckOutcome),
    /// The files are others than those that passed the check.
    ChangedSinceTheCheck,
    /// Git can't put it on the branch as that is now.
    DoesNotFit(NotMerged),
}

impl TaskView {
    /// Whether the task's change is ready to be merged. `change` is what a
    /// [look](super::LookAtTask) at it found. `None` where there is nothing to
    /// merge, or nobody knows because there was no look.
    #[must_use]
    pub fn readiness(&self, change: Option<&Change>) -> Option<Readiness> {
        readiness(&self.task, &self.now, change)
    }
}

/// See [`TaskView::readiness`].
pub(super) fn readiness(task: &Task, now: &TaskNow, change: Option<&Change>) -> Option<Readiness> {
    let is_empty = change.is_some_and(|change| {
        change.files.is_empty() || matches!(change.fits, Err(NotMerged::Nothing))
    });
    if !task.is_unmerged() || is_empty {
        return None;
    }
    let only = |why| Some(Readiness::NotReady(vec![why]));
    if !matches!(now, TaskNow::AtRest | TaskNow::Open) {
        return only(WhyNotReady::AtWork);
    }
    if !matches!(task.stage, TaskStage::Answered { .. }) {
        return only(WhyNotReady::NotFinished);
    }
    let check = task.check.as_ref();
    let mut why = Vec::new();
    match check.map(|check| (&check.outcome, check)) {
        Some((CheckOutcome::Passed, check)) => {
            if change.is_some_and(|change| !check.is_of(change)) {
                why.push(WhyNotReady::ChangedSinceTheCheck);
            }
        }
        Some((CheckOutcome::NothingToCheck, _)) | None => {}
        Some((outcome, _)) => why.push(WhyNotReady::NotPassed(outcome.clone())),
    }
    if let Some(Err(not)) = change.map(|change| &change.fits) {
        why.push(WhyNotReady::DoesNotFit(not.clone()));
    }
    if !why.is_empty() {
        return Some(Readiness::NotReady(why));
    }
    // Without a look nobody knows whether it fits.
    change.map(|_| Readiness::Ready(check.map_or(FoundRight::ByNobody, found_right)))
}

fn found_right(check: &TaskCheck) -> FoundRight {
    let agent = check.passed_by_agent().map(str::to_string);
    match (&check.outcome, &check.command, agent) {
        (CheckOutcome::Passed, Some(_), agent) => FoundRight::ByCommand(agent),
        (CheckOutcome::Passed, None, Some(agent)) => FoundRight::ByAgent(agent),
        _ => FoundRight::ByNobody,
    }
}

impl Readiness {
    /// The answer for a model that is asked whether task `number` is ready.
    /// It begins with what matters most: a model passes over what stands in
    /// the middle of a longer text.
    pub(super) fn answer(&self, number: u32) -> String {
        let fits = "It fits on the user's branch, so they can look at it and decide.";
        match self {
            Self::Ready(FoundRight::ByCommand(agent)) => {
                let too = agent.as_ref().map_or_else(String::new, |agent| {
                    format!(" An agent, {agent}, found it right too.")
                });
                format!(
                    "Yes. The work of task {number} passed the user's own command, and it fits on \
                     their branch.{too}"
                )
            }
            Self::Ready(FoundRight::ByAgent(agent)) => {
                format!("{} {fits}", only_by_agent(number, agent))
            }
            Self::Ready(FoundRight::ByNobody) => {
                format!(
                    "Not checked by anyone: nobody has looked at the work of task {number}. {fits}"
                )
            }
            Self::NotReady(why) => {
                let why: Vec<_> = why.iter().map(|why| why.says(number)).collect();
                format!("No. {}", why.join(" "))
            }
        }
    }
}

impl WhyNotReady {
    fn says(&self, number: u32) -> String {
        match self {
            Self::AtWork => format!("The agent of task {number} is not done."),
            Self::NotFinished => format!("The agent of task {number} did not finish its work."),
            Self::NotPassed(outcome) => not_passed(number, outcome),
            Self::ChangedSinceTheCheck => {
                format!("The files of task {number} have changed since its check passed.")
            }
            Self::DoesNotFit(why) => {
                format!("The change of task {number} can't be merged now: {why}.")
            }
        }
    }
}

/// That a check does not let anybody take the work for right.
pub(super) fn not_passed(number: u32, outcome: &CheckOutcome) -> String {
    match outcome {
        CheckOutcome::Failed(_) => {
            format!("The work of task {number} did not pass its check, which {outcome}.")
        }
        outcome => format!(
            "The work of task {number} is not checked: nobody has found it right. The check is \
             {outcome}."
        ),
    }
}

/// That an agent's word is all there is.
pub(super) fn only_by_agent(number: u32, agent: &str) -> String {
    format!(
        "Not checked by a command: only an agent, {agent}, has found the work of task {number} \
         right. It is a model and can be wrong."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProjectTaskId;
    use serde_json::{json, Value};

    fn task(stage: Value, check: Value) -> Task {
        let task = json!({
            "id": ProjectTaskId::new(), "number": 3, "title": "Milk", "words": "Add milk",
            "agent": null, "provider": "near", "writes": true, "folder": "/shop",
            "worktree": crate::types::WorktreeId::new(), "chat": "a", "conversation": null,
            "made_at": 1, "stage": stage, "revision": 1, "check": check,
        });
        serde_json::from_value(task).expect("a task")
    }

    fn change(files: usize, fits: Result<(), NotMerged>) -> Change {
        Change::for_a_test(files, fits)
    }

    /// Git said that a change could be merged, and a model read "ready", of
    /// work that had failed.
    #[test]
    fn only_work_that_fits_and_that_nothing_speaks_against_is_ready() {
        let answered = || json!({ "answered": { "said": "Done." } });
        let (fits, moved) = (change(1, Ok(())), change(1, Err(NotMerged::GitIsBusy)));
        let says = |stage: Value, check: Value, change: Option<&Change>| {
            readiness(&task(stage, check), &TaskNow::AtRest, change).map(|ready| ready.answer(3))
        };
        let by_agent = json!({ "agent": "reviewer", "provider": "near" });
        let failed = json!({ "outcome": { "failed": { "exited": 1 } }, "command": "make test" });
        let undecided = json!({ "outcome": { "undecided": "no_verdict" } });
        let passed = json!({ "outcome": "passed", "command": "make test" });
        let word = json!({ "outcome": "passed", "by_agent": by_agent });
        for (check, change, begins) in [
            (
                passed.clone(),
                &fits,
                "Yes. The work of task 3 passed the user's own command",
            ),
            (
                word,
                &fits,
                "Not checked by a command: only an agent, reviewer, has found",
            ),
            (
                Value::Null,
                &fits,
                "Not checked by anyone: nobody has looked at the work of task 3. It fits",
            ),
            (
                failed.clone(),
                &fits,
                "No. The work of task 3 did not pass its check, which failed",
            ),
            (undecided, &fits, "No. The work of task 3 is not checked"),
            (
                passed.clone(),
                &moved,
                "No. The change of task 3 can't be merged now",
            ),
        ] {
            let says = says(answered(), check, Some(change)).expect("it is known");
            assert!(says.starts_with(begins), "{begins}: {says}");
        }
        let both = says(answered(), failed.clone(), Some(&moved)).expect("it is known");
        assert!(both.contains("did not pass") && both.contains("can't be merged now"));

        // Nobody looked at the change, and the check alone says no.
        assert!(says(answered(), failed, None).is_some_and(|it| it.starts_with("No.")));
        assert_eq!(says(answered(), passed.clone(), None), None);
        assert_eq!(
            says(answered(), passed.clone(), Some(&change(0, Ok(())))),
            None
        );
        assert_eq!(says(json!("thrown_away"), Value::Null, Some(&fits)), None);
        let stopped = says(json!("stopped"), Value::Null, Some(&fits));
        assert!(stopped.is_some_and(|it| it.contains("did not finish")));

        let mut checked = passed;
        checked["of"] = json!(crate::types::ChangeId::of(b"another"));
        let since = says(answered(), checked, Some(&fits)).expect("it is known");
        assert!(
            since.contains("have changed since its check passed"),
            "{since}"
        );
        let busy = readiness(
            &task(answered(), Value::Null),
            &TaskNow::Working,
            Some(&fits),
        );
        assert_eq!(busy, Some(Readiness::NotReady(vec![WhyNotReady::AtWork])));
    }
}
