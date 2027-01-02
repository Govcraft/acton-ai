//! What the person sees of the news that a project's coordinator is told.

use crate::projects::work::{ReportedState, TasksReported};

/// Which tasks there was news of, in one line.
pub(crate) fn told(news: &TasksReported) -> String {
    let tasks = news.reports.iter().map(|report| {
        let how = match &report.state {
            ReportedState::Answered { .. } => "answered",
            ReportedState::Failed { .. } => "failed",
            ReportedState::WaitsForTheUser => "waits for you",
            ReportedState::StoppedByTheUser => "stopped",
            ReportedState::BrokenOff => "broken off",
            ReportedState::MergedByTheUser { .. } => "merged",
            ReportedState::TakenByTheUser { .. } => "taken into your files",
            ReportedState::KeptByTheUser { .. } => "kept as a branch",
            ReportedState::ThrownAwayByTheUser => "thrown away",
            ReportedState::ClosedByTheUser => "closed",
        };
        format!("{} {how}", report.task)
    });
    let tasks = tasks.collect::<Vec<_>>().join(", ");
    let limit = "that the limit is raised";
    if !news.is_news() {
        let tasks = news.reminders.iter().map(|one| one.task.to_string());
        let tasks = tasks.collect::<Vec<_>>().join(", ");
        return format!("The coordinator is reminded of tasks that are not ready: {tasks}.");
    }
    match (tasks.is_empty(), news.limit_raised) {
        (true, _) => format!("The coordinator is told {limit}."),
        (false, true) => format!("The coordinator is told {limit}, and of tasks: {tasks}."),
        (false, false) => format!("The coordinator is told of tasks: {tasks}."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_person_sees_which_tasks_and_how_they_are() {
        let news = "News of the project's tasks. Each line is one task.\n\
            {\"task\":3,\"title\":\"Milk\",\"state\":\"answered\",\"said\":\"Done.\"}\n\
            {\"task\":4,\"title\":\"Tea\",\"state\":\"waits_for_the_user\"}";
        let news = TasksReported::read(news).expect("it is one");
        assert_eq!(
            told(&news),
            "The coordinator is told of tasks: 3 answered, 4 waits for you."
        );
        let reminder = "News of the project's tasks.\n\
            {\"task\":3,\"title\":\"Milk\",\"READY_TO_MERGE\":\"No.\"}";
        let reminder = TasksReported::read(reminder).expect("it is one");
        assert!(told(&reminder).ends_with("not ready: 3."));
    }
}
