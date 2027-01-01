//! Two tasks that change the same place: the one is merged, and the other is
//! fitted to that.

#[path = "project_tasks/shop.rs"]
mod shop;

use std::sync::Arc;

use acton_ai::accounting::Allowance;
use acton_ai::prelude::*;
use acton_ai::projects::work::{
    FitTask, ProjectView, Settle, StopTask, SwapTaskVersions, TaskError, TaskNow, TaskStage,
};
use acton_ai::session::row::{AskedBy, What};
use acton_ai::worktrees::{Change, MergeAs, NotFitted, NotMerged, WorktreeError};

use shop::*;

fn merging(change: &Change, message: &str) -> Settle {
    Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit(message.to_string()),
    }
}

impl App {
    async fn fits(&self, number: u32, change: &Change) -> Result<(), TaskError> {
        let fit = FitTask {
            number,
            change: change.id.clone(),
            agreed: false,
        };
        self.work.ask(fit).await.expect("it answers").result
    }

    async fn swaps(&self, number: u32, change: &Change) -> Result<(), TaskError> {
        let swap = SwapTaskVersions {
            number,
            change: change.id.clone(),
            agreed: false,
        };
        self.work.ask(swap).await.expect("it answers").result
    }

    /// Two tasks that wrote the same file. The first is merged as `message`.
    /// The change of the second, which is returned, clashes with it then.
    async fn clashes(&self, message: &str) -> Arc<Change> {
        for (number, words) in [(1, "write milk.txt fresh"), (2, "write milk.txt sour")] {
            self.hands_out(words).await;
            self.answered(number).await;
        }
        let first = self.change(1).await.expect("read");
        let merged = self.settle(1, merging(&first, message)).await;
        merged.expect("it is merged");
        let second = self.change(2).await.expect("read");
        assert!(matches!(second.fits, Err(NotMerged::Clashes(_))));
        second
    }

    fn milk(&self, machine: &Machine, view: &ProjectView) -> String {
        let task = view.task(2).expect("there");
        let worktree = task.task.worktree.as_ref().expect("it has one");
        let all = std::fs::read_dir(machine.root().join("worktrees")).expect("there");
        let mut all = all.flatten().map(|one| one.path());
        let folder = all.find(|one| one.join(worktree.to_string()).exists());
        let folder = folder.expect("there").join(worktree.to_string());
        std::fs::read_to_string(folder.join("files/milk.txt")).expect("read")
    }
}

#[tokio::test]
async fn an_agent_fits_its_change_to_the_branch_and_the_person_merges_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let before = app.clashes("do: solve milk.txt both").await;
    app.fits(2, &before).await.expect("it is fitted");
    let task = app.answered(2).await;
    let now = app.change(2).await.expect("read");
    assert!(now.fits.is_ok(), "{:?}", now.fits);
    assert!(now.id != before.id && now.has_other_version);
    let fitted = now.fitted.as_ref().expect("it was");
    assert_eq!(fitted.clashed, [std::path::Path::new("milk.txt")]);
    let told = machine
        .model
        .heard_last("[The user's branch")
        .expect("told");
    assert!(told.contains("- milk.txt\n"), "{told}");
    assert!(told.contains("<<<<<<<"), "it read the marks: {told}");

    // It is not the person's message, and no part of what they asked.
    assert_eq!(task.later, [] as [String; 0]);
    let runs = app.open(2).await.expect("it is open");
    let view = runs.session.view();
    let asked = view.rows.iter().filter_map(|row| match &row.what {
        What::Question(question) => Some(question.by),
        _ => None,
    });
    let asked: Vec<_> = asked.collect();
    assert_eq!(asked, [AskedBy::ThePerson, AskedBy::TheirBranch]);

    // The change that they saw first is not merged for this one.
    let old = app.settle(2, merging(&before, "Add sour milk")).await;
    let since = NotMerged::Failed(WorktreeError::ChangedSince);
    assert_eq!(old.err(), Some(TaskError::NotMerged(since)));

    // There and back again.
    assert_eq!(app.milk(&machine, &app.look().await), "both");
    app.swaps(2, &now).await.expect("gone back");
    assert_eq!(app.milk(&machine, &app.look().await), "sour");
    let back = app.change(2).await.expect("read");
    assert_eq!(back.id, before.id);
    app.swaps(2, &back).await.expect("gone forth");
    let forth = app.change(2).await.expect("read");
    assert_eq!(forth.id, now.id);
    let merged = app.settle(2, merging(&forth, "Add sour milk")).await;
    let merged = merged.expect("it is merged");
    assert!(matches!(merged.stage, TaskStage::Merged { .. }));
    let milk = std::fs::read_to_string(machine.shop().join("milk.txt"));
    assert_eq!(milk.expect("read"), "both");
    app.ends().await;
}

#[tokio::test]
async fn an_agent_that_leaves_marks_is_told_once_more() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let before = app.clashes("do: nothing").await;
    app.fits(2, &before).await.expect("it is fitted");
    app.answered(2).await;
    let now = app.change(2).await.expect("read");
    let marked = NotMerged::StillClashes(vec!["milk.txt".into()]);
    assert_eq!(now.fits, Err(marked.clone()));
    let not = app.settle(2, merging(&now, "Add sour milk")).await;
    assert_eq!(not.err(), Some(TaskError::NotMerged(marked)));
    let heard = machine.model.heard.lock().expect("a lock").len();
    app.fits(2, &now).await.expect("it is told again");
    machine.model.hears(heard + 1).await;
    app.answered(2).await;
    assert_eq!(app.change(2).await.expect("read").id, now.id);
    app.ends().await;
}

#[tokio::test]
async fn nothing_moves_where_it_can_not_be_fitted() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let before = app.clashes("do: solve milk.txt both").await;
    // Nobody may use more.
    app.gives(2, Some(tokens(0))).await;
    assert_eq!(app.fits(2, &before).await, Err(TaskError::UsedUp));
    assert_eq!(app.milk(&machine, &app.look().await), "sour");
    app.gives(2, None::<Allowance>).await;
    let none = TaskError::NotFitted(NotFitted::NoOtherVersion);
    assert_eq!(app.swaps(2, &before).await, Err(none));
    let three = app.hands_out("write tea.txt green").await;
    app.answered(three).await;
    let change = app.change(three).await.expect("read");
    let nothing = TaskError::NotFitted(NotFitted::NothingClashes);
    assert_eq!(app.fits(three, &change).await, Err(nothing));

    // While the agent works, nobody takes its files away.
    app.follow_up(2, "held milk").await.expect("told");
    app.once(|view| view.task(2).is_some_and(|one| one.now == TaskNow::Working))
        .await;
    assert_eq!(app.fits(2, &before).await, Err(TaskError::AtWork));
    let stopped = app.work.ask(StopTask { number: 2 }).await;
    stopped.expect("it answers").result.expect("it is stopped");

    // A stopped one is opened for it.
    app.fits(2, &before).await.expect("it is fitted");
    let now = app.answered(2).await;
    let fits = &app.change(2).await.expect("read").fits;
    assert!(fits.is_ok(), "{fits:?} {now:?}");
    app.ends().await;
}
