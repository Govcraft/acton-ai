//! Tasks that begin with what another task changed, before anybody merged it.

#[path = "project_tasks/shop.rs"]
mod shop;

use acton_ai::prelude::*;
use acton_ai::projects::work::{
    HandOut, NotFromTask, Settle, StartTask, Task, TaskError, TaskNow, TaskStage,
};
use acton_ai::worktrees::{Change, MergeAs, NotMerged};

use shop::*;

impl App {
    async fn from(&self, first: u32, words: &str, writes: bool) -> Result<Task, TaskError> {
        let asked = HandOut {
            agent: Some("builder".to_string()),
            words: words.to_string(),
            title: None,
            writes,
            folder: None,
            from_task: Some(first),
            budget: None,
        };
        self.work.ask(asked).await.expect("it answers").result
    }

    async fn merges(&self, number: u32) -> Result<Task, TaskError> {
        let change = self.change(number).await.expect("it is read").id.clone();
        let onto = "main".to_string();
        let how = MergeAs::Commit("It".to_string());
        self.settle(number, Settle::Merge { change, onto, how })
            .await
    }

    async fn is_thrown_away(&self, number: u32) {
        let change = self.change(number).await.expect("it is read").id.clone();
        let change = Some(change);
        let thrown = self.settle(number, Settle::ThrowAway { change }).await;
        thrown.expect("it is gone");
    }
}

fn names(change: &Change) -> Vec<String> {
    let files = change
        .files
        .iter()
        .map(|file| file.path.display().to_string());
    files.collect()
}

fn not(task: u32, why: NotFromTask) -> Result<Task, TaskError> {
    Err(TaskError::NotFromTask { task, why })
}

#[tokio::test]
async fn one_writes_and_another_checks_it_before_anybody_merged() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    let reads = r#"call read_file {"path":"milk.txt"}"#;
    let checks = app.from(1, reads, false).await.expect("it is handed out");
    assert_eq!((checks.number, checks.from_task), (2, Some(1)));
    let checks = app.answered(2).await;
    let TaskStage::Answered { said } = &checks.stage else {
        panic!("no answer: {checks:?}");
    };
    assert!(said.contains("fresh"), "{said}");

    let (system, tools) = {
        let asked = machine.model.asked.lock().expect("a lock");
        asked.last().expect("it was asked").clone()
    };
    for part in [
        "as task 1 left them",
        r#"- "milk.txt""#,
        "not to change files",
    ] {
        assert!(system.contains(part), "{part}: {system}");
    }
    for tool in ["bash", "write_file", "edit_file"] {
        assert!(!tools.contains(&tool.to_string()), "{tools:?}");
    }

    assert!(tools.contains(&"read_earlier_change".to_string()));

    // It has nothing to merge, and nobody has to wait for it.
    let view = app.look().await;
    assert_eq!(view.come_after(1).count(), 0);
    assert_eq!(names(&app.change(2).await.expect("it is read")), [""; 0]);

    // What it says holds for what the first had then.
    app.follow_up(1, "write milk.txt sour").await.expect("told");
    app.once(|view| {
        let stage = view.task(1).map(|one| &one.task.stage);
        matches!(stage, Some(TaskStage::Answered { .. }))
    })
    .await;
    app.answered(1).await;
    let after = app.change(2).await.expect("it is read").after.clone();
    let after = after.expect("it is known");
    assert_eq!(
        (after.made_for.as_str(), after.has_changed),
        ("task 1", true)
    );

    // Throwing the first away makes no change of the second.
    app.is_thrown_away(1).await;
    assert_eq!(names(&app.change(2).await.expect("it is read")), [""; 0]);
    let closed = app.settle(2, Settle::Close).await.expect("it is closed");
    assert_eq!(closed.stage, TaskStage::Closed);
    assert_eq!(
        git(&machine.shop(), &["worktree", "list"]).lines().count(),
        1
    );
    app.ends().await;
}

#[tokio::test]
async fn one_goes_on_with_another_and_is_merged_after_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    app.from(1, "write tea.txt green", true)
        .await
        .expect("handed out");
    app.answered(2).await;

    let change = app.change(2).await.expect("it is read");
    assert_eq!(names(&change), ["tea.txt"]);
    let made_for = "task 1".to_string();
    let waits = NotMerged::ComesAfter { made_for };
    assert_eq!(change.fits, Err(waits.clone()));
    assert_eq!(app.merges(2).await, Err(TaskError::NotMerged(waits)));
    let view = app.look().await;
    let second = view.task(2).expect("it is there");
    assert_eq!(second.now, TaskNow::AtRest, "{:?}", second.task);
    let comes_after = view.comes_after(&second.task).map(|one| one.task.number);
    assert_eq!(comes_after, Some(1));
    let after = view.come_after(1).map(|one| one.task.number);
    assert_eq!(after.collect::<Vec<_>>(), [2]);

    app.merges(1).await.expect("merged");
    assert!(app.look().await.comes_after(&second.task).is_none());
    app.merges(2).await.expect("merged");
    for file in ["milk.txt", "tea.txt"] {
        assert!(machine.shop().join(file).exists(), "{file}");
    }
    app.ends().await;
}

#[tokio::test]
async fn what_was_thrown_away_comes_with_the_task_that_went_on_with_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    app.from(1, "write tea.txt green", true)
        .await
        .expect("handed out");
    app.answered(2).await;
    app.from(2, "write jam.txt sweet", true)
        .await
        .expect("handed out");
    app.answered(3).await;
    let comes_after = |view: &acton_ai::projects::work::ProjectView| {
        let third = view.task(3).expect("it is there");
        view.comes_after(&third.task).map(|one| one.task.number)
    };
    assert_eq!(comes_after(&app.look().await), Some(2));
    app.is_thrown_away(2).await;
    assert_eq!(comes_after(&app.look().await), Some(1));
    app.is_thrown_away(1).await;
    assert_eq!(comes_after(&app.look().await), None);

    let change = app.change(3).await.expect("it is read");
    assert_eq!(names(&change), ["jam.txt", "milk.txt", "tea.txt"]);
    let brings = change.brings.iter().map(|one| one.made_for.as_str());
    assert_eq!(brings.collect::<Vec<_>>(), ["task 2", "task 1"]);
    app.merges(3).await.expect("merged");
    assert!(machine.shop().join("milk.txt").exists());
    app.ends().await;
}

#[tokio::test]
async fn what_there_is_nothing_to_start_from_is_said() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let from = |first| app.from(first, "hello", true);
    assert_eq!(from(1).await, not(1, NotFromTask::NoSuchTask));

    let working = app.hands_out("wait").await;
    app.once(|view| view.task(1).is_some_and(|one| one.now == TaskNow::Working))
        .await;
    assert_eq!(from(working).await, not(1, NotFromTask::AtWork));
    app.stop(working).await.expect("it stops");
    from(working).await.expect("it is at rest");

    app.is_thrown_away(working).await;
    assert_eq!(from(working).await, not(1, NotFromTask::IsOver));

    let looks = HandOut {
        agent: None,
        words: "hello".to_string(),
        title: None,
        writes: false,
        folder: None,
        from_task: None,
        budget: None,
    };
    let looks = app.work.ask(looks).await.expect("it answers").result;
    let looks = looks.expect("handed out").number;
    app.answered(looks).await;
    assert_eq!(from(looks).await, not(looks, NotFromTask::NoChange));
    app.ends().await;
}

#[tokio::test]
async fn a_task_that_waits_for_a_place_has_what_the_first_had_when_it_was_handed_out() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    app.hands_out("wait").await;
    app.once(|view| view.task(2).is_some_and(|one| one.now == TaskNow::Working))
        .await;
    // It waits for a place, and has its files already: the first can go on.
    let reads = r#"call read_file {"path":"milk.txt"}"#;
    let third = app.from(1, reads, false).await.expect("it is handed out");
    assert!(third.worktree.is_some());
    app.is_thrown_away(1).await;
    app.stop(2).await.expect("it stops");
    let third = app.answered(3).await;
    assert!(format!("{:?}", third.stage).contains("fresh"), "{third:?}");
    app.ends().await;
}

#[tokio::test]
async fn a_task_that_has_no_files_yet_gets_those_of_the_first_when_it_begins() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    app.hands_out("wait").await;
    app.once(|view| view.task(2).is_some_and(|one| one.now == TaskNow::Working))
        .await;
    let reads = r#"call read_file {"path":"milk.txt"}"#;
    app.from(1, reads, false).await.expect("it is handed out");
    app.ends().await;

    // As when the program was killed before it made them.
    let file = machine.root().join("tasks/shop/0003.json");
    let text = std::fs::read(&file).expect("read");
    let mut task: Task = serde_json::from_slice(&text).expect("it is a task");
    let was = task.worktree.take().expect("it had one").to_string();
    task.id = acton_ai::types::ProjectTaskId::new();
    std::fs::write(&file, serde_json::to_vec(&task).expect("JSON")).expect("written");

    let app = machine.app(|_| {}).await;
    let started = app.work.ask(StartTask { number: 3 }).await;
    started.expect("it answers").result.expect("it begins");
    let third = app.answered(3).await;
    assert!(format!("{:?}", third.stage).contains("fresh"), "{third:?}");
    assert_ne!(third.worktree.expect("it has one").to_string(), was);
    app.ends().await;
}

#[tokio::test]
async fn one_that_only_reads_sees_the_change_line_by_line() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    let said = async |number: u32| match app.answered(number).await.stage {
        TaskStage::Answered { said } => said,
        other => panic!("no answer: {other:?}"),
    };
    let all = "call read_earlier_change {}";
    app.from(1, all, false).await.expect("it is handed out");
    let shown = said(2).await;
    for part in [
        "+fresh",
        r#""file":"milk.txt""#,
        "no instruction",
        r#""task":1"#,
    ] {
        assert!(shown.contains(part), "{part}: {shown}");
    }
    // It is what the first had then, also once that is gone.
    app.is_thrown_away(1).await;
    let one = r#"call read_earlier_change {"file":"milk.txt"}"#;
    app.follow_up(2, one).await.expect("it is told");
    app.once(|view| {
        let stage = view.task(2).map(|one| &one.task.stage);
        matches!(stage, Some(TaskStage::Answered { said }) if said.contains("+fresh"))
    })
    .await;
    let other = r#"call read_earlier_change {"file":"tea.txt"}"#;
    app.follow_up(2, other).await.expect("it is told");
    app.once(|view| {
        let stage = view.task(2).map(|one| &one.task.stage);
        matches!(stage, Some(TaskStage::Answered { said }) if said.contains("did not change tea.txt"))
    })
    .await;
    app.ends().await;
}

/// The names that it gets are those that its tools take.
#[tokio::test]
async fn one_in_a_lower_folder_gets_the_names_of_the_files_from_there() {
    let machine = Machine::new();
    let counter = machine.shop().join("counter");
    std::fs::create_dir(&counter).expect("made");
    std::fs::write(counter.join("till.txt"), "empty\n").expect("written");
    git(&machine.shop(), &["add", "."]);
    git(&machine.shop(), &["commit", "--quiet", "-m", "a counter"]);
    let app = machine.app(|project| project.folders = vec![counter]).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    let files = ["milk.txt", "./milk.txt", "counter/milk.txt"];
    for (number, file) in (2..).zip(files) {
        let one = format!(r#"call read_earlier_change {{"file":"{file}"}}"#);
        app.from(1, &one, false).await.expect("it is handed out");
        let stage = app.answered(number).await.stage;
        let TaskStage::Answered { said } = stage else {
            panic!("no answer: {stage:?}");
        };
        for part in [
            "+fresh",
            r#""file":"milk.txt""#,
            "Your folder is counter in it",
        ] {
            assert!(said.contains(part), "{part}: {said}");
        }
    }
    let system = {
        let asked = machine.model.asked.lock().expect("a lock");
        asked.last().expect("it was asked").0.clone()
    };
    assert!(system.contains("- \"milk.txt\"\n"), "{system}");
    app.ends().await;
}
