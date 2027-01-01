//! Tasks that broke off when a program ended, and go on in the next one.

#[path = "project_tasks/shop.rs"]
mod shop;

use std::time::Duration;

use acton_ai::approval::desk::Answer;
use acton_ai::prelude::*;
use acton_ai::projects::work::{
    EndedBy, EnterProject, LeaveProject, ProjectView, PutOffTasks, QueuedFor, Settle, StartTask,
    Task, TaskError, TaskNow, TaskStage, TaskView, WhyNot,
};
use acton_ai::session::asked::AnswerCall;

use shop::*;

impl App {
    /// The program is gone without a word to anybody.
    async fn dies(self) {
        self.ai.shutdown().await.expect("it stops");
    }

    async fn enters(&self) {
        self.work.ask(EnterProject).await.expect("it answers");
    }

    async fn starts(&self, number: u32) -> Result<Task, TaskError> {
        let started = self.work.ask(StartTask { number }).await;
        started.expect("it answers").result
    }

    /// The view, once it is known that these broke off.
    async fn broke_off(&self, numbers: &[u32]) -> ProjectView {
        let is_broken = |view: &ProjectView, number| {
            let stage = view.task(number).map(|one| one.task.stage.clone());
            stage == Some(TaskStage::BrokenOff)
        };
        loop {
            let view = self.look().await;
            if numbers.iter().all(|number| is_broken(&view, *number)) {
                return view;
            }
            // A chat's lock goes with the last of its program's actors.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn is_at_work(&self, number: u32) -> ProjectView {
        let works =
            |one: &TaskView| one.now == TaskNow::Working && one.task.stage == TaskStage::Working;
        self.once(|view| view.task(number).is_some_and(works)).await
    }
}

fn waiting(view: &ProjectView) -> Vec<(u32, WhyNot)> {
    let waiting = view.waiting_to_go_on();
    waiting
        .map(|(one, why)| (one.task.number, why.clone()))
        .collect()
}

fn went_on(view: &ProjectView) -> Vec<u32> {
    view.went_on().map(|one| one.task.number).collect()
}

#[tokio::test]
async fn a_task_goes_on_by_itself_once_when_its_program_died() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    // The builder's model is on this machine.
    let one = app.hands_out("held tea").await;
    app.is_at_work(one).await;
    app.dies().await;

    let app = machine.app(|_| {}).await;
    let view = app.broke_off(&[one]).await;
    let task = &view.task(one).expect("it is there").task;
    assert_eq!(task.ended_by, Some(EndedBy::Died));
    // Who only looks has nothing go on.
    assert_eq!(view.task(one).map(|one| &one.now), Some(&TaskNow::AtRest));
    app.enters().await;
    let view = app.is_at_work(one).await;
    assert_eq!((went_on(&view), waiting(&view)), (vec![one], vec![]));
    app.dies().await;

    // It may be what makes the program die.
    let app = machine.app(|_| {}).await;
    app.broke_off(&[one]).await;
    app.enters().await;
    let view = app.look().await;
    assert_eq!(waiting(&view), [(one, WhyNot::WentOnBefore)]);
    machine.model.lets_go_on();
    app.starts(one).await.expect("it goes on");
    let task = app.answered(one).await;
    assert!(matches!(&task.stage, TaskStage::Answered { said } if said == "Done: held tea"));
    assert!(!task.went_on && task.ended_by.is_none());
    // It was asked once, and is asked nothing when it has answered.
    assert_eq!(task.later, Vec::<String>::new());
    assert_eq!(app.starts(one).await, Err(TaskError::HasBegun));
    app.ends().await;
}

#[tokio::test]
async fn what_was_allowed_before_is_asked_again() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let one = app.hands_out("thrice echo tea").await;
    let asks = |view: &ProjectView| {
        view.task(one)
            .is_some_and(|one| one.now == TaskNow::Asks(1))
    };
    app.once(asks).await;
    let runs = app.open(one).await.expect("it is open");
    let ticket = runs.session.view().asked_calls[0].ticket;
    let chat = runs.session.running().await.expect("it runs");
    let always = AnswerCall::new(ticket, Answer::Always);
    assert!(chat.ask(always).await.expect("it answers").taken);
    // The second time nobody is asked. Then the model thinks.
    let has_run_twice = |said: &str| said.matches("exit_code").count() == 2;
    while !machine
        .model
        .heard
        .lock()
        .expect("a lock")
        .iter()
        .any(|said| has_run_twice(said))
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    drop((runs, chat));
    app.dies().await;

    let app = machine.app(|_| {}).await;
    app.broke_off(&[one]).await;
    app.enters().await;
    machine.model.lets_go_on();
    let view = app.once(asks).await;
    assert_eq!(went_on(&view), [one]);
    // It goes on from the work that is there.
    let heard = machine.model.heard.lock().expect("a lock").last().cloned();
    assert!(has_run_twice(&heard.expect("it was asked")));
    app.ends().await;
}

#[tokio::test]
async fn what_the_person_left_waits_for_their_word() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    let (one, two) = (
        app.hands_out("held tea").await,
        app.hands_out("held milk").await,
    );
    app.is_at_work(one).await;
    app.stop(one).await.expect("it is stopped");
    app.is_at_work(two).await;
    app.ends().await;

    let app = machine.app(|_| {}).await;
    app.enters().await;
    let view = app.look().await;
    // One that they stopped is no question.
    assert_eq!(waiting(&view), [(two, WhyNot::TheyLeft)]);
    let put_off = PutOffTasks { tasks: vec![two] };
    app.work.ask(put_off).await.expect("it answers");
    assert_eq!(waiting(&app.look().await), []);
    app.ends().await;

    // Nor is it one the next time, and each can still go on.
    let app = machine.app(|_| {}).await;
    app.enters().await;
    assert_eq!(waiting(&app.look().await), []);
    machine.model.gate.add_permits(2);
    for number in [one, two] {
        app.starts(number).await.expect("it goes on");
    }
    app.answered(one).await;
    assert!(!app.answered(two).await.put_off);
    app.ends().await;
}

#[tokio::test]
async fn those_that_go_on_take_their_places_in_order() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(2)).await;
    let (one, two) = (
        app.hands_out("held tea").await,
        app.hands_out("held milk").await,
    );
    app.is_at_work(one).await;
    app.is_at_work(two).await;
    app.changes(|project| project.tasks_at_once = Some(1)).await;
    app.dies().await;

    let app = machine.app(|_| {}).await;
    app.broke_off(&[one, two]).await;
    app.enters().await;
    let view = app.is_at_work(one).await;
    let second = view.task(two).expect("it is there");
    assert_eq!(second.now, TaskNow::Queued(QueuedFor::Place));
    // They leave before its turn has come, so it is asked about like the
    // first.
    app.work.ask(LeaveProject).await.expect("it answers");
    app.dies().await;
    let app = machine.app(|_| {}).await;
    app.enters().await;
    let left = [(one, WhyNot::TheyLeft), (two, WhyNot::TheyLeft)];
    assert_eq!(waiting(&app.look().await), left);
    app.ends().await;
}

#[tokio::test]
async fn nothing_is_spent_that_the_person_would_be_asked_about() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    // Nobody in particular works on a provider elsewhere.
    let task = app.hand_out(None, "thrice echo tea").await;
    let one = task.expect("handed out").number;
    let spent = |view: &ProjectView| view.task(one).is_some_and(|one| !one.task.spent.is_empty());
    app.once(spent).await;
    app.dies().await;

    let app = machine.app(|_| {}).await;
    app.broke_off(&[one]).await;
    app.enters().await;
    assert_eq!(waiting(&app.look().await), [(one, WhyNot::NoBudget)]);
    app.changes(|project| {
        project.coordinator_asks = true;
        project.budget = tokens(1_000_000);
    })
    .await;
    assert_eq!(waiting(&app.look().await), [(one, WhyNot::EachTime)]);
    app.gives(one, Some(tokens(1))).await;
    assert_eq!(waiting(&app.look().await), [(one, WhyNot::UsedUp)]);
    assert_eq!(app.starts(one).await, Err(TaskError::UsedUp));
    app.gives(one, None).await;
    // With a budget it needs nobody.
    app.changes(|project| project.coordinator_asks = false)
        .await;
    let asks = |view: &ProjectView| {
        view.task(one)
            .is_some_and(|one| one.now == TaskNow::Asks(1))
    };
    let view = app.once(asks).await;
    assert_eq!(went_on(&view), [one]);
    app.ends().await;
}

#[tokio::test]
async fn another_model_takes_over_only_on_the_persons_word() {
    let mut machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let one = app.hands_out("run echo tea").await;
    let asks = |view: &ProjectView| {
        view.task(one)
            .is_some_and(|one| one.now == TaskNow::Asks(1))
    };
    app.once(asks).await;
    app.dies().await;

    machine.near = "newer-model";
    let app = machine.app(|_| {}).await;
    app.broke_off(&[one]).await;
    app.enters().await;
    let tried = |view: &ProjectView| !waiting(view).is_empty();
    let view = app.once(tried).await;
    let why = TaskError::OtherModel {
        was: "near-model (near)".to_string(),
        now: "newer-model (near)".to_string(),
    };
    assert_eq!(waiting(&view), [(one, WhyNot::Trouble(Box::new(why)))]);
    app.starts(one).await.expect("it goes on");
    // The question went with the program, and the command did not run. What
    // the model hears depends on how much the chat had noted by then: if
    // nothing of the call, it makes it once more and the person is asked anew.
    let went_on = |view: &ProjectView| {
        let has_answered = |one: &TaskView| matches!(one.task.stage, TaskStage::Answered { .. });
        asks(view) || view.task(one).is_some_and(has_answered)
    };
    let view = app.once(went_on).await;
    let task = &view.task(one).expect("it is there").task;
    if let TaskStage::Answered { said } = &task.stage {
        // It may also have noted that nobody was left to ask, as the program
        // ended around it.
        let is_told = said.contains("did not run") || said.contains("partly run");
        assert!(is_told, "{said}");
    }
    app.ends().await;
}

#[tokio::test]
async fn one_of_two_programs_goes_on_with_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let one = app.hands_out("held tea").await;
    machine.model.hears(1).await;
    app.dies().await;

    let (here, there) = (machine.app(|_| {}).await, machine.app(|_| {}).await);
    here.broke_off(&[one]).await;
    there.broke_off(&[one]).await;
    tokio::join!(here.enters(), there.enters());
    machine.model.lets_go_on();
    for app in [&here, &there] {
        // The one that is second sees it when it looks again.
        loop {
            let view = app.look().await;
            assert_eq!(waiting(&view), []);
            let task = &view.task(one).expect("it is there").task;
            if matches!(task.stage, TaskStage::Answered { .. }) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    let heard = machine.model.heard.lock().expect("a lock").len();
    assert_eq!(heard, 2, "once before it broke off, and once after");
    here.ends().await;
    there.ends().await;
}

#[tokio::test]
async fn without_a_worktree_the_agent_hears_that_files_may_have_changed() {
    let machine = Machine::without_git();
    let app = machine.app(|_| {}).await;
    let one = app.hands_out("held tea").await;
    machine.model.hears(1).await;
    app.dies().await;

    let app = machine.app(|_| {}).await;
    app.broke_off(&[one]).await;
    app.enters().await;
    machine.model.lets_go_on();
    app.answered(one).await;
    let asked = machine.model.asked.lock().expect("a lock").clone();
    let says = |at: usize| asked[at].0.contains("may have changed files since");
    assert_eq!((says(0), says(asked.len() - 1)), (false, true));
    app.ends().await;
}

#[tokio::test]
async fn what_another_program_did_is_seen_without_a_look() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hands_out("write milk.txt fresh").await;
    app.answered(1).await;
    app.stop(1).await.expect("it is at rest");
    app.enters().await;
    // Who leaves and comes back sees it too.
    app.work.ask(LeaveProject).await.expect("it answers");
    app.enters().await;

    let other = machine.app(|_| {}).await;
    other.hands_out("hello").await;
    other.answered(2).await;
    let change = other.change(1).await.expect("read").id.clone();
    let change = Some(change);
    let thrown = other.settle(1, Settle::ThrowAway { change }).await;
    thrown.expect("it is gone");
    // Nobody asks the first one to look again.
    let view = app
        .once(|view| {
            let gone = view.task(1).map(|one| &one.task.stage) == Some(&TaskStage::ThrownAway);
            gone && view.task(2).is_some()
        })
        .await;
    assert_eq!(view.task(2).expect("there").task.title, "hello");
    other.ends().await;
    app.ends().await;
}
