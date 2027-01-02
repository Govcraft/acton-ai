//! The chat in which a person talks with their project's coordinator: what it
//! hears of the tasks, when it goes on by itself, and when it doesn't.

#[path = "project_tasks/shop.rs"]
mod shop;

use acton_ai::agents::{AgentFile, AgentSource, SaveAgent, SaveAgentTo};
use acton_ai::memory::DeleteSession;
use acton_ai::prelude::*;
use acton_ai::projects::work::coordinator::{CloseCoordinator, OpenCoordinator, StopAll};
use acton_ai::projects::work::{
    ProjectView, ReportedLimit, ReportedState, Settle, TaskError, TaskNow, TaskRuns,
};
use acton_ai::session::chat::{Stop, Submit};
use acton_ai::session::row::{AskedBy, Question, What};
use acton_ai::session::view::View;
use acton_ai::worktrees::{Change, MergeAs};
use serde_json::json;
use shop::*;
use std::time::Duration;
use tokio::time::{sleep, timeout};

/// Longer than the coordinator waits before it goes on by itself.
const QUIET: Duration = Duration::from_millis(1_600);

/// The person's side of the chat.
struct Talk(TaskRuns);

impl App {
    async fn opens(&self, agreed: bool) -> Result<Talk, TaskError> {
        let opened = self.work.ask(OpenCoordinator { agreed }).await;
        opened.expect("it answers").result.map(Talk)
    }

    async fn closes(&self) -> Result<(), TaskError> {
        let closed = timeout(PATIENCE, self.work.ask(CloseCoordinator)).await;
        closed.expect("in time").expect("it answers").result
    }

    async fn talks(&self) -> Talk {
        let opened = timeout(PATIENCE, self.opens(false)).await;
        opened.expect("in time").expect("it opens")
    }
}

impl Talk {
    /// The view, once it is as `wanted`.
    async fn once(&self, wanted: impl Fn(&View) -> bool + Sync) -> View {
        let mut view = self.0.session.watch();
        let seen = timeout(PATIENCE, view.wait_for(|view| wanted(view))).await;
        let seen = seen.map(|seen| seen.expect("the chat is open").clone());
        seen.unwrap_or_else(|_| {
            let view = view.borrow();
            let (rows, turn) = (told(&view), &view.turn);
            panic!(
                "it did not come to that: {rows:#?} {turn:#?} {:#?}",
                view.asked_calls
            )
        })
    }

    async fn sends(&self, words: &str) {
        let chat = self.0.session.running().await.expect("it runs");
        let sent = chat.ask(Submit::new(Question::new(words))).await;
        assert!(sent.expect("it answers").refused.is_none());
    }

    /// What it answered.
    async fn says(&self, words: &str) -> String {
        let before = answers(&self.0.session.view());
        self.sends(words).await;
        let view = self.once(|view| answers(view) > before && view.turn.is_none());
        told(&view.await).last().expect("an answer").clone()
    }

    async fn starts(&self, words: &str) -> String {
        let task = json!({ "agent": "builder", "words": words, "changes_files": true });
        self.says(&format!("call start_task {task}")).await
    }
}

fn answers(view: &View) -> usize {
    let rows = view.rows.iter();
    rows.filter(|row| matches!(row.what, What::Answer(_)))
        .count()
}

/// The chat, one line for each row.
fn told(view: &View) -> Vec<String> {
    let line = |row: &acton_ai::session::row::Row| match &row.what {
        What::Question(asked) if asked.by == AskedBy::TheirTasks => "by itself".to_string(),
        What::Question(asked) => format!("person: {}", asked.text),
        What::Answer(answer) => format!("{:?}: {}", answer.ending, answer.text),
        What::Reported(news) => {
            let tasks = news.reports.iter();
            let tasks = tasks.map(|one| match &one.state {
                ReportedState::Answered { said } => format!("{} {said}", one.task),
                state => format!("{} {state:?}", one.task),
            });
            let limit = if news.limit_raised { "limit " } else { "" };
            format!("news: {limit}{}", tasks.collect::<Vec<_>>().join(", "))
        }
        other => format!("{other:?}"),
    };
    view.rows.iter().map(line).collect()
}

fn is_at(view: &ProjectView, number: u32, now: &TaskNow) -> bool {
    view.task(number).is_some_and(|one| one.now == *now)
}

#[tokio::test]
async fn it_goes_on_once_when_its_agents_have_answered() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    assert!(app.look().await.coordinator.is_none());
    let talk = app.talks().await;
    for words in ["held one", "held two"] {
        let said = talk.starts(words).await;
        assert!(said.contains(r#""task":"#), "{said}");
    }
    // Two answers that come together are one turn.
    machine.model.gate.add_permits(2);
    let view = talk.once(|view| answers(view) == 3 && view.turn.is_none());
    let rows = told(&view.await);
    assert_eq!(
        rows[4..7],
        [
            "news: 1 Done: held one, 2 Done: held two".to_string(),
            "by itself".to_string(),
            rows[6].clone(),
        ],
        "{rows:#?}"
    );
    assert!(rows[6].starts_with("Complete: "), "{rows:#?}");
    let heard = machine.model.heard_last("News of the project's tasks.");
    let heard = heard.expect("the model hears it");
    assert!(heard.contains(r#""task":1,"title":"held one""#), "{heard}");

    // That was all, and a task of the person's is only told.
    let own = app.hands_out("three").await;
    app.answered(own).await;
    sleep(QUIET).await;
    assert_eq!(told(&talk.0.session.view()), rows);
    talk.says("hello").await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows[7..9], ["news: 3 Done: three", "person: hello"]);
    // Nothing is told twice.
    talk.says("again").await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows[10], "person: again", "{rows:#?}");

    // It is run like a task, and is none.
    let rests = |view: &ProjectView| {
        let own = view.coordinator.as_ref().expect("there is one");
        (&own.now, own.provider.as_str()) == (&TaskNow::Open, "mine")
    };
    let view = app.once(rests).await;
    assert_eq!(view.tasks.len(), 3);
    let closed = app.settle(0, Settle::Close).await;
    assert_eq!(closed, Err(TaskError::NoSuchTask));
    let stopped = app.stop(0).await;
    assert_eq!(stopped, Err(TaskError::NoSuchTask));
    app.ends().await;

    // Another program shows the same, and nothing begins because it does.
    let app = machine.app(|_| {}).await;
    let talk = app.talks().await;
    assert_eq!(told(&talk.0.session.view()), rows);
    sleep(QUIET).await;
    assert_eq!(told(&talk.0.session.view()), rows);
    app.ends().await;
}

#[tokio::test]
async fn it_has_these_tools_and_no_other() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let talk = app.talks().await;
    let team = talk.says("call list_team {}").await;
    assert!(team.contains(r#""agent":"builder""#), "{team}");
    let read = talk.says(r#"call read_file {"path":"shop.txt"}"#).await;
    assert!(read.contains("tea"), "{read}");
    let said = talk
        .says(r#"call write_file {"path":"shop.txt","content":"gone"}"#)
        .await;
    assert!(said.contains("not on this agent's allowlist"), "{said}");
    let text = std::fs::read_to_string(machine.shop().join("shop.txt"));
    assert_eq!(text.expect("it is there"), "tea\n");

    let (system, mut tools) = {
        let asked = machine.model.asked.lock().expect("a lock");
        asked.last().expect("it was asked").clone()
    };
    tools.sort();
    assert_eq!(
        tools,
        [
            "calculate",
            "fit_task",
            "get_context_remaining",
            "glob",
            "grep",
            "list_directory",
            "list_tasks",
            "list_team",
            "read_file",
            "read_task",
            "start_task",
            "tell_task",
            "update_plan",
        ]
    );
    for part in ["Sell tea.", "Be kind to customers.", "Only the user merges"] {
        assert!(system.contains(part), "{part}: {system}");
    }
    app.ends().await;
}

#[tokio::test]
async fn it_stays_quiet_when_the_person_wants_that() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    talk.starts("held one").await;

    // They stop its answer: what its agents say waits for them.
    talk.sends("wait").await;
    let turn = talk.once(|view| view.turn.is_some()).await.turn;
    let row = turn.expect("it runs").row;
    let chat = talk.0.session.running().await.expect("it runs");
    chat.send(Stop { row }).await;
    talk.once(|view| view.turn.is_none()).await;
    machine.model.gate.add_permits(1);
    app.answered(1).await;
    sleep(QUIET).await;
    let before = answers(&talk.0.session.view());
    talk.says("go on").await;
    let view = talk.0.session.view();
    assert_eq!(answers(&view), before + 1);
    assert!(told(&view).contains(&"news: 1 Done: held one".to_string()));

    // The same when they stop everything, its answer too.
    talk.starts("held two").await;
    talk.sends("wait").await;
    talk.once(|view| view.turn.is_some()).await;
    app.work.ask(StopAll).await.expect("it answers");
    let view = talk.0.session.view();
    assert!(view.turn.is_none(), "it stopped with the others");
    app.follow_up(1, "more").await.expect("it is told");
    app.answered(1).await;
    sleep(QUIET).await;
    assert_eq!(answers(&talk.0.session.view()), answers(&view));
    // Once they write, it may start tasks again.
    let said = talk.starts("four").await;
    assert!(said.contains(r#""task":3"#), "{said}");
    talk.once(|view| told(view).contains(&"by itself".to_string()))
        .await;

    // It can't be asked any more when nothing is left to use.
    let view = talk.once(|view| view.turn.is_none()).await;
    app.changes(|project| project.budget = tokens(1)).await;
    app.once(|view| view.spending.is_used_up()).await;
    app.follow_up(3, "more").await.expect("it is told");
    app.failed(3).await;
    sleep(QUIET).await;
    assert_eq!(answers(&talk.0.session.view()), answers(&view));

    // With more to use it goes on, and knows why it can.
    app.changes(|project| project.budget = tokens(1_000_000))
        .await;
    let before = answers(&view);
    let view = talk.once(|view| answers(view) > before && view.turn.is_none());
    let said = told(&view.await);
    let news = said.iter().rfind(|line| line.starts_with("news: "));
    let news = news.expect("there is news");
    assert!(news.starts_with("news: limit 3 Failed"), "{news}");
    talk.says("go on").await;
    let news = told(&talk.0.session.view());
    let limits = news.iter().filter(|line| line.contains("limit 3"));
    assert_eq!(limits.count(), 1, "it is told once");
    app.ends().await;
}

#[tokio::test]
async fn it_hears_that_a_task_may_use_more() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let talk = app.talks().await;
    talk.starts("one").await;
    app.answered(1).await;
    let by_itself = |view: &View| told(view).contains(&"by itself".to_string());
    talk.once(|view| by_itself(view) && view.turn.is_none())
        .await;
    let limits = |view: &View| -> Vec<_> {
        let rows = view.rows.iter().filter_map(|row| match &row.what {
            What::Reported(news) => Some(news.reports.iter().map(|one| one.limit)),
            _ => None,
        });
        rows.flatten().collect()
    };
    assert_eq!(limits(&talk.0.session.view()), [None]);

    // It is theirs to decide, so it waits for what they say next.
    for (most, limit) in [
        (1, ReportedLimit::UsedUp),
        (1_000_000, ReportedLimit::Raised),
    ] {
        let before = talk.0.session.view();
        app.gives(1, Some(tokens(most))).await;
        sleep(QUIET).await;
        let view = talk.0.session.view();
        assert_eq!(answers(&view), answers(&before));
        talk.says("go on").await;
        let heard = limits(&talk.0.session.view());
        assert_eq!(heard.last(), Some(&Some(limit)));
        assert_eq!(heard.len(), limits(&before).len() + 1);
    }
    talk.says("go on").await;
    assert_eq!(limits(&talk.0.session.view()).len(), 3, "it is told once");
    app.ends().await;
}

#[tokio::test]
async fn its_agent_is_the_one_that_the_project_names_now() {
    let machine = Machine::new();
    let app = machine
        .app(|project| {
            project.budget = tokens(1_000_000);
            project.coordinator = Some("builder".to_string());
            // It needn't be on the team.
            project.team = Some(Vec::new());
        })
        .await;
    let talk = app.talks().await;
    talk.says("hello").await;
    let is_builder = || {
        let asked = machine.model.asked.lock().expect("a lock");
        let system = &asked.last().expect("it was asked").0;
        system.contains("You are the builder.")
    };
    assert!(is_builder());
    let view = app.look().await;
    let own = view.coordinator.as_ref().expect("there is one");
    assert_eq!(
        (own.agent.as_deref(), own.provider.as_str()),
        (Some("builder"), "near")
    );
    let own = own.spending.tokens;
    assert!(own > 0 && view.spending.tokens == own, "it is on the books");
    app.ends().await;

    // The chat stays, and goes to another place only with their yes.
    let app = machine.app(|_| {}).await;
    app.changes(|project| project.coordinator = None).await;
    let is_none = |view: &ProjectView| {
        let project = view.project.as_ref();
        project.is_some_and(|found| found.project.coordinator.is_none())
    };
    app.once(is_none).await;
    for _ in 0..2 {
        let opened = app.opens(false).await;
        assert!(
            matches!(opened.err(), Some(TaskError::NewPlace(_))),
            "it asks"
        );
    }
    let talk = app.opens(true).await.expect("they agreed");
    assert!(told(&talk.0.session.view())[0].contains("hello"));
    talk.says("hello again").await;
    assert!(!is_builder());
    let view = app.look().await;
    let own = view.coordinator.as_ref().expect("there is one");
    assert_eq!(
        (own.agent.as_deref(), own.provider.as_str()),
        (None, "mine")
    );
    app.ends().await;
}

#[tokio::test]
async fn one_program_at_a_time_has_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let talk = app.talks().await;
    talk.says("hello").await;
    let other = machine.app(|_| {}).await;
    let opened = other.opens(false).await;
    assert_eq!(opened.err(), Some(TaskError::OpenElsewhere));
    let view = other.look().await;
    let own = view.coordinator.as_ref().expect("there is one");
    assert_eq!(own.now, TaskNow::Elsewhere);
    app.ends().await;
    let talk = other.talks().await;
    assert_eq!(told(&talk.0.session.view())[0], "person: hello");
    other.ends().await;
}

/// It hears of what its agents do first, and what was said is there for
/// whoever opens it next.
#[tokio::test]
async fn it_is_closed_when_nothing_is_under_way() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    // There is none yet.
    assert_eq!(app.closes().await, Ok(()));
    let talk = app.talks().await;
    talk.starts("held one").await;
    assert_eq!(app.closes().await, Err(TaskError::AtWork));
    machine.model.gate.add_permits(1);
    app.once(|view| !view.is_under_way()).await;
    drop(talk);
    assert_eq!(app.closes().await, Ok(()));
    let view = app.look().await;
    let own = view.coordinator.as_ref().expect("there is one");
    assert_eq!(own.now, TaskNow::AtRest);
    assert!(own.runs.is_none());

    // Another program can have it now.
    let other = machine.app(|_| {}).await;
    let talk = other.talks().await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows.len(), 5, "{rows:#?}");
    drop(talk);
    // Who comes back while it closes gets one that is open.
    let (closed, talk) = tokio::join!(other.closes(), other.opens(false));
    assert_eq!(closed, Ok(()));
    let talk = talk.unwrap_or_else(|why| panic!("{why}"));
    assert!(talk.says("hello").await.contains("hello"));
    other.ends().await;
    app.ends().await;
}

#[tokio::test]
async fn reports_that_a_small_window_has_no_room_for_come_next() {
    let machine = Machine::new();
    let app = machine
        .app(|project| {
            project.budget = tokens(1_000_000);
            project.tasks_at_once = Some(10);
        })
        .await;
    let talk = app.talks().await;
    let long = format!("held {}", "many words ".repeat(400));
    for number in 0..10 {
        if number == 5 {
            // Eight for each message of theirs, and this counts anew.
            talk.says("go on").await;
        }
        talk.starts(&long).await;
    }
    let at_work = |view: &ProjectView| (1..=10).all(|one| is_at(view, one, &TaskNow::Working));
    app.once(at_work).await;
    machine.model.gate.add_permits(10);
    // The model's window is small, so a note has no room for all of them. What
    // waits is told in the next one, by itself too.
    let of_ten = |view: &View| {
        let rows = view.rows.iter();
        let news = rows.filter_map(|row| match &row.what {
            What::Reported(news) => Some(news.reports.len()),
            _ => None,
        });
        let news: Vec<_> = news.collect();
        view.turn.is_none() && news.iter().sum::<usize>() == 10 && news.len() <= 3
    };
    talk.once(of_ten).await;
    for task in 1..=10 {
        let its = format!(r#""task":{task},"title":"#);
        assert!(machine.model.heard_last(&its).is_some(), "{task}");
    }
    app.ends().await;
}

#[tokio::test]
async fn a_task_that_is_told_and_waits_shows_as_that() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    talk.starts("run touch made.txt").await;
    let asks = |view: &ProjectView| {
        let now = view.task(1).map(|one| &one.now);
        matches!(now, Some(TaskNow::Asks(_)))
    };
    app.once(asks).await;
    // The person sees it on the project's page. The coordinator is told, and
    // does not go on for it.
    sleep(QUIET).await;
    assert_eq!(answers(&talk.0.session.view()), 1);
    talk.says("how is it").await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows[2], "news: 1 WaitsForTheUser", "{rows:#?}");
    let heard = machine.model.heard_last("News of the project's tasks.");
    let heard = heard.expect("it is told");
    let waits_for = r#""waits_for":"their OK for the command `touch made.txt`""#;
    assert!(heard.contains(waits_for), "{heard}");
    let listed = talk.says("call list_tasks {}").await;
    assert!(listed.contains(waits_for), "{listed}");
    app.stop(1).await.expect("it stops");
    app.once(|view| is_at(view, 1, &TaskNow::AtRest)).await;
    app.ends().await;
}

#[tokio::test]
async fn an_agent_with_few_tools_can_coordinate() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.coordinator = Some("planner".to_string()))
        .await;
    let opened = app.opens(false).await;
    let nobody = TaskError::NoAgent {
        name: "planner".to_string(),
    };
    assert_eq!(opened.err(), Some(nobody));

    let mut planner = AgentFile::new("planner", "Plans");
    planner.tools = Some(vec!["glob".to_string(), "bash".to_string()]);
    let text = planner.to_text().expect("it can be written");
    let to = SaveAgentTo::New(AgentSource::Own);
    let saved = app.agents.ask(SaveAgent { to, text }).await;
    saved.expect("it answers").result.expect("it is saved");
    let talk = app.talks().await;
    let said = talk.starts("one").await;
    assert!(said.contains(r#""task":1"#), "{said}");
    let tools = {
        let asked = machine.model.asked.lock().expect("a lock");
        let mut each = asked.iter().map(|(_, tools)| tools);
        let its = each.find(|tools| tools.iter().any(|tool| tool == "start_task"));
        its.expect("it was asked").clone()
    };
    assert_eq!(tools.len(), 7, "{tools:?}");
    assert!(tools.contains(&"glob".to_string()), "{tools:?}");
    app.ends().await;
}

#[tokio::test]
async fn it_hears_which_change_fits_no_more_and_that_a_merge_was_refused() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    for (number, words) in [(1, "write milk.txt fresh"), (2, "write milk.txt sour")] {
        let task = json!({
            "agent": "builder", "words": words, "changes_files": true, "from_task": 0,
        });
        talk.says(&format!("call start_task {task}")).await;
        app.answered(number).await;
    }
    talk.once(|view| {
        let told = told(view).join("\n");
        told.contains("news: 1") && told.contains("2 It said") && view.turn.is_none()
    })
    .await;
    let merging = |change: &Change| Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add milk".to_string()),
    };
    let heard = || {
        let heard = machine.model.heard_last("News of the project's tasks.");
        let heard = heard.expect("it is told");
        let news = heard.rsplit("News of the project's tasks.").next();
        news.expect("there is some").to_string()
    };
    let first = app.change(1).await.expect("read");
    app.settle(1, merging(&first)).await.expect("merged");
    let before = answers(&talk.0.session.view());
    sleep(QUIET).await;
    assert_eq!(answers(&talk.0.session.view()), before, "it waits for them");
    talk.says("I merged one").await;
    let why = "the branch changed in the same places: milk.txt";
    let news = heard();
    assert!(
        news.contains(&format!(r#""does_not_fit_on_the_branch":"{why}""#)),
        "{news}"
    );
    assert!(
        news.contains(r#""state":"merged_by_the_user""#) && news.contains("`fit_task` helps"),
        "{news}"
    );
    assert!(!news.contains(r#""merge_refused":"#), "{news}");
    let not = format!("No. The change of task 2 can't be merged now: {why}.");
    let not = format!(r#""READY_TO_MERGE":"{not}""#);
    assert!(news.contains(&not), "{news}");

    // The person tries it all the same.
    let second = app.change(2).await.expect("read");
    let refused = app.settle(2, merging(&second)).await;
    assert!(refused.is_err(), "{refused:?}");
    talk.says("it did not work").await;
    let news = heard();
    assert!(
        news.contains(&format!(r#""merge_refused":"{why}""#)),
        "{news}"
    );
    // That is told once.
    let count = |view: &View| told(view).iter().filter(|row| is_news(row)).count();
    let before = count(&talk.0.session.view());
    talk.says("hello").await;
    assert_eq!(count(&talk.0.session.view()), before);
    // It is no news, and the model reads with each message that the task is
    // not ready: it may have said something else before.
    let reminder = heard();
    assert!(reminder.contains("is said has no news"), "{reminder}");
    assert!(reminder.contains(&not), "{reminder}");
    assert!(!reminder.contains(r#""state":"#), "{reminder}");
    app.ends().await;
}

#[tokio::test]
async fn it_hears_when_a_refused_merge_would_work_by_now() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    let own = app.hands_out("write milk.txt fresh").await;
    app.answered(own).await;
    // The person has a file of that name themselves.
    let theirs = machine.shop().join("milk.txt");
    std::fs::write(&theirs, "mine").expect("written");
    let change = app.change(own).await.expect("read");
    let merge = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add milk".to_string()),
    };
    let refused = app.settle(own, merge).await;
    assert!(refused.is_err(), "{refused:?}");
    let says = async |words: &str| {
        talk.says(words).await;
        let heard = machine.model.heard_last("News of the project's tasks.");
        let heard = heard.expect("it is told");
        let line = heard.lines().rfind(|line| line.contains(r#""task":"#));
        line.expect("there is some").to_string()
    };
    let news = says("it did not work").await;
    assert!(news.contains(r#""READY_TO_MERGE":"No. "#), "{news}");
    assert!(!news.contains("fits_now"), "{news}");
    std::fs::remove_file(&theirs).expect("removed");
    let news = says("I moved my file").await;
    assert!(news.contains(r#""merge_refused":"#), "{news}");
    assert!(news.contains(r#""fits_now":true"#), "{news}");
    assert!(!news.contains("does_not_fit"), "{news}");
    assert!(
        news.contains("Not checked by anyone: nobody has looked at the work of task 1."),
        "{news}"
    );
    app.ends().await;
}

fn is_news(row: &str) -> bool {
    row.starts_with("news: ")
}

#[tokio::test]
async fn a_front_end_without_a_person_sees_when_it_is_over() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    assert!(!app.look().await.is_under_way());
    talk.starts("held one").await;
    assert!(app.look().await.is_under_way());
    machine.model.gate.add_permits(1);
    // Not between the agent's answer and the turn that hears of it.
    app.once(|view| !view.is_under_way()).await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows.len(), 5, "{rows:#?}");
    assert_eq!(rows[2..4], ["news: 1 Done: held one", "by itself"]);
    app.ends().await;
}

#[tokio::test]
async fn a_chat_that_was_deleted_begins_anew() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let talk = app.talks().await;
    talk.says("hello").await;
    let own = app.hands_out("one").await;
    app.answered(own).await;
    let name = talk.0.session.name().expect("it is saved").to_string();
    app.ends().await;

    let app = machine.app(|_| {}).await;
    let deleted = app.store.ask(DeleteSession { name }).await;
    deleted.expect("it answers").result.expect("it is deleted");
    // What there was before it is not news to it, and what comes is.
    let talk = app.talks().await;
    talk.says("hello").await;
    let rows = told(&talk.0.session.view());
    assert_eq!((rows.len(), rows[0].as_str()), (2, "person: hello"));
    let own = app.hands_out("two").await;
    app.answered(own).await;
    talk.says("again").await;
    let rows = told(&talk.0.session.view());
    assert_eq!(rows[2..4], ["news: 2 Done: two", "person: again"]);
    app.ends().await;
}
