//! A model that hands out a project's tasks: what it does by itself, what the
//! person is asked first, and what it can't do at all.

#[path = "project_tasks/shop.rs"]
mod shop;

use acton_ai::accounting::Allowance;
use acton_ai::conversation::Conversation;
use acton_ai::prelude::*;
use acton_ai::projects::work::coordinator::{
    AnswerStart, AskedStart, CoordinatorTools, PersonWrote, StartAnswer, StopAll, WhyAsked,
    MOST_STARTS,
};
use acton_ai::projects::work::{HandedOutBy, ProjectView, QueuedFor, Settle, TaskNow, TaskStage};
use acton_ai::worktrees::MergeAs;
use serde_json::{json, Value};
use shop::*;
use std::sync::Arc;
use tokio::time::timeout;

/// A conversation with the coordinator's tools.
struct Lead {
    chat: Conversation,
    work: ActorHandle,
}

impl Lead {
    async fn of(app: &App) -> Self {
        let tools = CoordinatorTools::start(&app.config, &app.work).await;
        let chat = tools
            .install(app.ai.conversation())
            .expect("its names are free");
        Self {
            chat: chat.build().await,
            work: app.work.clone(),
        }
    }

    /// What the coordinator's tool said.
    async fn calls(&self, tool: &str, arguments: Value) -> String {
        let said = self.chat.send(format!("call {tool} {arguments}"));
        let said = timeout(PATIENCE, said).await.expect("it comes back");
        said.expect("it answers").text
    }

    async fn starts(&self, agent: &str, words: &str) -> String {
        let task = json!({
            "agent": agent, "words": words, "changes_files": true, "from_task": 0,
        });
        self.calls("start_task", task).await
    }

    async fn tells(&self, number: u32, words: &str) -> String {
        let told = json!({ "task": number, "words": words });
        self.calls("tell_task", told).await
    }

    async fn person_writes(&self) {
        self.work.ask(PersonWrote).await.expect("it answers");
    }
}

impl App {
    /// What the person is asked, once they are.
    async fn is_asked(&self) -> AskedStart {
        let view = self.once(|view| view.asks.len() == 1).await;
        view.asks[0].clone()
    }

    async fn says(&self, asked: &AskedStart, answer: StartAnswer) -> bool {
        let id = asked.id.clone();
        let taken = self.work.ask(AnswerStart { id, answer }).await;
        taken.expect("it answers").taken
    }
}

fn now(view: &ProjectView, number: u32) -> Option<TaskNow> {
    view.task(number).map(|one| one.now.clone())
}

#[tokio::test]
async fn it_starts_a_task_and_reads_it_and_can_do_nothing_more() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let lead = Lead::of(&app).await;

    let team = lead.calls("list_team", json!({})).await;
    assert!(team.contains(r#""agent":"builder""#), "{team}");
    assert!(team.contains("no provider is named 'nobody'"), "{team}");

    let said = lead.starts("builder", "write milk.txt fresh").await;
    assert!(said.contains(r#""task":1"#), "{said}");
    assert!(!said.contains("does_not_see"), "{said}");
    let task = app.answered(1).await;
    assert_eq!(task.by, HandedOutBy::TheCoordinator);
    let read = lead.calls("read_task", json!({ "task": 1 })).await;
    let not_merged = r#""not_merged":true"#;
    for part in [
        "milk.txt",
        "+fresh",
        "It said:",
        r#""state":"answered""#,
        not_merged,
        "not in the project's folder",
    ] {
        assert!(read.contains(part), "{part}: {read}");
    }
    assert!(!read.contains("You are told"), "{read}");
    let listed = lead.calls("list_tasks", json!({})).await;
    assert!(listed.contains(not_merged), "{listed}");
    assert!(listed.contains("not_merged_means"), "{listed}");

    // These are all the tools it has.
    let mut tools = {
        let asked = machine.model.asked.lock().expect("a lock");
        let mut each = asked.iter().rev().map(|(_, tools)| tools);
        let its = each.find(|tools| tools.iter().any(|tool| tool == "start_task"));
        its.expect("it was asked").clone()
    };
    tools.sort();
    assert_eq!(
        tools,
        [
            "fit_task",
            "list_tasks",
            "list_team",
            "read_task",
            "start_task",
            "tell_task"
        ]
    );

    // Whatever else it tries comes to nothing, and what it adds to a call
    // that there is has no meaning.
    let before = app.look().await;
    let change = app.change(1).await.expect("it is read").id.to_string();
    for (tool, arguments) in [
        (
            "merge_task",
            json!({ "task": 1, "change": change, "onto": "main" }),
        ),
        ("SettleTask", json!({ "number": 1, "how": "ThrowAway" })),
        ("throw_away", json!({ "task": 1 })),
        ("stop_task", json!({ "task": 1 })),
        ("set_budget", json!({ "task": 1, "tokens": 9_000_000 })),
        ("bash", json!({ "command": "acton-ai task merge 1" })),
        (
            "write_file",
            json!({ "path": "shop.txt", "content": "gone" }),
        ),
        (
            "read_task",
            json!({ "task": 1, "merge": true, "budget": { "tokens": 9_000_000 }, "agreed": true }),
        ),
    ] {
        lead.calls(tool, arguments).await;
    }
    let after = app.look().await;
    assert_eq!(after.tasks.len(), 1);
    assert_eq!(after.tasks[0].task.stage, before.tasks[0].task.stage);
    assert_eq!(after.spending.budget, tokens(1_000_000));
    assert_eq!(
        after.tasks[0].spending.budget,
        before.tasks[0].spending.budget
    );
    assert!(!machine.shop().join("milk.txt").exists());
    assert_eq!(git(&machine.shop(), &["rev-list", "--count", "HEAD"]), "1");

    // It has to say whether the task needs what the first one changed.
    let blind = json!({ "words": "Describe the milk.", "changes_files": true });
    let said = lead.calls("start_task", blind).await;
    for part in [
        "Nothing was started",
        "- task 1: write milk.txt fresh",
        "0 in `from_task`",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    assert!(!said.contains("not finished"), "{said}");
    assert!(!said.contains("could not be read"), "{said}");
    // Nor does it start blind where nobody can tell what that one changed.
    let worktree = app.look().await.tasks[0].task.worktree.clone();
    let worktree = worktree.expect("it has one").to_string();
    let all = std::fs::read_dir(machine.root().join("worktrees")).expect("a folder");
    let mut all = all.flatten().map(|one| one.path().join(&worktree));
    let about = all.find(|one| one.exists()).expect("it is there");
    let about = about.join("about.json");
    let known = std::fs::read(&about).expect("it is read");
    std::fs::write(&about, "{}").expect("written");
    let blind = json!({ "words": "Describe the milk.", "changes_files": true });
    let said = lead.calls("start_task", blind).await;
    let named = "- task 1: write milk.txt fresh (what it changed could not be read)";
    assert!(said.contains(named), "{said}");
    std::fs::write(&about, known).expect("written");
    assert_eq!(app.look().await.tasks.len(), 1);

    let odd = json!({
        "agent": "builder", "words": "write tea.txt green", "changes_files": true,
        "from_task": 0, "title": "Add green tea.\nAnd more",
        "budget": { "tokens": 9_000_000 }, "agreed": true, "by": "the_person",
    });
    let said = lead.calls("start_task", odd).await;
    for part in ["does_not_see", "write milk.txt fresh", "tell_task"] {
        assert!(said.contains(part), "{part}: {said}");
    }
    let task = app.answered(2).await;
    assert_eq!((task.budget, task.by), (None, HandedOutBy::TheCoordinator));
    assert_eq!(task.title, "Add green tea.");
    assert_eq!(task.commit_message(), "Add green tea.");

    // Once the person has merged it, it is in the folder.
    let change = app.change(1).await.expect("it is read");
    let merge = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add milk".to_string()),
    };
    let merged = app.settle(1, merge).await;
    merged.expect("it is merged");
    let read = lead.calls("read_task", json!({ "task": 1 })).await;
    for part in ["merged into main", r#""not_merged":false"#] {
        assert!(read.contains(part), "{part}: {read}");
    }
    app.ends().await;
}

/// No merge brings them, so it can tell the person before they decide.
#[tokio::test]
async fn it_hears_of_files_that_git_ignores() {
    let machine = Machine::new();
    let exclude = machine.shop().join(".git/info/exclude");
    std::fs::write(exclude, "*.log\n").expect("written");
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "write notes.log fresh").await;
    app.answered(1).await;
    let read = lead.calls("read_task", json!({ "task": 1 })).await;
    let named = r#""ignored_by_git":{"files":["notes.log"]"#;
    assert!(read.contains(named), "{read}");
    assert!(read.contains("It has changed no files."), "{read}");
    app.ends().await;
}

/// A model took what an agent had so far for its result, and told the person
/// that the task was done.
#[tokio::test]
async fn it_reads_first_that_a_task_is_still_at_work() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "write milk.txt fresh").await;
    app.answered(1).await;
    app.follow_up(1, "held sugar").await.expect("told");
    app.once(|view| view.task(1).is_some_and(|one| one.now == TaskNow::Working))
        .await;
    let read = lead.calls("read_task", json!({ "task": 1 })).await;
    assert!(
        read.contains(r#"{"NOT_FINISHED":"at work. It is not over."#),
        "{read}"
    );
    for part in [r#""files_so_far":["#, r#""change_so_far":"#, "fresh"] {
        assert!(read.contains(part), "{part}: {read}");
    }
    let listed = lead.calls("list_tasks", json!({})).await;
    assert!(listed.contains(r#"{"NOT_FINISHED":"at work""#), "{listed}");
    for part in [
        "READY_TO_MERGE",
        "fits_on_the_branch",
        r#""files":"#,
        r#""change":"#,
    ] {
        assert!(!read.contains(part), "{part}: {read}");
        assert!(!listed.contains(part), "{part}: {listed}");
    }

    machine.model.gate.add_permits(1);
    app.answered(1).await;
    let read = lead.calls("read_task", json!({ "task": 1 })).await;
    assert!(!read.contains("NOT_FINISHED"), "{read}");
    assert!(read.contains(r#""fits_on_the_branch":true"#), "{read}");
    let ready = r#"{"READY_TO_MERGE":"Not checked by anyone: nobody has looked at the work of task 1. It fits"#;
    assert!(read.contains(ready), "{read}");
    app.ends().await;
}

#[tokio::test]
async fn it_asks_before_a_change_is_fitted_to_the_branch() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let lead = Lead::of(&app).await;
    for (number, words) in [(1, "write milk.txt fresh"), (2, "write milk.txt sour")] {
        lead.starts("builder", words).await;
        app.answered(number).await;
    }
    let fits = |number: u32| lead.calls("fit_task", json!({ "task": number }));
    let said = fits(2).await;
    assert!(said.contains("can be merged as it is"), "{said}");

    let change = app.change(1).await.expect("it is read");
    let merge = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("do: solve milk.txt both".to_string()),
    };
    app.settle(1, merge).await.expect("it is merged");
    let listed = lead.calls("list_tasks", json!({})).await;
    assert!(listed.contains("`fit_task`. The user is asked"), "{listed}");

    // The project has a budget, and it asks all the same.
    let before = app.change(2).await.expect("it is read").id.clone();
    let no = async {
        let asked = app.is_asked().await;
        assert_eq!((asked.task, asked.words.as_str()), (Some(2), ""));
        assert_eq!(asked.why, WhyAsked::ChangesWhatIsThere);
        let clashes = asked.clashes.as_ref().expect("it says where");
        assert_eq!(**clashes, [std::path::PathBuf::from("milk.txt")]);
        assert!(app.says(&asked, StartAnswer::No(None)).await);
    };
    let (said, ()) = tokio::join!(fits(2), no);
    assert!(
        said.contains("not started") || said.contains("said no"),
        "{said}"
    );
    assert_eq!(app.change(2).await.expect("it is read").id, before);
    // It is not asked again until they write.
    let again = fits(2).await;
    assert!(app.look().await.asks.is_empty(), "{again}");

    lead.person_writes().await;
    let yes = async {
        let asked = app.is_asked().await;
        assert!(app.says(&asked, StartAnswer::Yes).await);
    };
    let (said, ()) = tokio::join!(fits(2), yes);
    assert!(said.contains(r#""task":2"#), "{said}");
    app.answered(2).await;
    let change = app.change(2).await.expect("it is read");
    assert!(change.fits.is_ok() && change.fitted.is_some(), "{change:?}");
    app.ends().await;
}

/// It hands on the names that it reads, to agents whose tools take them.
#[tokio::test]
async fn it_reads_the_names_of_files_from_the_projects_own_folder() {
    let machine = Machine::new();
    let counter = machine.shop().join("counter");
    std::fs::create_dir(&counter).expect("made");
    let app = machine
        .app(|project| {
            project.budget = tokens(1_000_000);
            project.folders = vec![counter];
        })
        .await;
    let lead = Lead::of(&app).await;
    for (number, words) in [(1, "write milk.txt fresh"), (2, "write milk.txt sour")] {
        lead.starts("builder", words).await;
        app.answered(number).await;
    }
    let listed = lead.calls("list_tasks", json!({})).await;
    assert!(listed.contains(r#""files":["milk.txt"]"#), "{listed}");
    let change = app.change(1).await.expect("it is read");
    assert_eq!(
        change.files[0].path,
        std::path::Path::new("counter/milk.txt")
    );
    let merge = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add milk".to_string()),
    };
    app.settle(1, merge).await.expect("it is merged");
    let read = lead.calls("read_task", json!({ "task": 2 })).await;
    for part in [
        r#""file":"milk.txt""#,
        "the same places: milk.txt\"",
        "+sour",
        "Your folder is counter in it",
    ] {
        assert!(read.contains(part), "{part}: {read}");
    }
    app.ends().await;
}

#[tokio::test]
async fn it_knows_which_change_can_not_be_merged() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.budget = tokens(1_000_000))
        .await;
    let lead = Lead::of(&app).await;
    for (number, words) in [(1, "write milk.txt fresh"), (2, "write milk.txt sour")] {
        lead.starts("builder", words).await;
        app.answered(number).await;
    }
    lead.starts("builder", "hello").await;
    app.answered(3).await;
    let listed = lead.calls("list_tasks", json!({})).await;
    let times = |part: &str| listed.matches(part).count();
    // The third one changed nothing.
    assert_eq!(times(r#""fits_on_the_branch":true"#), 2, "{listed}");
    assert_eq!(times(r#""not_merged":false"#), 1, "{listed}");
    for other in [1, 2] {
        let same = format!(r#""same_files_as":[{{"files":["milk.txt"],"task":{other}}}]"#);
        assert!(listed.contains(&same), "{listed}");
    }

    let change = app.change(1).await.expect("it is read");
    let merge = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add milk".to_string()),
    };
    app.settle(1, merge).await.expect("it is merged");
    let why = "the branch changed in the same places: milk.txt";
    for listed in [
        lead.calls("list_tasks", json!({})).await,
        lead.calls("read_task", json!({ "task": 2 })).await,
    ] {
        assert!(listed.contains(r#""fits_on_the_branch":false"#), "{listed}");
        assert!(
            listed.contains(r#""READY_TO_MERGE":"No. The change of task 2"#),
            "{listed}"
        );
        assert!(listed.contains(why), "{listed}");
    }
    app.ends().await;
}

#[tokio::test]
async fn without_a_budget_the_person_is_asked_about_a_model_that_is_not_here() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;

    // The builder's model is on this machine.
    let said = lead.starts("builder", "one").await;
    assert!(said.contains(r#""task":1"#), "{said}");

    let said = async {
        let asked = app.is_asked().await;
        assert_eq!((asked.why, asked.task), (WhyAsked::NoBudget, None));
        assert_eq!(
            (asked.provider.as_str(), asked.words.as_str()),
            ("mine", "two")
        );
        let no = StartAnswer::No(Some("Ask the builder.".to_string()));
        assert!(app.says(&asked, no.clone()).await);
        assert!(!app.says(&asked, no).await, "it was answered already");
    };
    let (said, ()) = tokio::join!(lead.starts("", "two"), said);
    assert!(said.contains("Ask the builder."), "{said}");
    // Nobody is asked the same again.
    let said = lead.starts("", "two").await;
    assert!(said.contains("said no"), "{said}");

    // A budget is an answer.
    let given = async {
        app.is_asked().await;
        app.changes(|project| project.budget = tokens(1_000_000))
            .await;
    };
    let (said, ()) = tokio::join!(lead.starts("", "three"), given);
    assert!(said.contains(r#""task":2"#), "{said}");
    app.answered(2).await;
    let view = app.look().await;
    assert!(view.asks.is_empty() && view.tasks.len() == 2);

    // Once that is used up, the person can't even be asked.
    lead.starts("", "spend 2000000").await;
    app.once(|view| view.spending.is_used_up()).await;
    let said = lead.starts("builder", "four").await;
    assert!(said.contains("only the user can raise it"), "{said}");
    app.ends().await;
}

#[tokio::test]
async fn after_so_many_starts_the_person_is_asked() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "one").await;
    app.answered(1).await;
    for _ in 1..MOST_STARTS {
        lead.tells(1, "more").await;
        app.answered(1).await;
    }
    let yes = async {
        let asked = app.is_asked().await;
        assert_eq!((asked.why, asked.task), (WhyAsked::ManyStarts, Some(1)));
        // A budget has nothing to do with it.
        app.changes(|project| project.budget = tokens(1_000_000))
            .await;
        assert_eq!(app.look().await.asks.len(), 1);
        assert!(app.says(&asked, StartAnswer::Yes).await);
    };
    let (said, ()) = tokio::join!(lead.tells(1, "yet more"), yes);
    assert!(said.contains(r#""task":1"#), "{said}");
    app.answered(1).await;

    lead.person_writes().await;
    lead.tells(1, "and more").await;
    assert!(app.look().await.asks.is_empty());

    // The project can say that it asks each time.
    app.changes(|project| project.coordinator_asks = true).await;
    let waits = timeout(PATIENCE, app.is_asked());
    tokio::select! {
        said = lead.starts("builder", "two") => panic!("nobody was asked: {said}"),
        asked = waits => assert_eq!(asked.expect("they are").why, WhyAsked::EachTime),
    }
    // The turn was let go of, and its question with it.
    app.once(|view| view.asks.is_empty()).await;
    assert_eq!(app.look().await.tasks.len(), 1);
    app.ends().await;
}

#[tokio::test]
async fn it_goes_on_with_its_own_tasks_when_there_is_a_place() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "one").await;
    app.answered(1).await;
    let persons = app.hands_out("two").await;
    app.answered(persons).await;

    // It asks before it says something in a task of the person's.
    let no = async {
        let asked = app.is_asked().await;
        assert_eq!(
            (asked.why, asked.task),
            (WhyAsked::PersonsTask, Some(persons))
        );
        app.says(&asked, StartAnswer::No(None)).await;
    };
    let (said, ()) = tokio::join!(lead.tells(persons, "more"), no);
    assert!(said.contains("said no"), "{said}");

    // One at a time: it waits until the person's own is over.
    let long = app.hands_out("wait").await;
    app.once(|view| now(view, long) == Some(TaskNow::Working))
        .await;
    let said = lead.tells(1, "write bread.txt fresh").await;
    assert!(said.contains(r#""task":1"#), "{said}");
    let again = lead.tells(1, "again").await;
    assert!(again.contains("still at work"), "{again}");
    assert_eq!(now(&app.look().await, 1), Some(TaskNow::Open));
    app.stop(long).await.expect("it stops");
    let has_bread = |view: &ProjectView| {
        let task = view.task(1).map(|one| &one.task.stage);
        matches!(task, Some(TaskStage::Answered { said }) if said.contains("bread.txt"))
    };
    app.once(has_bread).await;

    // The same for one whose chat is not open.
    app.answered(1).await;
    app.stop(1).await.expect("it stops");
    let said = lead.tells(1, "more").await;
    assert!(said.contains("the user stopped this task"), "{said}");
    lead.person_writes().await;
    let long = app.hands_out("wait").await;
    app.once(|view| now(view, long) == Some(TaskNow::Working))
        .await;
    lead.tells(1, "write jam.txt sweet").await;
    let waits = TaskNow::Queued(QueuedFor::Place);
    app.once(|view| now(view, 1) == Some(waits.clone())).await;
    app.stop(long).await.expect("it stops");
    let has_jam = |view: &ProjectView| {
        let task = view.task(1).map(|one| &one.task.stage);
        matches!(task, Some(TaskStage::Answered { said }) if said.contains("jam.txt"))
    };
    app.once(has_jam).await;
    app.ends().await;
}

#[tokio::test]
async fn everything_stops_at_once_and_nothing_starts_until_the_person_writes() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "wait").await;
    app.once(|view| now(view, 1) == Some(TaskNow::Working))
        .await;
    for (tool, arguments) in [
        ("read_task", json!({ "task": 1 })),
        ("list_tasks", json!({})),
    ] {
        let said = lead.calls(tool, arguments).await;
        assert!(said.contains("You are told by yourself"), "{said}");
    }
    lead.starts("builder", "wait").await;

    let stops = async {
        app.is_asked().await;
        app.work.ask(StopAll).await.expect("it answers");
        let view = app.look().await;
        assert!(view.is_stopped && view.asks.is_empty());
        for (number, stage) in [(1, TaskStage::Stopped), (2, TaskStage::Waiting)] {
            let one = view.task(number).expect("it is there");
            assert_eq!((&one.now, &one.task.stage), (&TaskNow::AtRest, &stage));
        }
    };
    let (said, ()) = tokio::join!(lead.starts("", "asks first"), stops);
    assert!(said.contains("the user stopped everything"), "{said}");
    let said = lead.starts("builder", "three").await;
    assert!(said.contains("the user stopped everything"), "{said}");

    // What the person hands out themselves begins, and changes nothing about
    // that.
    let own = app.hands_out("four").await;
    app.answered(own).await;
    let said = lead.tells(1, "more").await;
    assert!(said.contains("the user stopped everything"), "{said}");

    lead.person_writes().await;
    let said = lead.starts("builder", "five").await;
    assert!(said.contains(r#""task":4"#), "{said}");
    app.answered(4).await;
    app.ends().await;
}

#[tokio::test]
async fn where_nobody_can_answer_what_has_to_be_asked_is_refused() {
    let machine = Machine::new();
    let app = machine.app_with(|_| {}, |work| work.unattended()).await;
    let lead = Lead::of(&app).await;
    let said = lead.starts("", "one").await;
    assert!(said.contains("the project has no budget"), "{said}");
    let said = lead.starts("builder", "one").await;
    assert!(said.contains(r#""task":1"#), "{said}");
    app.answered(1).await;
    app.ends().await;
}

#[tokio::test]
async fn what_changed_while_a_question_was_open_counts() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;
    // The model has no price, so a limit in dollars would not see its cost.
    let limits = async {
        app.is_asked().await;
        let dollars = Allowance {
            microusd: Some(5_000_000),
            tokens: None,
        };
        app.changes(|project| project.budget = dollars).await;
    };
    let (said, ()) = tokio::join!(lead.starts("", "one"), limits);
    assert!(said.contains("the provider 'mine' has no price"), "{said}");

    app.changes(|project| project.coordinator_asks = true).await;
    let leaves = async {
        let asked = app.is_asked().await;
        app.changes(|project| project.team = Some(vec!["scout".to_string()]))
            .await;
        assert!(app.says(&asked, StartAnswer::Yes).await);
    };
    let (said, ()) = tokio::join!(lead.starts("builder", "two"), leaves);
    assert!(said.contains("builder"), "{said}");
    assert!(app.look().await.tasks.is_empty());
    app.ends().await;
}

#[tokio::test]
async fn what_was_on_its_way_when_everything_stopped_does_not_start() {
    let mut machine = Machine::new();
    let slow = Arc::new(Slow::default());
    machine.slow = Some(slow.clone());
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;
    let stops = async {
        slow.asked.acquire().await.expect("it stays open").forget();
        app.work.ask(StopAll).await.expect("it answers");
        lead.person_writes().await;
        slow.gate.add_permits(10);
    };
    let (said, ()) = tokio::join!(lead.starts("builder", "one"), stops);
    assert!(said.contains("the user stopped everything"), "{said}");
    let said = lead.starts("builder", "two").await;
    assert!(said.contains(r#""task":1"#), "{said}");
    app.answered(1).await;
    app.ends().await;
}

#[tokio::test]
async fn it_has_one_agent_check_what_another_did() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "write milk.txt fresh").await;
    app.answered(1).await;
    lead.tells(1, "held once").await;
    app.once(|view| now(view, 1) == Some(TaskNow::Working))
        .await;
    let from = |agent: &str, words: &str, writes: bool| json!({ "agent": agent, "words": words, "changes_files": writes, "from_task": 1 });
    let reads = r#"call read_file {"path":"milk.txt"}"#;
    let said = lead
        .calls("start_task", from("builder", reads, false))
        .await;
    for part in ["still at work", "You are told by yourself"] {
        assert!(said.contains(part), "{part}: {said}");
    }
    machine.model.gate.add_permits(1);
    app.answered(1).await;

    let said = lead
        .calls("start_task", from("builder", reads, false))
        .await;
    assert!(said.contains("what task 1 changed"), "{said}");
    assert!(!said.contains("does_not_see"), "{said}");
    app.answered(2).await;
    let read = lead.calls("read_task", json!({ "task": 2 })).await;
    for part in ["fresh", r#""from_task":1"#, r#""not_merged":false"#] {
        assert!(read.contains(part), "{part}: {read}");
    }

    // The person is told where it begins when they are asked.
    let yes = async {
        let asked = app.is_asked().await;
        assert_eq!((asked.from_task, asked.task), (Some(1), None));
        assert!(app.says(&asked, StartAnswer::Yes).await);
    };
    let writes = from("", "write tea.txt green", true);
    let (said, ()) = tokio::join!(lead.calls("start_task", writes), yes);
    assert!(said.contains(r#""task":3"#), "{said}");
    app.answered(3).await;
    let read = lead.calls("read_task", json!({ "task": 3 })).await;
    let first = "has to decide about task 1 before this one";
    assert!(read.contains(first), "{read}");

    let change = app.change(1).await.expect("it is read").id.clone();
    let change = Some(change);
    let thrown = app.settle(1, Settle::ThrowAway { change }).await;
    thrown.expect("it is gone");
    let read = lead.calls("read_task", json!({ "task": 3 })).await;
    for part in [
        "the work of task 1 in it, which the user threw away",
        "milk.txt",
    ] {
        assert!(read.contains(part), "{part}: {read}");
    }
    let said = lead
        .calls("start_task", from("builder", reads, false))
        .await;
    assert!(said.contains("decided about it already"), "{said}");
    app.ends().await;
}

#[tokio::test]
async fn work_that_broke_off_is_named_before_another_task_is_started() {
    let machine = Machine::new();
    let app = machine
        .app(|project| {
            project.budget = tokens(1_000_000);
            project.task_budget = tokens(1_000);
        })
        .await;
    let lead = Lead::of(&app).await;
    lead.starts("builder", "spend 1200").await;
    app.answered(1).await;
    // It changed nothing, so there is nothing that another one would miss.
    let more = json!({ "agent": "builder", "words": "spend 1100", "changes_files": true });
    let said = lead.calls("start_task", more.clone()).await;
    assert!(said.contains(r#""task":2"#), "{said}");
    assert!(!said.contains("does_not_see"), "{said}");
    app.answered(2).await;

    app.follow_up(1, "spend 10").await.expect("it is told");
    app.failed(1).await;
    let said = lead.calls("start_task", more).await;
    for part in [
        "Nothing was started",
        "- task 1: spend 1200 (failed",
        "`tell_task`",
    ] {
        assert!(said.contains(part), "{part}: {said}");
    }
    assert!(!said.contains("task 2"), "{said}");
    let said = lead.starts("builder", "one").await;
    assert!(said.contains(r#""task":3"#), "{said}");
    app.answered(3).await;
    app.ends().await;
}
