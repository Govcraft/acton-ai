//! A project with several folders: a task changes one of them, and reads the
//! others.

#[path = "project_tasks/shop.rs"]
mod shop;

use std::path::{Path, PathBuf};

use acton_ai::approval::desk::Answer;
use acton_ai::prelude::*;
use acton_ai::projects::work::coordinator::{CoordinatorTools, OpenCoordinator};
use acton_ai::projects::work::{
    ProjectView, Settle, Task, TaskError, TaskNow, TaskRuns, TaskStage,
};
use acton_ai::projects::{
    FolderTrouble, ProjectChangeError, ProjectFile, SaveProject, SaveProjectTo,
};
use acton_ai::session::asked::AnswerCall;
use acton_ai::worktrees::MergeAs;
use serde_json::json;
use shop::*;

/// The shop, and the repository of its client beside it.
fn machine() -> (Machine, PathBuf) {
    let machine = Machine::new();
    let client = machine.root().join("client");
    std::fs::create_dir(&client).expect("made");
    std::fs::write(client.join("page.txt"), "a page\n").expect("written");
    first_commit(&client);
    (machine, client)
}

fn said(task: &Task) -> &str {
    match &task.stage {
        TaskStage::Answered { said } => said,
        other => panic!("it did not answer: {other:?}"),
    }
}

fn troubles(view: &ProjectView) -> Vec<Option<FolderTrouble>> {
    let folders = view.folders.iter();
    folders.map(|folder| folder.trouble.clone()).collect()
}

impl Machine {
    /// What the last request came with before the chat.
    fn last_system(&self) -> String {
        let asked = self.model.asked.lock().expect("a lock");
        asked.last().expect("it was asked").0.clone()
    }
}

#[tokio::test]
async fn a_task_changes_its_own_folder_and_reads_the_others() {
    let (machine, client) = machine();
    let (shop, gone) = (machine.shop(), machine.root().join("gone"));
    let folders = vec![shop.clone(), client.clone(), gone.clone()];
    let app = machine.app(|project| project.folders = folders).await;
    let view = app.look().await;
    assert_eq!(troubles(&view), [None, None, Some(FolderTrouble::Missing)]);

    let one = app.hand_out_in(Path::new("client"), "write new.txt fresh");
    let one = app.answered(one.await.expect("handed out").number).await;
    assert_eq!(one.folder, client);
    let change = app.change(1).await.expect("it is read");
    let how = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Commit("Add a file".to_string()),
    };
    app.settle(1, how).await.expect("merged");
    assert!(client.join("new.txt").exists() && !shop.join("new.txt").exists());
    assert_eq!(git(&client, &["log", "-1", "--format=%s"]), "Add a file");
    assert_eq!(git(&shop, &["log", "-1", "--format=%s"]), "first");

    let system = machine.last_system();
    let (own, others) = system.split_once("The others").expect("it is told");
    assert!(own.contains(&format!("a copy of {}:", client.display())));
    assert!(others.contains(&format!("- {}\n", shop.display())));
    assert!(!others.contains(&gone.display().to_string()), "{others}");

    let file = shop.join("shop.txt");
    let read = format!("call read_file {}", json!({ "path": file }));
    let two = app.hand_out_in(&client, &read).await.expect("handed out");
    assert!(said(&app.answered(two.number).await).contains("tea"));

    // Also with the person's yes, it changes nothing in another folder.
    let write = json!({ "path": file, "content": "gone" });
    let write = format!("call write_file {write}");
    let three = app.hand_out_in(&client, &write);
    let three = three.await.expect("handed out").number;
    let asks = |view: &ProjectView| {
        let now = view.task(three).map(|one| &one.now);
        now == Some(&TaskNow::Asks(1))
    };
    app.once(asks).await;
    let runs = app.open(three).await.expect("it is open");
    let ticket = runs.session.view().asked_calls[0].ticket;
    let chat = runs.session.running().await.expect("it runs");
    let yes = AnswerCall::new(ticket, Answer::Yes);
    assert!(chat.ask(yes).await.expect("it answers").taken);
    let refused = app.answered(three).await;
    assert!(said(&refused).contains(" outside "), "{refused:?}");
    assert_eq!(std::fs::read_to_string(&file).expect("there"), "tea\n");

    // The first, where nobody says which.
    let four = app.hand_out(None, "hello").await.expect("handed out");
    assert_eq!(four.folder, shop);
    app.ends().await;
}

#[tokio::test]
async fn a_folder_that_can_not_be_used_stops_nothing_but_its_own_tasks() {
    let (machine, client) = machine();
    let shop = machine.shop();
    let inner = shop.join("inner");
    std::fs::create_dir(&inner).expect("made");
    // Somebody wrote it by hand.
    let projects = machine.root().join("projects");
    std::fs::create_dir(&projects).expect("made");
    let folders: Vec<_> = [&shop, &inner, &client]
        .map(|folder| json!(folder).to_string())
        .into();
    let text = format!("---\nname: Shop\nfolders: [{}]\n---\n", folders.join(", "));
    std::fs::write(projects.join("shop.md"), &text).expect("written");
    let app = machine.app(|_| {}).await;
    let within = Some(FolderTrouble::Within(shop.clone()));
    assert_eq!(troubles(&app.look().await), [None, within, None]);
    let refused = app.hand_out_in(&inner, "hello").await;
    let Err(TaskError::FolderUnusable(why)) = refused else {
        panic!("it was handed out: {refused:?}");
    };
    assert!(why.to_string().contains("lies in"), "{why}");
    let elsewhere = machine.root().join("elsewhere");
    let no = app.hand_out_in(&elsewhere, "hello").await;
    let folder = elsewhere;
    assert_eq!(no.err(), Some(TaskError::NotItsFolder { folder }));

    let one = app.hand_out_in(&client, "write new.txt fresh").await;
    let one = one.expect("handed out").number;
    app.answered(one).await;
    app.stop(one).await.expect("stopped");
    let away = machine.root().join("away");
    std::fs::rename(&client, &away).expect("moved");
    let opened = app.open(one).await.map(|_| ());
    let Err(TaskError::FolderUnusable(why)) = opened else {
        panic!("it was opened: {opened:?}");
    };
    assert!(why.to_string().contains(&*client.to_string_lossy()));
    assert!(troubles(&app.look().await)[2].is_some());
    let two = app.hand_out(None, "hello").await.expect("handed out");
    app.answered(two.number).await;

    std::fs::rename(&away, &client).expect("moved");
    app.open(one).await.expect("it is open again");

    // Saving it is refused, whoever writes it.
    let mut project = ProjectFile::new("Other");
    project.folders = vec![inner.clone(), shop.clone()];
    let text = project.to_text().expect("written");
    let to = SaveProjectTo::New;
    let saved = app.projects.ask(SaveProject { to, text }).await;
    let not = saved.expect("it answers").result.expect_err("they overlap");
    let ProjectChangeError::Overlap(why) = not else {
        panic!("{not:?}");
    };
    assert_eq!((why.folder, why.why), (shop, FolderTrouble::Around(inner)));
    app.ends().await;
}

#[tokio::test]
async fn a_folder_that_is_taken_out_keeps_its_tasks() {
    let (machine, client) = machine();
    let (shop, own) = (machine.shop(), client.clone());
    let app = machine
        .app(|project| project.folders = vec![shop, own])
        .await;
    let one = app.hand_out_in(&client, "write new.txt fresh").await;
    let one = one.expect("handed out").number;
    app.answered(one).await;
    app.stop(one).await.expect("stopped");
    app.changes(|project| project.folders.truncate(1)).await;

    let no = app.hand_out_in(&client, "hello").await;
    let folder = client.clone();
    assert_eq!(no.err(), Some(TaskError::NotItsFolder { folder }));
    let view = app.look().await;
    assert!(view.folder(Some(&client)).is_none() && view.task(one).is_some());
    app.follow_up(one, "write more.txt words")
        .await
        .expect("it goes on");
    let both = |view: &ProjectView| {
        let stage = view.task(one).map(|one| &one.task.stage);
        matches!(stage, Some(TaskStage::Answered { .. }))
    };
    app.once(both).await;
    let change = app.change(one).await.expect("it is read");
    let how = Settle::Merge {
        change: change.id.clone(),
        onto: "main".to_string(),
        how: MergeAs::Edits,
    };
    app.settle(one, how).await.expect("merged");
    assert!(client.join("new.txt").exists());
    app.ends().await;
}

/// Somebody can write a folder around the one that a task works in before it.
/// The task doesn't go on then, and what it did is still the person's.
#[tokio::test]
async fn a_task_whose_folder_overlaps_later_can_still_be_settled() {
    let (machine, client) = machine();
    let around = machine.root().join("all");
    let page = around.join("page");
    std::fs::create_dir(&around).expect("made");
    std::fs::rename(&client, &page).expect("moved");
    let folders = vec![machine.shop(), page.clone()];
    let app = machine.app(|project| project.folders = folders).await;
    for number in 1..=3 {
        let one = app.hand_out_in(&page, "write new.txt fresh").await;
        assert_eq!(one.expect("handed out").number, number);
        app.answered(number).await;
        app.stop(number).await.expect("stopped");
    }
    app.ends().await;

    let file = machine.root().join("projects/shop.md");
    let folders: Vec<_> = [&machine.shop(), &around, &page]
        .map(|folder| json!(folder).to_string())
        .into();
    let text = format!("---\nname: Shop\nfolders: [{}]\n---\n", folders.join(", "));
    std::fs::write(&file, text).expect("written");
    let app = machine.app(|_| {}).await;
    let within = Some(FolderTrouble::Within(around.clone()));
    assert_eq!(troubles(&app.look().await), [None, None, within]);

    let opened = app.open(1).await.map(|_| ());
    let why = opened.expect_err("it doesn't go on").to_string();
    for folder in [&around, &page] {
        assert!(why.contains(&*folder.to_string_lossy()), "{why}");
    }
    let change = async |number| app.change(number).await.expect("it is read").id.clone();
    let merge = Settle::Merge {
        change: change(1).await,
        onto: "main".to_string(),
        how: MergeAs::Edits,
    };
    app.settle(1, merge).await.expect("merged");
    assert!(page.join("new.txt").exists());
    let keep = Settle::KeepAsBranch {
        change: change(2).await,
        branch: "fresh".to_string(),
        message: "Keep it".to_string(),
    };
    app.settle(2, keep).await.expect("kept");
    let throw = Settle::ThrowAway {
        change: Some(change(3).await),
    };
    app.settle(3, throw).await.expect("thrown away");
    app.ends().await;
}

impl App {
    async fn coordinator(&self) -> TaskRuns {
        let opened = self.work.ask(OpenCoordinator { agreed: false }).await;
        opened.expect("it answers").result.expect("it is open")
    }
}

#[tokio::test]
async fn the_coordinator_says_which_folder_and_the_person_sees_it() {
    let (machine, client) = machine();
    let (shop, own) = (machine.shop(), client.clone());
    let app = machine
        .app(|project| project.folders = vec![shop, own])
        .await;
    let tools = CoordinatorTools::start(&app.config, &app.work).await;
    let chat = tools.install(app.ai.conversation()).expect("free names");
    let chat = chat.build().await;
    let team = chat.send("call list_team {}").await.expect("it answers");
    assert!(team.text.contains(r#""folders":[{"folder":"#), "{team:?}");

    let start = |folder: &Path| {
        let words = json!({ "words": "hello", "changes_files": false, "folder": folder });
        chat.send(format!("call start_task {words}"))
    };
    let no = start(&machine.root()).await.expect("it answers");
    assert!(no.text.contains("is no folder of this project"), "{no:?}");
    // It has no budget, so the person is asked.
    let (_, ()) = tokio::join!(start(&client), async {
        let view = app.once(|view| view.asks.len() == 1).await;
        assert_eq!(view.asks[0].folder, client);
        app.changes(|project| project.budget = tokens(1_000_000))
            .await;
    });
    assert_eq!(app.answered(1).await.folder, client);
    let tasks = chat.send("call list_tasks {}").await.expect("it answers");
    let named = format!(r#""folder":{}"#, json!(client));
    assert!(tasks.text.contains(&named), "{tasks:?}");
    app.ends().await;
}

#[tokio::test]
async fn the_coordinator_looks_from_the_first_folder_and_stays_the_same() {
    let (machine, client) = machine();
    let (shop, own) = (machine.shop(), client.clone());
    let app = machine
        .app(|project| project.folders = vec![shop, own])
        .await;
    let runs = app.coordinator().await;
    assert_eq!(runs.folder, machine.shop());
    let first = runs.conversation.id().clone();
    let said = runs.conversation.send("hello").await;
    said.expect("it answers");
    let system = machine.last_system();
    let both = format!("- {}\n- {}\n", machine.shop().display(), client.display());
    assert!(system.contains(&both), "{system}");
    app.ends().await;

    let app = machine.app(|_| {}).await;
    app.changes(|project| project.folders.reverse()).await;
    let runs = app.coordinator().await;
    assert_eq!(runs.folder, client);
    assert_eq!(runs.conversation.id(), &first);
    let file = json!({ "path": machine.shop().join("shop.txt") });
    let read = runs.conversation.send(format!("call read_file {file}"));
    assert!(read.await.expect("it answers").text.contains("tea"));
    app.ends().await;
}
