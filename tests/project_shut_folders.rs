//! A project can name a folder that holds what no model may see: the sign-in,
//! or files that the application keeps for itself.

#[path = "project_tasks/shop.rs"]
mod shop;

use std::path::{Path, PathBuf};

use acton_ai::projects::work::coordinator::CoordinatorTools;
use acton_ai::projects::work::TaskStage;
use acton_ai::projects::{FolderTrouble, ProjectFile};
use serde_json::{json, Value};
use shop::*;

const SECRET: &str = "sesame-4711";

struct Shut {
    machine: Machine,
    /// Holds the sign-in.
    sign_in: PathBuf,
    /// The application's own.
    own: PathBuf,
}

impl Shut {
    fn new() -> Self {
        let machine = Machine::new();
        let client = machine.root().join("client");
        let (sign_in, own) = (client.join("account"), machine.root().join("app"));
        for folder in [&sign_in, &own.join("notes")] {
            std::fs::create_dir_all(folder).expect("made");
            std::fs::write(folder.join("kept.json"), SECRET).expect("written");
        }
        std::fs::write(client.join("page.txt"), "a page\n").expect("written");
        first_commit(&client);
        Self {
            machine,
            sign_in,
            own,
        }
    }

    /// The program, which says what nobody gets to see.
    async fn app(&self) -> App {
        let (sign_in, own) = (self.sign_in.clone(), self.own.clone());
        let change = |project: &mut ProjectFile| project.budget = tokens(1_000_000);
        self.machine
            .app_with(change, move |config| {
                config.starting(move |start| start.sign_in(&sign_in).own_files(&own))
            })
            .await
    }
}

/// What looks at `file` in `second`, or for it.
fn looks(second: &Path, file: &Path) -> Vec<(&'static str, Value)> {
    let folder = file.parent().expect("it is in one");
    let inside = file.strip_prefix(second).expect("it is in there");
    vec![
        ("read_file", json!({ "path": file })),
        ("read_file", json!({ "path": inside })),
        ("list_directory", json!({ "path": folder })),
        ("list_directory", json!({ "path": "." })),
        ("grep", json!({ "pattern": "sesame", "path": folder })),
        ("grep", json!({ "pattern": "sesame", "path": second })),
        ("grep", json!({ "pattern": "sesame" })),
        ("glob", json!({ "pattern": "**/kept.json", "path": second })),
        ("glob", json!({ "pattern": "**/kept.json" })),
    ]
}

impl App {
    /// What a task in `folder` is told by a tool.
    async fn told(&self, folder: &Path, (tool, arguments): &(&str, Value)) -> String {
        let words = format!("call {tool} {arguments}");
        let task = self.hand_out_in(folder, &words).await.expect("handed out");
        let TaskStage::Answered { said } = self.answered(task.number).await.stage else {
            panic!("it answers");
        };
        self.stop(task.number).await.expect("it is stopped");
        said
    }
}

#[tokio::test]
async fn no_task_sees_what_is_kept_apart() {
    let shut = Shut::new();
    let (shop, client) = (shut.machine.shop(), shut.machine.root().join("client"));
    let notes = shut.own.join("notes");
    let app = shut.app().await;
    for (second, holds) in [
        (&client, &shut.sign_in),
        (&shut.sign_in, &shut.sign_in),
        (&shut.own, &notes),
        (&notes, &notes),
    ] {
        let folders = vec![shop.clone(), second.clone()];
        app.changes(|project| project.folders = folders).await;
        let view = app.look().await;
        // One that only has such a folder in it is used, without that.
        let is_used = second == &client;
        let trouble = (!is_used).then_some(FolderTrouble::KeptApart);
        assert_eq!(view.folders[1].trouble, trouble, "{second:?}");
        for look in looks(second, &holds.join("kept.json")) {
            let mut told = vec![app.told(&shop, &look).await];
            if is_used {
                told.push(app.told(second, &look).await);
            }
            for said in told {
                let is_seen = said.contains(SECRET) || said.contains(r#""count":1"#);
                assert!(!is_seen, "{look:?} with {second:?}: {said}");
            }
        }
    }
    app.ends().await;
}

#[tokio::test]
async fn the_coordinator_starts_nothing_where_something_is_kept_apart() {
    let shut = Shut::new();
    let app = shut.app().await;
    let folders = vec![shut.machine.shop(), shut.sign_in.clone(), shut.own.clone()];
    app.changes(|project| project.folders = folders).await;
    let tools = CoordinatorTools::start(&app.config, &app.work).await;
    let chat = tools.install(app.ai.conversation()).expect("free names");
    let chat = chat.build().await;
    for folder in [&shut.sign_in, &shut.own] {
        for writes in [false, true] {
            let start = json!({ "words": "hello", "changes_files": writes, "folder": folder });
            let said = chat.send(format!("call start_task {start}")).await;
            let said = said.expect("it answers").text;
            assert!(said.contains("keeps for itself"), "{said}");
        }
    }
    assert!(app.look().await.tasks.is_empty());
    app.ends().await;
}
