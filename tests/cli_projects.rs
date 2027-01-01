//! Projects through the built program: made, changed and removed with the
//! `project` command.
#![cfg(target_os = "linux")]
mod terminal;

use std::path::PathBuf;
use std::process::{Output, Stdio};

use serde_json::{json, Value};
use tempfile::TempDir;
use terminal::{on_a_terminal, words};

/// A home, and a folder in it to work on.
struct Place {
    home: TempDir,
    shop: PathBuf,
}

impl Place {
    fn new() -> Self {
        let home = tempfile::tempdir().expect("a temp dir");
        let shop = home.path().join("shop");
        std::fs::create_dir(&shop).expect("the folder is made");
        let config = "default_provider = \"local\"\n[providers.local]\ntype = \"ollama\"\n\
                      model = \"scripted\"\n";
        std::fs::write(shop.join("acton-ai.toml"), config).expect("config is written");
        Self { home, shop }
    }

    fn command(&self, args: &[&str]) -> tokio::process::Command {
        let home = self.home.path();
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
        command
            .current_dir(&self.shop)
            .arg("--config")
            .arg(self.shop.join("acton-ai.toml"))
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("XDG_DATA_HOME", home.join(".data"))
            .env("TERM", "xterm")
            .stdin(Stdio::null())
            .kill_on_drop(true);
        command
    }

    async fn output(&self, args: &[&str]) -> Output {
        self.command(args).output().await.expect("the program runs")
    }

    /// Runs what has to work and returns what it said on both streams.
    async fn run(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        String::from_utf8([done.stdout, done.stderr].concat()).expect("text")
    }

    /// Runs what has to be refused and returns why it was.
    async fn refused(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(!done.status.success(), "{args:?}: {done:?}");
        String::from_utf8(done.stderr).expect("text")
    }

    async fn json(&self, args: &[&str]) -> Value {
        let done = self.output(&[&["--json"], args].concat()).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        serde_json::from_slice(&done.stdout).expect("JSON")
    }

    fn file(&self, key: &str) -> PathBuf {
        let file = format!(".agents/projects/{key}.md");
        self.home.path().join(file)
    }
}

const SHOP: &[&str] = &[
    "project",
    "new",
    "Tea shop 1.0",
    "--goal",
    "Sell black tea.",
    "--team",
    "builder, reviewer",
    "--providers",
    "local,gone",
    "--budget-usd",
    "20",
    "--task-budget-usd",
    "$2.50",
    "--instructions",
    "One change at a time.",
];

#[tokio::test]
async fn a_project_is_made_changed_and_removed() {
    let place = Place::new();
    let none = place.run(&["project", "list"]).await;
    assert!(none.contains("You have no projects."), "{none}");

    let made = place.run(SHOP).await;
    let saved = "Saved tea-shop-1-0 in ~/.agents/projects/tea-shop-1-0.md.";
    assert!(
        made.contains(saved) && made.contains("It is about ~/shop."),
        "{made}"
    );
    assert!(made.contains("Not one of your providers: gone"), "{made}");
    let shown = place.json(&["project", "show", "tea-shop-1-0"]).await;
    let shop = dunce::canonicalize(&place.shop).expect("it is there");
    assert_eq!(shown["folders"], json!([shop]));
    assert_eq!(shown["team"], json!(["builder", "reviewer"]));
    assert_eq!(
        (&shown["budget_usd"], &shown["task_budget_usd"]),
        (&json!(20.0), &json!(2.5))
    );

    // By its name too. Only what is given is changed, and what a person
    // wrote around it stays.
    let file = place.file("tea-shop-1-0");
    let text = std::fs::read_to_string(&file).expect("it is there");
    let text = text.replace("budget_usd: 20", "budget_usd: 20 # for January");
    std::fs::write(&file, &text).expect("it is written");
    let edit = [
        "project",
        "edit",
        "Tea shop 1.0",
        "--task-budget-tokens",
        "5000",
        "--every-provider",
        "--rename",
        "Tea shop 2.0",
    ];
    place.run(&edit).await;
    let now = std::fs::read_to_string(&file).expect("it keeps its file");
    assert!(now.contains("budget_usd: 20 # for January\n"), "{now}");
    assert!(
        now.contains("name: Tea shop 2.0\n") && !now.contains("providers"),
        "{now}"
    );
    let list = place.run(&["project", "list"]).await;
    assert!(
        list.contains("tea-shop-1-0  Tea shop 2.0")
            && list.contains("~/shop · builder, reviewer · at most $20.00"),
        "{list}"
    );
    let every = [
        "project",
        "edit",
        "tea-shop-1-0",
        "--no-budget",
        "--no-task-budget",
        "--every-agent",
        "--no-goal",
        "--worktrees",
        "false",
    ];
    place.run(&every).await;
    let shown = place.json(&["project", "show", "tea-shop-1-0"]).await;
    for gone in [
        "budget_usd",
        "task_budget_usd",
        "task_budget_tokens",
        "team",
        "goal",
    ] {
        assert_eq!(shown[gone], Value::Null, "{gone}");
    }
    assert_eq!(shown["worktrees"], json!(false));

    let leads = ["--coordinator", "reviewer", "--coordinator-asks", "true"];
    let edit = ["project", "edit", "tea-shop-1-0"];
    place.run(&[&edit[..], &leads[..]].concat()).await;
    let shown = place.json(&["project", "show", "tea-shop-1-0"]).await;
    assert_eq!(shown["coordinator"], "reviewer");
    assert_eq!(shown["coordinator_asks"], json!(true));
    place
        .run(&[&edit[..], &["--no-coordinator"][..]].concat())
        .await;
    let shown = place.json(&["project", "show", "tea-shop-1-0"]).await;
    assert_eq!(shown["coordinator"], Value::Null);

    let kept = place.refused(&["project", "remove", "tea-shop-1-0"]).await;
    assert!(kept.contains("--force") && file.exists(), "{kept}");
    place
        .run(&["project", "remove", "tea-shop-1-0", "--force"])
        .await;
    assert!(!file.exists() && place.shop.exists());
}

#[tokio::test]
async fn what_is_no_project_is_refused_and_says_why() {
    let place = Place::new();
    for (args, why) in [
        (
            &["project", "show", "gone"][..],
            "there is no project 'gone'",
        ),
        (
            &["project", "new", "Tea", "--budget-usd", "0"],
            "above zero",
        ),
        (
            &["project", "new", "Tea", "--budget-usd", "0.0000001"],
            "budget_usd",
        ),
        (
            &["project", "new", "Tea", "--budget-tokens", "0"],
            "budget_tokens",
        ),
        (
            &["project", "new", "Tea", "--task-budget-tokens", "0"],
            "task_budget_tokens",
        ),
        (
            &["project", "new", "Tea", "--at-once", "17"],
            "tasks_at_once",
        ),
        (&["--provider", "local", "project", "list"], "--providers"),
        (&["project", "edit", "gone"], "there is no project 'gone'"),
    ] {
        let said = place.refused(args).await;
        assert!(said.contains(why), "{args:?}: {said}");
    }
    assert!(!place.file("tea").exists());

    // Two of one name are told apart by their files.
    place.run(&["project", "new", "Tea"]).await;
    place.run(&["project", "new", "Tea"]).await;
    place
        .run(&["project", "edit", "tea", "--rename", "Coffee"])
        .await;
    place
        .run(&["project", "edit", "tea-2", "--rename", "Coffee"])
        .await;
    let several = place.refused(&["project", "show", "Coffee"]).await;
    assert!(
        several.contains("Say one of") && several.contains("tea-2"),
        "{several}"
    );
    place.run(&["project", "show", "tea-2"]).await;
}

#[tokio::test]
async fn a_project_has_the_folders_it_is_given() {
    let place = Place::new();
    let root = dunce::canonicalize(place.home.path()).expect("it is there");
    let within = place.shop.join("tills");
    for folder in [&within, &root.join("client")] {
        std::fs::create_dir(folder).expect("the folder is made");
    }
    let two = "project new Shop --folder . --folder ../client";
    let made = place.run(&two.split(' ').collect::<Vec<_>>()).await;
    assert!(made.contains("It is about ~/shop, ~/client."), "{made}");
    let shown = place.json(&["project", "show", "shop"]).await;
    let both = json!([root.join("shop"), root.join("client")]);
    assert_eq!(shown["folders"], both);

    // One that lies in another would be changed by the tasks of both.
    let nested = "project edit shop --folder . --folder tills";
    let nested = place.refused(&nested.split(' ').collect::<Vec<_>>()).await;
    assert!(nested.contains("shop/tills lies in"), "{nested}");
    let shown = place.json(&["project", "show", "shop"]).await;
    assert_eq!(shown["folders"], both, "nothing is saved");

    // Those that are given take the place of all there were.
    let edit = ["project", "edit", "shop", "--folder", "../client"];
    place.run(&edit).await;
    let shown = place.json(&["project", "show", "shop"]).await;
    assert_eq!(shown["folders"], json!([root.join("client")]));

    // What a person wrote in the file is said too.
    let file = place.file("shop");
    let text = std::fs::read_to_string(&file).expect("it is there");
    let was = root.join("client").display().to_string();
    let text = text.replace(&was, "~/shop, ~/shop/tills, ~/gone");
    std::fs::write(&file, text).expect("it is written");
    let shown = place.run(&["project", "show", "shop"]).await;
    assert!(
        shown.contains("There is no folder ~/gone on this machine.")
            && shown.contains("No task begins in a folder of it:"),
        "{shown}"
    );
}

#[tokio::test]
async fn a_broken_project_is_put_right_in_the_persons_editor() {
    let place = Place::new();
    place.run(&["project", "new", "Tea"]).await;
    let file = place.file("tea");
    let text = std::fs::read_to_string(&file).expect("it is there");
    let broken = text.replace("name: Tea", "name: Tea\nbudget_usd: much");
    std::fs::write(&file, broken).expect("it is written");
    let list = place.run(&["project", "list"]).await;
    assert!(
        list.contains("Not used: ~/.agents/projects/tea.md:") && list.contains("budget_usd"),
        "{list}"
    );
    let shown = place.refused(&["project", "show", "tea"]).await;
    assert!(shown.contains("is not used:"), "{shown}");
    let nobody = place.refused(&["project", "edit", "tea"]).await;
    assert!(nobody.contains("VISUAL or EDITOR"), "{nobody}");

    let mut edits = place.command(&["project", "edit", "tea"]);
    edits.env("EDITOR", "sed -i s/much/5/");
    let said = words(&on_a_terminal(edits, &[]).await);
    assert!(said.contains("Saved tea in"), "{said}");
    let now = place.json(&["project", "show", "tea"]).await;
    assert_eq!(now["budget_usd"], json!(5.0));
}
