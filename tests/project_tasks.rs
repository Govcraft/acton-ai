//! Tasks of a project that a person hands to agents: on real repositories,
//! with a model that does what it is told in one line.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use acton_ai::accounting::Allowance;
use acton_ai::agents::{AgentFile, AgentFolders, AgentKeeper, SaveAgent, SaveAgentTo};
use acton_ai::agreements::Agreements;
use acton_ai::approval::desk::Answer;
use acton_ai::config::conversation::ConversationChoice;
use acton_ai::config::{
    ActonAIConfig, Caller, ChangeSettings, SandboxFileConfig, SettingChange, SettingsOutcome,
};
use acton_ai::instructions::{AnswerAbout, InstructionFilesConfig};
use acton_ai::memory::{DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::prelude::*;
use acton_ai::projects::work::{
    FollowUp, HandOut, LeaveProject, LookAtTask, LookAtTasks, OpenTask, ProjectView, ProjectWork,
    QueuedFor, RenameTask, SetTaskBudget, Settle, SettleTask, StartTask, StopTask, Task, TaskError,
    TaskNow, TaskRuns, TaskStage, WatchTasks, WorkConfig,
};
use acton_ai::projects::{LookAtProjects, ProjectFile, ProjectKeeper, SaveProject, SaveProjectTo};
use acton_ai::session::asked::AnswerCall;
use acton_ai::session::choices::ChooseForConversation;
use acton_ai::worktrees::{Change, MergeAs, WorktreeError};
use serde_json::json;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// Does what the last thing it was told says: `write FILE TEXT`,
/// `run COMMAND`, `spend TOKENS`, `wait`, or anything to say yes to.
#[derive(Debug, Default)]
struct Model {
    /// The system prompt and the tools of each request.
    asked: Mutex<Vec<(String, Vec<String>)>>,
}

#[async_trait]
impl LLMClient for Model {
    async fn send_request(
        &self,
        request: ClientRequest<'_>,
    ) -> Result<LLMClientResponse, LLMError> {
        let messages = request.messages;
        let system = messages
            .iter()
            .filter(|message| message.role == MessageRole::System);
        let system: String = system.map(Message::text).collect();
        let tools = request.tools.unwrap_or_default().iter();
        let tools = tools.map(|tool| tool.name.clone()).collect();
        self.asked.lock().expect("a lock").push((system, tools));

        let told = messages
            .iter()
            .rposition(|message| message.role == MessageRole::User);
        let told = told.expect("it is told something");
        let text = messages[told].text();
        let words = text.lines().last().unwrap_or_default().trim();
        let mut came = messages[told..].iter();
        let came = came.rfind(|message| message.role == MessageRole::Tool);
        let calls = |name: &str, arguments| {
            let call = ToolCall {
                id: "call_1".to_string(),
                name: name.to_string(),
                arguments,
            };
            LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![call])
        };
        if let Some(came) = came {
            let said = format!("It said: {}", came.text());
            return Ok(LLMClientResponse::new(said, StopReason::EndTurn));
        }
        let mut parts = words.splitn(3, ' ');
        Ok(match (parts.next(), parts.next(), parts.next()) {
            (Some("spend"), Some(tokens), _) => {
                let output_tokens = tokens.parse().expect("a number");
                let usage = Usage {
                    output_tokens,
                    ..Usage::default()
                };
                LLMClientResponse::new(format!("Done: {words}"), StopReason::EndTurn)
                    .with_usage(usage)
            }
            (Some("wait"), ..) => std::future::pending().await,
            (Some("write"), Some(path), Some(content)) => {
                calls("write_file", json!({ "path": path, "content": content }))
            }
            (Some("run"), ..) => calls("bash", json!({ "command": &words[4..] })),
            _ => LLMClientResponse::new(format!("Done: {words}"), StopReason::EndTurn),
        })
    }

    fn provider_name(&self) -> &'static str {
        "scripted"
    }
}

/// What a person has on their machine, whichever program runs.
struct Machine {
    dir: tempfile::TempDir,
    model: Arc<Model>,
}

/// A program of theirs, with the project open.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    projects: ActorHandle,
    work: ActorHandle,
}

fn git(at: &Path, arguments: &[&str]) -> String {
    let ran = Command::new("git")
        .current_dir(at)
        .args(["-c", "user.name=A Person"])
        .args(["-c", "user.email=person@example.invalid"])
        .args(arguments)
        .output()
        .expect("git runs");
    assert!(ran.status.success(), "{arguments:?}: {ran:?}");
    String::from_utf8_lossy(&ran.stdout).trim().to_string()
}

impl Machine {
    /// With a repository of one commit in `shop`.
    fn new() -> Self {
        let this = Self::without_git();
        let shop = this.shop();
        git(&shop, &["init", "--quiet", "--initial-branch=main"]);
        git(&shop, &["config", "user.name", "A Person"]);
        git(&shop, &["config", "user.email", "person@example.invalid"]);
        git(&shop, &["config", "core.autocrlf", "false"]);
        git(&shop, &["add", "."]);
        git(&shop, &["commit", "--quiet", "-m", "first"]);
        this
    }

    fn without_git() -> Self {
        let this = Self {
            dir: tempfile::tempdir().expect("a folder"),
            model: Arc::default(),
        };
        std::fs::create_dir(this.shop()).expect("made");
        std::fs::write(this.shop().join("shop.txt"), "tea\n").expect("written");
        this
    }

    fn root(&self) -> PathBuf {
        dunce::canonicalize(self.dir.path()).expect("it is there")
    }

    fn shop(&self) -> PathBuf {
        self.root().join("shop")
    }

    async fn app(&self, change: impl FnOnce(&mut ProjectFile)) -> App {
        let root = self.root();
        let adds = {
            let model = Arc::clone(&self.model);
            move |builder: ActonAIBuilder| {
                // Nothing is sent there: the client answers.
                let mine = ProviderConfig::custom("scripted-model");
                let mine = mine.with_base_url("http://203.0.113.1:1");
                let near = ProviderConfig::custom("near-model");
                let near = near.with_base_url("http://127.0.0.1:1");
                builder
                    .provider_client("mine", mine, model.clone())
                    .provider_client("near", near, model.clone())
            }
        };
        let ai = adds(ActonAI::builder().app_name("project-tasks")).default_provider("mine");
        let ai = ai.launch().await.expect("it launches");
        let mut runtime = ai.runtime().clone();
        let store = MemoryStore::spawn(&mut runtime).await;
        let config = PersistenceConfig::new(root.join("sessions.db").to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");

        let folders = AgentFolders::new(root.join("agreed.jsonl")).with_own_in(root.join("agents"));
        let agents = AgentKeeper::spawn(&mut runtime, folders).await;
        let projects =
            ProjectKeeper::spawn(&mut runtime, root.join("projects"), root.join("tasks")).await;
        let looked = projects.ask(LookAtProjects).await.expect("it answers").now;
        let project = match looked.get("shop") {
            Some(project) => project.clone(),
            None => {
                let mut project = ProjectFile::new("Shop");
                project.goal = Some("Sell tea.".to_string());
                project.folders = vec![self.shop()];
                project.instructions = "Be kind to customers.".to_string();
                change(&mut project);
                let text = project.to_text().expect("it can be written");
                let to = SaveProjectTo::New;
                let saved = projects.ask(SaveProject { to, text }).await;
                saved.expect("it answers").result.expect("it is saved")
            }
        };
        for (name, provider) in [("builder", "near"), ("scout", "nobody")] {
            let mut agent = AgentFile::new(name, "Builds things");
            agent.provider = Some(provider.to_string());
            agent.instructions = format!("You are the {name}.");
            let text = agent.to_text().expect("it can be written");
            let to = SaveAgentTo::New(acton_ai::agents::AgentSource::Own);
            // The first program made them.
            let _ = agents.ask(SaveAgent { to, text }).await;
        }
        let config = ActonAIConfig {
            sandbox: Some(SandboxFileConfig {
                enabled: Some(false),
                ..SandboxFileConfig::default()
            }),
            ..ActonAIConfig::default()
        };
        let (tasks, worktrees) = (root.join("tasks"), root.join("worktrees"));
        let config = WorkConfig::new(&ai, config, &store, &agents, tasks, worktrees);
        let answers = Agreements::spawn(&mut runtime, root.join("agreed.jsonl")).await;
        let config = config.instructions(InstructionFilesConfig::new(answers));
        let work = ProjectWork::start(&config.adding(adds), &project).await;
        App {
            ai,
            store,
            projects,
            work,
        }
    }
}

impl App {
    async fn hand_out(&self, agent: Option<&str>, words: &str) -> Result<Task, TaskError> {
        let asked = HandOut {
            agent: agent.map(str::to_string),
            words: words.to_string(),
            writes: true,
            budget: None,
        };
        self.work.ask(asked).await.expect("it answers").result
    }

    /// The view, once it is as `wanted`.
    async fn once(&self, wanted: impl Fn(&ProjectView) -> bool) -> ProjectView {
        let mut view = self.work.ask(WatchTasks).await.expect("it answers").view;
        let seen = timeout(PATIENCE, view.wait_for(|view| wanted(view))).await;
        let seen = seen.map(|seen| seen.expect("the project is open").clone());
        seen.unwrap_or_else(|_| panic!("it did not come to that: {:#?}", view.borrow().tasks))
    }

    /// The task, once its agent has answered.
    async fn answered(&self, number: u32) -> Task {
        let is_answered = |view: &ProjectView| {
            let task = view.task(number);
            task.is_some_and(|one| {
                matches!(one.task.stage, TaskStage::Answered { .. }) && one.now == TaskNow::Open
            })
        };
        let view = self.once(is_answered).await;
        view.task(number)
            .expect("it is there")
            .task
            .as_ref()
            .clone()
    }

    async fn change(&self, number: u32) -> Result<Arc<Change>, TaskError> {
        let looked = self.work.ask(LookAtTask { number }).await;
        looked.expect("it answers").result
    }

    async fn settle(&self, number: u32, how: Settle) -> Result<Task, TaskError> {
        let settled = self.work.ask(SettleTask { number, how }).await;
        settled.expect("it answers").result
    }

    async fn stop(&self, number: u32) -> Result<Task, TaskError> {
        let stopped = self.work.ask(StopTask { number }).await;
        stopped.expect("it answers").result
    }

    async fn open(&self, number: u32) -> Result<TaskRuns, TaskError> {
        let agreed = false;
        let opened = self.work.ask(OpenTask { number, agreed }).await;
        opened.expect("it answers").result
    }

    async fn follow_up(&self, number: u32, words: &str) -> Result<(), TaskError> {
        let words = words.to_string();
        let agreed = false;
        let told = FollowUp {
            number,
            words,
            agreed,
        };
        self.work.ask(told).await.expect("it answers").result
    }

    async fn look(&self) -> ProjectView {
        let looked = self.work.ask(LookAtTasks).await;
        looked.expect("it answers").result.expect("it is read")
    }

    async fn ends(self) {
        self.work.ask(LeaveProject).await.expect("it answers");
        self.ai.shutdown().await.expect("it stops");
    }
}

fn said(task: &Task) -> &str {
    match &task.stage {
        TaskStage::Answered { said } => said,
        other => panic!("no answer: {other:?}"),
    }
}

fn throwing_away(change: &Change) -> Settle {
    let change = Some(change.id.clone());
    Settle::ThrowAway { change }
}

fn merging(change: &Change) -> Settle {
    let into = change.fits.as_ref().expect("it fits");
    Settle::Merge {
        change: change.id.clone(),
        onto: into.branch.clone(),
        how: MergeAs::Commit("Add milk".to_string()),
    }
}

#[tokio::test]
async fn an_agent_works_in_a_worktree_and_the_person_merges() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let task = app.hand_out(Some("builder"), "write milk.txt fresh").await;
    let task = task.expect("it is handed out");
    assert_eq!(
        (task.number, task.title.as_str()),
        (1, "write milk.txt fresh")
    );
    assert_eq!(task.provider, "near");

    // Nobody was asked about the file.
    let task = app.answered(1).await;
    assert!(said(&task).contains("milk.txt"), "{task:?}");
    assert!(!machine.shop().join("milk.txt").exists());
    let change = app.change(1).await.expect("it is read");
    assert_eq!(change.files.len(), 1);

    // It is told who it is and what the project is.
    let (system, tools) = machine.model.asked.lock().expect("a lock")[0].clone();
    for part in [
        "Sell tea.",
        "Be kind to customers.",
        "a copy of the project",
    ] {
        assert!(system.contains(part), "{part}: {system}");
    }
    // None of them merges, starts a task, or changes who may do what.
    let expected = [
        "bash",
        "calculate",
        "edit_file",
        "get_context_remaining",
        "glob",
        "grep",
        "latest_release",
        "list_directory",
        "read_file",
        "update_plan",
        "web_fetch",
        "web_search",
        "write_file",
    ];
    for tool in &tools {
        assert!(expected.contains(&tool.as_str()), "{tool}");
    }
    assert!(tools.contains(&"write_file".to_string()), "{tools:?}");

    // It is stopped, and its change comes back.
    assert_eq!(
        app.settle(1, Settle::Close).await,
        Err(TaskError::HasChange)
    );
    let merged = app.settle(1, merging(&change)).await.expect("it is merged");
    let TaskStage::Merged { branch, commit } = &merged.stage else {
        panic!("not merged: {merged:?}");
    };
    assert_eq!(branch, "main");
    assert_eq!(
        commit.as_deref(),
        Some(&*git(&machine.shop(), &["rev-parse", "HEAD"]))
    );
    let milk = std::fs::read_to_string(machine.shop().join("milk.txt"));
    assert_eq!(milk.expect("it is there"), "fresh");
    let view = app.look().await;
    let one = view.task(1).expect("it stays in the list");
    assert!(one.runs.is_none() && one.now == TaskNow::AtRest);
    assert_eq!(app.stop(1).await, Err(TaskError::IsOver));
    assert_eq!(app.follow_up(1, "more").await, Err(TaskError::IsOver));
    app.ends().await;
}

#[tokio::test]
async fn tasks_wait_for_a_place_and_for_each_other() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(2)).await;
    for _ in 0..3 {
        app.hand_out(None, "wait").await.expect("it is handed out");
    }
    let is_third_queued = |view: &ProjectView| {
        let now = |number| view.task(number).map(|one| one.now.clone());
        now(1) == Some(TaskNow::Working)
            && now(2) == Some(TaskNow::Working)
            && now(3) == Some(TaskNow::Queued(QueuedFor::Place))
    };
    let view = app.once(is_third_queued).await;
    let folder = |number| view.task(number).and_then(|one| one.runs.clone());
    let (one, two) = (folder(1).expect("open"), folder(2).expect("open"));
    assert_ne!(one.folder, two.folder);

    let stopped = app.stop(1).await.expect("it is stopped");
    assert_eq!(stopped.stage, TaskStage::Stopped);
    let begins = |view: &ProjectView| view.task(3).is_some_and(|one| one.now == TaskNow::Working);
    app.once(begins).await;

    // More places from the person.
    app.hand_out(None, "hello").await.expect("it is handed out");
    let looked = app.projects.ask(LookAtProjects).await.expect("it answers");
    let found = looked.now.get("shop").expect("it is there").clone();
    let mut project = found.project.clone();
    project.tasks_at_once = Some(3);
    let text = project.written_into(&found.text).expect("written");
    let to = SaveProjectTo::Over(found.shown);
    let saved = app.projects.ask(SaveProject { to, text }).await;
    saved.expect("it answers").result.expect("it is saved");
    assert_eq!(said(&app.answered(4).await), "Done: hello");
    app.ends().await;
}

#[tokio::test]
async fn without_git_one_agent_writes_at_a_time_and_asks() {
    let machine = Machine::without_git();
    let app = machine.app(|_| {}).await;
    app.hand_out(None, "write milk.txt fresh")
        .await
        .expect("handed out");
    let asks = |view: &ProjectView| view.task(1).is_some_and(|one| one.now == TaskNow::Asks(1));
    let view = app.once(asks).await;
    assert!(view.no_worktrees.is_some());
    app.hand_out(None, "hello").await.expect("handed out");
    let waits = TaskNow::Queued(QueuedFor::Files(1));
    app.once(|view| view.task(2).is_some_and(|one| one.now == waits))
        .await;
    // One that only looks is in nobody's way.
    let looks = HandOut {
        agent: None,
        words: "hello".to_string(),
        writes: false,
        budget: None,
    };
    let looks = app.work.ask(looks).await.expect("it answers").result;
    app.answered(looks.expect("handed out").number).await;
    let asked = machine.model.asked.lock().expect("a lock").clone();
    let (system, tools) = asked.last().expect("it was asked");
    assert!(system.contains("not to change files"), "{system}");
    for tool in ["bash", "write_file", "edit_file"] {
        assert!(!tools.contains(&tool.to_string()), "{tools:?}");
    }

    let runs = app.open(1).await.expect("it is open");
    let ticket = runs.session.view().asked_calls[0].ticket;
    let chat = runs.session.running().await.expect("it runs");
    let yes = AnswerCall::new(ticket, Answer::Yes);
    assert!(chat.ask(yes).await.expect("it answers").taken);
    let one = app.answered(1).await;
    assert!(machine.shop().join("milk.txt").exists());
    assert_eq!(app.change(1).await, Err(TaskError::NoWorktree));
    app.answered(2).await;
    let closed = app.settle(one.number, Settle::Close).await.expect("closed");
    assert_eq!(closed.stage, TaskStage::Closed);
    app.ends().await;
}

#[tokio::test]
async fn a_task_goes_on_after_its_program_ended() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    app.hand_out(None, "wait").await.expect("handed out");
    app.hand_out(None, "hello").await.expect("handed out");
    let works = |view: &ProjectView| view.task(1).is_some_and(|one| one.now == TaskNow::Working);
    app.once(works).await;
    // It ends without a word to anybody.
    app.ai.shutdown().await.expect("it stops");
    drop(app.work);

    let app = machine.app(|_| {}).await;
    let is_broken = |view: &ProjectView| {
        view.task(1)
            .is_some_and(|one| one.task.stage == TaskStage::BrokenOff)
    };
    let mut view = app.look().await;
    while !is_broken(&view) {
        // Its chat's lock goes with the last of its actors.
        tokio::time::sleep(Duration::from_millis(50)).await;
        view = app.look().await;
    }
    // Two programs begin the same task, and one of them does it.
    let late = machine.app(|_| {}).await;
    // Nothing begins by itself.
    let two = view.task(2).expect("it is there");
    assert_eq!(
        (&two.task.stage, &two.now),
        (&TaskStage::Waiting, &TaskNow::AtRest)
    );
    let started = app.work.ask(StartTask { number: 2 }).await;
    started.expect("it answers").result.expect("it begins");
    assert_eq!(said(&app.answered(2).await), "Done: hello");
    app.stop(2).await.expect("it is stopped");
    let begins = late.work.ask(StartTask { number: 2 }).await;
    begins.expect("it answers").result.expect("it tries to");
    let has_heard = |view: &ProjectView| {
        view.task(2).is_some_and(|one| {
            one.now == TaskNow::AtRest && matches!(one.task.stage, TaskStage::Answered { .. })
        })
    };
    late.once(has_heard).await;
    late.ends().await;

    let worktree = view.task(1).and_then(|one| one.task.worktree.clone());
    app.follow_up(1, "write milk.txt fresh")
        .await
        .expect("told");
    let task = app.answered(1).await;
    assert_eq!(task.worktree, worktree);
    let change = app.change(1).await.expect("read");
    assert_eq!(change.files.len(), 1);
    // Whoever has not seen the change doesn't throw it away.
    let not = app.settle(1, Settle::ThrowAway { change: None }).await;
    let since = TaskError::Worktree(WorktreeError::ChangedSince);
    assert_eq!(not, Err(since));
    let thrown = app.settle(1, throwing_away(&change)).await;
    assert_eq!(thrown.expect("thrown away").stage, TaskStage::ThrownAway);
    app.ends().await;
}

#[tokio::test]
async fn what_another_program_works_on_is_left_to_it() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hand_out(None, "write milk.txt fresh")
        .await
        .expect("handed out");
    app.answered(1).await;
    let change = app.change(1).await.expect("read");

    let other = machine.app(|_| {}).await;
    let view = other.look().await;
    let one = view.task(1).expect("it is there");
    assert_eq!(one.now, TaskNow::Elsewhere);
    let not = other.settle(1, merging(&change)).await;
    assert_eq!(not, Err(TaskError::OpenElsewhere));
    assert_eq!(other.stop(1).await, Err(TaskError::OpenElsewhere));
    let not = other.follow_up(1, "hello").await;
    assert_eq!(not, Err(TaskError::OpenElsewhere));
    // A title is nobody's work.
    let title = "Milk".to_string();
    let renamed = other.work.ask(RenameTask { number: 1, title }).await;
    assert_eq!(
        renamed.expect("it answers").result.expect("renamed").title,
        "Milk"
    );

    // Now it is free, and the other one merges it.
    let stopped = app.stop(1).await.expect("it is stopped");
    assert_eq!(stopped.title, "Milk");
    other
        .settle(1, merging(&change))
        .await
        .expect("it is merged");
    let not = app.follow_up(1, "more").await;
    assert_eq!(not, Err(TaskError::IsOver));
    let view = app.look().await;
    let stage = &view.task(1).expect("it is there").task.stage;
    assert!(matches!(stage, TaskStage::Merged { .. }), "{stage:?}");
    other.ends().await;
    app.ends().await;
}

#[tokio::test]
async fn a_task_whose_chat_was_deleted_can_still_be_merged() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.hand_out(None, "write milk.txt fresh")
        .await
        .expect("handed out");
    let task = app.answered(1).await;
    app.stop(1).await.expect("it is stopped");
    let name = task.chat.clone();
    let deleted = app.store.ask(DeleteSession { name }).await;
    deleted.expect("it answers").result.expect("it is deleted");

    let view = app.look().await;
    assert!(view.task(1).expect("it is there").chat_is_gone);
    let not = app.follow_up(1, "more").await;
    assert_eq!(not, Err(TaskError::ChatGone));
    let change = app.change(1).await.expect("read");
    app.settle(1, merging(&change)).await.expect("it is merged");
    assert!(machine.shop().join("milk.txt").exists());
    app.ends().await;
}

#[tokio::test]
async fn nobody_sees_a_project_who_may_not() {
    let machine = Machine::new();
    let only_mine = |project: &mut ProjectFile| {
        project.providers = Some(vec!["mine".to_string()]);
        project.team = Some(vec!["builder".to_string(), "scout".to_string()]);
    };
    let app = machine.app(only_mine).await;
    let provider = "near".to_string();
    let not = app.hand_out(Some("builder"), "hello").await;
    assert_eq!(not, Err(TaskError::MayNotSee { provider }));
    let name = "nobody".to_string();
    let not = app.hand_out(Some("scout"), "hello").await;
    assert_eq!(not, Err(TaskError::NoProvider { name }));
    let name = "stranger".to_string();
    let not = app.hand_out(Some("stranger"), "hello").await;
    assert_eq!(not, Err(TaskError::NoAgent { name }));
    let own = app.hand_out(None, "hello").await.expect("handed out");
    app.answered(own.number).await;
    assert_eq!(app.look().await.tasks.len(), 1);
    app.ends().await;
}

/// The file of a task, as another program or a full disk may leave it.
fn file_of(machine: &Machine, number: u32) -> PathBuf {
    machine.root().join(format!("tasks/shop/{number:04}.json"))
}

#[tokio::test]
async fn a_task_can_be_ended_when_its_worktree_is_gone() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    for words in ["write milk.txt fresh", "write tea.txt green"] {
        app.hand_out(None, words).await.expect("handed out");
    }
    for number in [1, 2] {
        app.answered(number).await;
        app.stop(number).await.expect("it is stopped");
        let before = std::fs::read(file_of(&machine, number)).expect("read");
        let change = app.change(number).await.expect("read");
        let thrown = app.settle(number, throwing_away(&change)).await;
        assert_eq!(thrown.expect("thrown away").stage, TaskStage::ThrownAway);
        // The program was killed before it said so in the file, and nobody
        // knows what it did.
        std::fs::write(file_of(&machine, number), before).expect("written");
    }
    app.ends().await;

    let app = machine.app(|_| {}).await;
    let gone = TaskError::Worktree(WorktreeError::NoSuchWorktree);
    assert_eq!(app.change(1).await, Err(gone));
    for (number, how) in [(1, Settle::Close), (2, Settle::ThrowAway { change: None })] {
        let ended = app.settle(number, how).await.expect("it is over");
        assert!(ended.stage.is_over(), "{ended:?}");
        assert_eq!(ended.stage, TaskStage::WorktreeGone);
    }
    app.ends().await;
}

#[tokio::test]
async fn a_merge_that_was_not_noted_is_found_out() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    for (number, words) in [(1, "write milk.txt fresh"), (2, "write tea.txt green")] {
        app.hand_out(None, words).await.expect("handed out");
        app.answered(number).await;
        app.stop(number).await.expect("it is stopped");
    }
    let other = machine.app(|_| {}).await;
    for number in [1, 2] {
        let change = app.change(number).await.expect("read");
        let before = std::fs::read(file_of(&machine, number)).expect("read");
        app.settle(number, merging(&change)).await.expect("merged");
        // As it was just before the program was killed.
        let mut before: serde_json::Value = serde_json::from_slice(&before).expect("read");
        before["ends_as"] = serde_json::json!({ "merged": { "branch": "main", "commit": null } });
        let before = serde_json::to_vec_pretty(&before).expect("written");
        std::fs::write(file_of(&machine, number), before).expect("written");
    }
    let merged = TaskStage::Merged {
        branch: "main".to_string(),
        commit: None,
    };
    // Whoever decides again hears what became of it.
    let thrown = other.settle(1, Settle::ThrowAway { change: None }).await;
    assert_eq!(thrown.expect("it is over").stage, merged);
    // And whoever opens the project sees it.
    let view = other.look().await;
    assert_eq!(view.task(2).expect("it is there").task.stage, merged);
    other.ends().await;
    app.ends().await;
}

#[tokio::test]
async fn a_decision_that_came_to_nothing_changes_nothing() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let task = app.hand_out(None, "write milk.txt fresh").await;
    task.expect("it is handed out");
    app.answered(1).await;
    app.stop(1).await.expect("it is stopped");
    let change = app.change(1).await.expect("read");
    // Refused, and once cut off before it had begun.
    let refused = app.settle(1, Settle::Close).await;
    assert_eq!(refused, Err(TaskError::HasChange));
    let file = std::fs::read(file_of(&machine, 1)).expect("read");
    let mut file: serde_json::Value = serde_json::from_slice(&file).expect("read");
    assert_eq!(file.get("ends_as"), None);
    file["ends_as"] = serde_json::json!("thrown_away");
    let file = serde_json::to_vec_pretty(&file).expect("written");
    std::fs::write(file_of(&machine, 1), file).expect("written");
    let view = app.look().await;
    let stage = &view.task(1).expect("it is there").task.stage;
    assert!(matches!(stage, TaskStage::Answered { .. }), "{stage:?}");
    app.settle(1, merging(&change)).await.expect("it is merged");
    app.ends().await;
}

#[tokio::test]
async fn nothing_begins_once_the_person_leaves() {
    let machine = Machine::without_git();
    let app = machine.app(|_| {}).await;
    // It is told only now that it has to work in the folder itself.
    app.hand_out(None, "wait").await.expect("handed out");
    timeout(PATIENCE, app.ends()).await.expect("nobody waits");
    assert!(machine.model.asked.lock().expect("a lock").is_empty());
}

#[tokio::test]
async fn whoever_waits_for_a_task_hears_that_the_person_leaves() {
    let machine = Machine::new();
    let app = machine.app(|project| project.tasks_at_once = Some(1)).await;
    for _ in 0..2 {
        app.hand_out(None, "wait").await.expect("it is handed out");
    }
    let is_queued = TaskNow::Queued(QueuedFor::Place);
    app.once(|view| view.task(2).is_some_and(|one| one.now == is_queued))
        .await;
    let (opened, left) = tokio::join!(app.open(2), app.work.ask(LeaveProject));
    assert_eq!(opened.err(), Some(TaskError::Stopping));
    left.expect("it answers");
    app.ends().await;
}

#[tokio::test]
async fn the_person_answers_about_the_instruction_files_of_a_task() {
    let machine = Machine::new();
    std::fs::write(machine.shop().join("AGENTS.md"), "Use tabs.\n").expect("written");
    let app = machine.app(|_| {}).await;
    app.hand_out(None, "hello").await.expect("handed out");
    let asks = |view: &ProjectView| view.task(1).is_some_and(|one| one.now == TaskNow::Asks(1));
    app.once(asks).await;
    let runs = app.open(1).await.expect("it is open");
    let shown = runs.session.view().asked_files[0].clone();
    // It is the project's own file, and not the copy in the worktree.
    assert_eq!(shown.path.parent(), Some(machine.shop().as_path()));

    let given = runs.instructions;
    let given = given.expect("the agents are given such files");
    let view = given.view.borrow().clone();
    let asked = view.next().expect("one is asked about");
    assert_eq!(&*asked.text, "Use tabs.\n");
    let answer = acton_ai::agreements::Answer::Use;
    let taken = given.files.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    app.answered(1).await;
    let asked = machine.model.asked.lock().expect("a lock").clone();
    let (system, _) = asked.last().expect("it was asked");
    assert!(system.contains("Use tabs."), "{system}");
    app.ends().await;
}

/// The person's rule is one of the program's, and not one of the moment the
/// project was opened in.
#[tokio::test]
async fn once_changes_are_refused_no_task_makes_one() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    let task = app.hand_out(None, "write milk.txt fresh").await;
    task.expect("it is handed out");
    app.answered(1).await;
    assert_eq!(app.change(1).await.expect("it is read").files.len(), 1);

    let change = SettingChange::set(["cli", "approval"], "deny");
    let change = ChangeSettings::for_this_run([change], Caller::Person);
    let changed = app.ai.change_settings(change).await.expect("it answers");
    assert!(matches!(changed, SettingsOutcome::Changed { .. }));

    // Neither the task that is open nor one that is handed out now, although
    // both have a worktree of their own.
    let told = app.follow_up(1, "write bread.txt fresh").await;
    assert_eq!(told, Ok(()));
    let task = app.hand_out(None, "write bread.txt fresh").await;
    task.expect("it is handed out");
    let refused = |view: &ProjectView| {
        [1, 2].into_iter().all(|number| {
            let task = view.task(number).map(|one| &one.task.stage);
            matches!(task, Some(TaskStage::Answered { said }) if !said.contains("milk"))
        })
    };
    app.once(refused).await;
    assert_eq!(app.change(1).await.expect("it is read").files.len(), 1);
    assert_eq!(app.change(2).await.expect("it is read").files, []);
    app.ends().await;
}

const fn tokens(most: u64) -> Allowance {
    Allowance {
        microusd: None,
        tokens: Some(most),
    }
}

impl App {
    async fn hands_out(&self, words: &str) -> u32 {
        let task = self.hand_out(Some("builder"), words).await;
        task.expect("it is handed out").number
    }

    /// Why the last answer of a task failed.
    async fn failed(&self, number: u32) -> String {
        let why = |view: &ProjectView| match &view.task(number)?.task.stage {
            TaskStage::Failed { why } => Some(why.clone()),
            _ => None,
        };
        let view = self.once(|view| why(view).is_some()).await;
        why(&view).expect("it failed")
    }

    async fn gives(&self, number: u32, budget: Option<Allowance>) -> Task {
        let given = self.work.ask(SetTaskBudget { number, budget }).await;
        given.expect("it answers").result.expect("it is kept")
    }

    /// Writes something else into the project's file.
    async fn changes(&self, change: impl FnOnce(&mut ProjectFile)) {
        let looked = self.projects.ask(LookAtProjects).await;
        let found = looked.expect("it answers").now;
        let found = found.get("shop").expect("it is there").clone();
        let mut project = found.project.clone();
        change(&mut project);
        let text = project.written_into(&found.text).expect("written");
        let to = SaveProjectTo::Over(found.shown);
        let saved = self.projects.ask(SaveProject { to, text }).await;
        saved.expect("it answers").result.expect("it is saved");
    }
}

#[tokio::test]
async fn a_task_stops_at_its_budget_and_goes_on_when_that_is_raised() {
    let machine = Machine::new();
    let app = machine
        .app(|project| project.task_budget = tokens(1_000))
        .await;
    let number = app.hands_out("spend 1200").await;
    // A request that is alone may be larger than what is left.
    app.answered(number).await;
    let used = |view: &ProjectView| view.task(number).map(|one| one.spending.tokens);
    let view = app.once(|view| used(view) == Some(1_200)).await;
    let spending = view.task(number).expect("it is there").spending;
    assert!(spending.is_used_up() && spending.budget == tokens(1_000));
    assert_eq!(view.spending.tokens, 1_200);
    assert!(!view.spending.is_used_up(), "the project has no budget");

    app.follow_up(number, "spend 10").await.expect("it is told");
    let why = app.failed(number).await;
    assert!(
        why.contains("the spending limit of task 1 is reached: 1200 of 1000 tokens"),
        "{why}"
    );

    // Its own budget wins over what the project gives each.
    let task = app.gives(number, Some(tokens(2_000))).await;
    assert_eq!(task.budget, Some(tokens(2_000)));
    app.follow_up(number, "spend 10").await.expect("it is told");
    app.answered(number).await;
    app.gives(number, None).await;
    app.follow_up(number, "spend 10").await.expect("it is told");
    app.failed(number).await;

    // The project gives each more, also those that are open.
    app.changes(|project| project.task_budget = tokens(5_000))
        .await;
    app.once(|view| {
        view.task(number)
            .is_some_and(|one| one.spending.budget == tokens(5_000))
    })
    .await;
    app.follow_up(number, "spend 10").await.expect("it is told");
    app.answered(number).await;

    // What it used is with the task once it has stopped.
    let task = app.stop(number).await.expect("it stops");
    assert_eq!(task.spent.providers["near"].output_tokens, 1_220);
    assert_eq!(used(&app.look().await), Some(1_220));
    app.ends().await;
}

#[tokio::test]
async fn no_task_begins_once_the_project_s_budget_is_used_up() {
    let machine = Machine::new();
    let app = machine.app(|project| project.budget = tokens(1_000)).await;
    let first = app.hands_out("spend 1200").await;
    app.answered(first).await;
    let second = app.hands_out("spend 30").await;
    let waits = |view: &ProjectView| {
        let now = view.task(second).map(|one| one.now.clone());
        now == Some(TaskNow::Queued(QueuedFor::Budget))
    };
    let view = app.once(waits).await;
    assert!(view.spending.is_used_up());
    // One that is open is refused, whatever it may use itself.
    app.follow_up(first, "spend 10").await.expect("it is told");
    let why = app.failed(first).await;
    assert!(
        why.contains("the spending limit of the project Shop"),
        "{why}"
    );

    app.changes(|project| project.budget = tokens(1_250)).await;
    app.answered(second).await;
    let view = app.once(|view| view.spending.tokens == 1_230).await;
    assert_eq!(view.spending.budget, tokens(1_250));
    app.ends().await;
}

#[tokio::test]
async fn what_tasks_used_counts_after_a_restart_and_in_other_programs() {
    let machine = Machine::new();
    let app = machine.app(|project| project.budget = tokens(1_000)).await;
    app.hands_out("spend 600").await;
    app.answered(1).await;
    app.ends().await;

    let app = machine.app(|_| {}).await;
    let view = app.look().await;
    let one = view.task(1).expect("it is there").spending;
    assert_eq!(one.tokens, 600);
    // The project's own is told in a moment.
    app.once(|view| view.spending.tokens == 600).await;
    // It counts on from there, once.
    app.follow_up(1, "spend 100").await.expect("it is told");
    app.answered(1).await;
    app.once(|view| view.spending.tokens == 700).await;

    // Another program has the same project open, and uses the rest.
    let other = machine.app(|_| {}).await;
    other.hands_out("spend 500").await;
    other.answered(2).await;
    other.stop(2).await.expect("it stops");
    app.look().await;
    let view = app.once(|view| view.spending.is_used_up()).await;
    // What is open here is in its file when it stops, or seconds later.
    assert_eq!(view.spending.tokens, 1_200);
    app.stop(1).await.expect("it stops");
    app.once(|view| view.spending.tokens == 1_200).await;
    other.look().await;
    other.once(|view| view.spending.tokens == 1_200).await;
    other.ends().await;
    app.ends().await;
}

#[tokio::test]
async fn a_task_can_be_read_after_a_restart_when_the_budget_is_used_up() {
    let machine = Machine::new();
    let app = machine.app(|project| project.budget = tokens(1_000)).await;
    app.hands_out("spend 1200").await;
    app.answered(1).await;
    app.ends().await;

    let app = machine.app(|_| {}).await;
    app.once(|view| view.spending.is_used_up()).await;
    let opened = timeout(Duration::from_secs(20), app.open(1)).await;
    let runs = opened.expect("it waits for no budget").expect("it opens");
    let rows = runs.session.view().rows;
    assert!(
        rows.iter().any(|row| format!("{row:?}").contains("1200")),
        "{rows:?}"
    );
    // More is refused, and that is said at once.
    app.follow_up(1, "spend 100").await.expect("it is told");
    let failed = app.failed(1).await;
    assert!(failed.contains("the project Shop"), "{failed}");
    app.ends().await;
}

#[tokio::test]
async fn tasks_near_the_budget_take_turns_and_go_over_it_by_one_request_at_most() {
    let machine = Machine::new();
    let app = machine
        .app(|project| {
            project.tasks_at_once = Some(4);
            // Each request may use 4,096 tokens for its answer.
            project.budget = tokens(10_000);
        })
        .await;
    for _ in 0..4 {
        app.hands_out("spend 4000").await;
    }
    let is_done = |view: &ProjectView| {
        let mut ends = view.tasks.iter().map(|one| match &one.task.stage {
            TaskStage::Answered { .. } => true,
            TaskStage::Failed { why } => why.contains("the project Shop"),
            _ => one.now == TaskNow::Queued(QueuedFor::Budget),
        });
        ends.len() == 4 && ends.all(|ended| ended) && view.spending.is_used_up()
    };
    let view = app.once(is_done).await;
    assert_eq!(
        view.spending.tokens, 12_000,
        "three went, and not the fourth"
    );
    app.ends().await;
}

#[tokio::test]
async fn a_budget_in_dollars_needs_a_price_or_a_provider_on_this_machine() {
    let machine = Machine::new();
    let budget = Allowance {
        microusd: Some(1_000_000),
        tokens: None,
    };
    let app = machine.app(|project| project.budget = budget).await;
    let provider = "mine".to_string();
    assert_eq!(
        app.hand_out(None, "look").await,
        Err(TaskError::NoPrice { provider })
    );
    app.hands_out("spend 500").await;
    app.answered(1).await;
    let view = app.once(|view| view.spending.tokens == 500).await;
    assert!(view.spending.is_unpriced && view.spending.microusd == 0);

    // Its chat goes on with another provider, whose cost nobody would see.
    let runs = app.open(1).await.expect("it is open");
    let chat = runs.session.running().await.expect("it runs");
    let moves = ConversationChoice::provider_named("mine");
    let place = app.ai.provider_info("mine").expect("it is there").location;
    let moves = ChooseForConversation::new(moves).agreed_to(place);
    chat.ask(moves).await.expect("it answers");
    app.follow_up(1, "spend 10").await.expect("it is told");
    let why = app.failed(1).await;
    assert!(why.contains("the provider 'mine' has no price"), "{why}");
    app.changes(|project| project.budget.tokens = Some(1_000))
        .await;
    app.once(|view| view.spending.budget.tokens.is_some()).await;
    app.follow_up(1, "spend 10").await.expect("it is told");
    app.answered(1).await;
    app.ends().await;
}
