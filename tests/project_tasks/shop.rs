//! A shop with a repository, a project about it, and a model that does what it
//! is told in one line.

// Not every file of tests needs all of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use acton_ai::accounting::Allowance;
use acton_ai::agents::{
    AgentFile, AgentFolders, AgentKeeper, LookAtAgents, SaveAgent, SaveAgentTo,
};
use acton_ai::agreements::Agreements;
use acton_ai::config::{ActonAIConfig, ActonAIDefaults, SandboxFileConfig};
use acton_ai::instructions::InstructionFilesConfig;
use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::prelude::*;
use acton_ai::projects::work::{
    FollowUp, HandOut, LeaveProject, LookAtTask, LookAtTasks, OpenTask, ProjectView, ProjectWork,
    SetTaskBudget, Settle, SettleTask, StopTask, Task, TaskError, TaskNow, TaskRuns, TaskStage,
    WatchTasks, WorkConfig,
};
use acton_ai::projects::{LookAtProjects, ProjectFile, ProjectKeeper, SaveProject, SaveProjectTo};
use acton_ai::worktrees::Change;
use serde_json::json;
use tokio::sync::Semaphore;
use tokio::time::{sleep, timeout};

/// Long enough for anything that is going to happen.
pub const PATIENCE: Duration = Duration::from_secs(30);

/// Does what the last thing it was told says: `write FILE TEXT`,
/// `run COMMAND`, `thrice COMMAND`, `count ROUNDS`, `spend TOKENS`, `wait`, `call TOOL {ARGUMENTS}`, `held WORDS`,
/// or anything to say yes to. When a check failed, it does what that printed
/// after `do: `. When its change was fitted to the branch, it does what the last
/// commit there says after that. As a second agent it finds wrong what has `bad` in it, and says
/// nothing of a `shrug`, and of a `mumble` once it is reminded. `solve FILE TEXT` reads the file first.
#[derive(Debug)]
pub struct Model {
    /// The system prompt and the tools of each request.
    pub asked: Mutex<Vec<(String, Vec<String>)>>,
    /// What each request said, all messages but the system prompt.
    pub heard: Mutex<Vec<String>>,
    /// Each `held` one is answered when there is a permit for it.
    pub gate: Semaphore,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            asked: Mutex::default(),
            heard: Mutex::default(),
            gate: Semaphore::new(0),
        }
    }
}

impl Model {
    /// The last request that has `part` in it.
    /// Returns once it was sent this many requests.
    pub async fn hears(&self, requests: usize) {
        while self.heard.lock().expect("a lock").len() < requests {
            sleep(Duration::from_millis(20)).await;
        }
    }

    /// Answers all that it was asked. The requests of a program that is gone
    /// wait on in this process.
    pub fn lets_go_on(&self) {
        self.gate.add_permits(100);
    }

    pub fn heard_last(&self, part: &str) -> Option<String> {
        let heard = self.heard.lock().expect("a lock");
        heard.iter().rfind(|said| said.contains(part)).cloned()
    }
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
        let said = messages
            .iter()
            .filter(|message| message.role != MessageRole::System);
        let said: Vec<_> = said.map(Message::text).collect();
        self.heard.lock().expect("a lock").push(said.join("\n"));

        let told = messages
            .iter()
            .rposition(|message| message.role == MessageRole::User);
        let told = told.expect("it is told something");
        let text = messages[told].text();
        let mut words = text.lines().last().unwrap_or_default().trim();
        if text.contains("[The project's check") {
            // It does what the command printed.
            let printed = text.lines().find_map(|line| line.strip_prefix("do: "));
            words = printed.unwrap_or("nothing");
        }
        if text.contains("[The user's branch") {
            // It does what the last commit there says.
            let mut commits = text.lines().filter_map(|line| line.strip_prefix("- do: "));
            words = commits.next_back().unwrap_or("nothing");
        }
        let mut came = messages[told..].iter();
        // By its last call: a long turn drops its first ones.
        let mut called = came.clone().rev().filter_map(|one| one.tool_calls.as_ref());
        let last = called.find_map(|calls| calls.first()?.arguments["expression"].as_str());
        let last = last.and_then(|sum| sum.split(' ').next()?.parse().ok());
        let rounds = last.map_or(0, |last: usize| last + 1);
        let results = came
            .clone()
            .filter(|message| message.role == MessageRole::Tool);
        let results = results.count();
        let came = came.rfind(|message| message.role == MessageRole::Tool);
        let calls = |name: &str, arguments| {
            let call = ToolCall {
                id: "call_1".to_string(),
                name: name.to_string(),
                arguments,
            };
            LLMClientResponse::new("", StopReason::ToolUse).with_tool_calls(vec![call])
        };
        if text.contains("You have not called `verdict` yet") {
            // What it read before is still there.
            let heard = said.iter().any(|said| said.contains("mumble"));
            let place = said.iter().find_map(|said| places_in(said).next());
            return Ok(match results {
                0 if heard => calls(
                    "verdict",
                    json!({
                        "changes": [{ "place": place, "what": "It says so.", "within_task": "yes" }],
                        "facts": [],
                        "verdict": "passed",
                        "reason": "It is fine, as I said.",
                    }),
                ),
                _ => LLMClientResponse::new("That is that.", StopReason::EndTurn),
            });
        }
        if text.contains("Is the work right?") {
            // It looks at the change, and then says what it makes of it.
            let change = came.map(Message::text).unwrap_or_default();
            let verdict = |verdict: &str, why: &str| {
                let usage = Usage {
                    output_tokens: 7,
                    ..Usage::default()
                };
                calls("verdict", json!({ "verdict": verdict, "reason": why })).with_usage(usage)
            };
            let passed = |asked: &str| {
                let changes = places_in(&text).map(
                    |place| json!({ "place": place, "what": "It says so.", "within_task": asked }),
                );
                let usage = Usage {
                    output_tokens: 7,
                    ..Usage::default()
                };
                let says = json!({
                    "changes": changes.collect::<Vec<_>>(),
                    "facts": ["Tea is a drink."],
                    "verdict": "passed",
                    "reason": "It is fine.",
                });
                calls("verdict", says).with_usage(usage)
            };
            return Ok(match results {
                0 => calls("read_earlier_change", json!({})),
                1 if change.contains("bad") => verdict("failed", "do: write note.txt good"),
                // It says that nobody asked, and gives in or does not.
                1 | 2 if text.contains("gives in") => {
                    passed(if results == 1 { "no" } else { "yes" })
                }
                1..=5 if text.contains("insists") => passed("no"),
                1 if !change.contains("shrug") && !change.contains("mumble") => passed("yes"),
                _ => LLMClientResponse::new("That is that.", StopReason::EndTurn),
            });
        }
        let most = words
            .strip_prefix("count ")
            .and_then(|most| most.parse().ok());
        if most.is_some_and(|most: usize| rounds < most) {
            // Another one each time, so that it doesn't repeat itself.
            let sum = json!({ "expression": format!("{rounds} + 1") });
            return Ok(calls("calculate", sum));
        }
        if let Some(command) = words.strip_prefix("thrice ").filter(|_| results < 3) {
            if results == 2 {
                // Before the last time it waits for a permit.
                self.gate.acquire().await.expect("it stays open").forget();
            }
            let usage = Usage {
                output_tokens: 10,
                ..Usage::default()
            };
            return Ok(calls("bash", json!({ "command": command })).with_usage(usage));
        }
        if let Some((path, content)) = words
            .strip_prefix("solve ")
            .and_then(|it| it.split_once(' '))
        {
            match results {
                0 => return Ok(calls("read_file", json!({ "path": path }))),
                1 => {
                    let writes = json!({ "path": path, "content": content });
                    return Ok(calls("write_file", writes));
                }
                _ => {}
            }
        }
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
            (Some("held"), ..) => {
                self.gate.acquire().await.expect("it stays open").forget();
                LLMClientResponse::new(format!("Done: {words}"), StopReason::EndTurn)
            }
            (Some("call"), Some(tool), Some(arguments)) => {
                calls(tool, serde_json::from_str(arguments).expect("JSON"))
            }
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
pub struct Machine {
    dir: PathBuf,
    /// Takes the folder away at the end, unless another program made it.
    _made: Option<tempfile::TempDir>,
    pub model: Arc<Model>,
    /// Has who looks for the agents wait.
    pub slow: Option<Arc<Slow>>,
    /// The person's own `max_tool_rounds`.
    pub rounds: Option<usize>,
    /// The model on this machine.
    pub near: &'static str,
}

/// How long a look for the agents takes.
#[derive(Debug)]
pub struct Slow {
    /// One for each look that began.
    pub asked: Semaphore,
    /// Each ends when there is a permit for it.
    pub gate: Semaphore,
}

impl Default for Slow {
    fn default() -> Self {
        let (asked, gate) = (Semaphore::new(0), Semaphore::new(0));
        Self { asked, gate }
    }
}

/// Stands before the keeper of the agents.
#[acton_actor]
struct SlowKeeper {
    keeper: Option<ActorHandle>,
    slow: Option<Arc<Slow>>,
}

async fn slowed(runtime: &mut ActorRuntime, keeper: ActorHandle, slow: Arc<Slow>) -> ActorHandle {
    let mut before = runtime.new_actor::<SlowKeeper>();
    before.model.keeper = Some(keeper);
    before.model.slow = Some(slow);
    before.act_on::<LookAtAgents>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let (keeper, slow) = (actor.model.keeper.clone(), actor.model.slow.clone());
        Reply::pending(async move {
            let (Some(keeper), Some(slow)) = (keeper, slow) else {
                return;
            };
            slow.asked.add_permits(1);
            slow.gate.acquire().await.expect("it stays open").forget();
            let looked = keeper.ask(LookAtAgents).await.expect("it answers");
            asker.send(looked).await;
        })
    });
    before.start().await
}

/// A program of theirs, with the project open.
pub struct App {
    pub ai: ActonAI,
    pub store: ActorHandle,
    pub projects: ActorHandle,
    pub agents: ActorHandle,
    pub work: ActorHandle,
    pub config: WorkConfig,
}

pub fn git(at: &Path, arguments: &[&str]) -> String {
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

/// Makes a repository of what is in `folder`.
pub fn first_commit(folder: &Path) {
    git(folder, &["init", "--quiet", "--initial-branch=main"]);
    git(folder, &["config", "user.name", "A Person"]);
    git(folder, &["config", "user.email", "person@example.invalid"]);
    git(folder, &["config", "core.autocrlf", "false"]);
    git(folder, &["add", "."]);
    git(folder, &["commit", "--quiet", "-m", "first"]);
}

impl Machine {
    /// With a repository of one commit in `shop`.
    pub fn new() -> Self {
        let this = Self::without_git();
        first_commit(&this.shop());
        this
    }

    pub fn without_git() -> Self {
        let made = tempfile::tempdir().expect("a folder");
        let mut this = Self::over(made.path().to_path_buf());
        this._made = Some(made);
        std::fs::create_dir(this.shop()).expect("made");
        std::fs::write(this.shop().join("shop.txt"), "tea\n").expect("written");
        this
    }

    /// With what another program has in `dir`.
    pub fn over(dir: PathBuf) -> Self {
        Self {
            dir,
            _made: None,
            model: Arc::default(),
            slow: None,
            rounds: None,
            near: "near-model",
        }
    }

    pub fn root(&self) -> PathBuf {
        dunce::canonicalize(&self.dir).expect("it is there")
    }

    pub fn shop(&self) -> PathBuf {
        self.root().join("shop")
    }

    pub async fn app(&self, change: impl FnOnce(&mut ProjectFile)) -> App {
        self.app_with(change, |config| config).await
    }

    pub async fn app_with(
        &self,
        change: impl FnOnce(&mut ProjectFile),
        change_work: impl FnOnce(WorkConfig) -> WorkConfig,
    ) -> App {
        let root = self.root();
        let adds = {
            let (model, near) = (Arc::clone(&self.model), self.near);
            move |builder: ActonAIBuilder| {
                // Nothing is sent there: the client answers.
                let mine = ProviderConfig::custom("scripted-model");
                let mine = mine.with_base_url("http://203.0.113.1:1");
                let near = ProviderConfig::custom(near);
                let near = near.with_base_url("http://127.0.0.1:1");
                builder
                    .provider_client("mine", mine, model.clone())
                    .provider_client("near", near, model.clone())
            }
        };
        let defaults = self
            .rounds
            .map(|rounds| ActonAIDefaults::new().with_max_tool_rounds(rounds));
        let ai = adds(ActonAI::builder().app_name("project-tasks")).default_provider("mine");
        // Both go by the person's one configuration.
        let ai = ai.apply_config(ActonAIConfig {
            defaults: defaults.clone(),
            ..ActonAIConfig::default()
        });
        let ai = ai
            .expect("it is applied")
            .launch()
            .await
            .expect("it launches");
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
            defaults,
            ..ActonAIConfig::default()
        };
        let agents = match self.slow.clone() {
            Some(slow) => slowed(&mut runtime, agents, slow).await,
            None => agents,
        };
        let (tasks, worktrees) = (root.join("tasks"), root.join("worktrees"));
        let config = WorkConfig::new(&ai, config, &store, &agents, tasks, worktrees);
        let answers = Agreements::spawn(&mut runtime, root.join("agreed.jsonl")).await;
        let config = config.instructions(InstructionFilesConfig::new(answers));
        let config = change_work(config.adding(adds));
        let work = ProjectWork::start(&config, &project).await;
        App {
            ai,
            store,
            projects,
            agents,
            work,
            config,
        }
    }
}

impl App {
    pub async fn hand_out(&self, agent: Option<&str>, words: &str) -> Result<Task, TaskError> {
        let asked = HandOut {
            agent: agent.map(str::to_string),
            words: words.to_string(),
            title: None,
            writes: true,
            folder: None,
            from_task: None,
            budget: None,
        };
        self.work.ask(asked).await.expect("it answers").result
    }

    /// Hands out something to be done in one of the project's folders.
    pub async fn hand_out_in(&self, folder: &Path, words: &str) -> Result<Task, TaskError> {
        let asked = HandOut {
            agent: None,
            words: words.to_string(),
            title: None,
            writes: true,
            folder: Some(folder.to_path_buf()),
            from_task: None,
            budget: None,
        };
        self.work.ask(asked).await.expect("it answers").result
    }

    /// The view, once it is as `wanted`.
    pub async fn once(&self, wanted: impl Fn(&ProjectView) -> bool) -> ProjectView {
        let mut view = self.work.ask(WatchTasks).await.expect("it answers").view;
        let seen = timeout(PATIENCE, view.wait_for(|view| wanted(view))).await;
        let seen = seen.map(|seen| seen.expect("the project is open").clone());
        seen.unwrap_or_else(|_| panic!("it did not come to that: {:#?}", view.borrow().tasks))
    }

    /// The task, once its agent has answered.
    pub async fn answered(&self, number: u32) -> Task {
        let is_answered = |view: &ProjectView| {
            let task = view.task(number);
            task.is_some_and(|one| {
                matches!(one.task.stage, TaskStage::Answered { .. })
                    && matches!(one.now, TaskNow::Open | TaskNow::AtRest)
            })
        };
        let view = self.once(is_answered).await;
        view.task(number)
            .expect("it is there")
            .task
            .as_ref()
            .clone()
    }

    pub async fn change(&self, number: u32) -> Result<Arc<Change>, TaskError> {
        let looked = self.work.ask(LookAtTask { number }).await;
        looked.expect("it answers").result
    }

    pub async fn settle(&self, number: u32, how: Settle) -> Result<Task, TaskError> {
        let settled = self.work.ask(SettleTask { number, how }).await;
        settled.expect("it answers").result
    }

    pub async fn stop(&self, number: u32) -> Result<Task, TaskError> {
        let stopped = self.work.ask(StopTask { number }).await;
        stopped.expect("it answers").result
    }

    pub async fn open(&self, number: u32) -> Result<TaskRuns, TaskError> {
        let agreed = false;
        let opened = self.work.ask(OpenTask { number, agreed }).await;
        opened.expect("it answers").result
    }

    pub async fn follow_up(&self, number: u32, words: &str) -> Result<(), TaskError> {
        let words = words.to_string();
        let agreed = false;
        let told = FollowUp {
            number,
            words,
            agreed,
        };
        self.work.ask(told).await.expect("it answers").result
    }

    pub async fn look(&self) -> ProjectView {
        let looked = self.work.ask(LookAtTasks).await;
        looked.expect("it answers").result.expect("it is read")
    }

    pub async fn ends(self) {
        self.work.ask(LeaveProject).await.expect("it answers");
        self.ai.shutdown().await.expect("it stops");
    }
}

pub const fn tokens(most: u64) -> Allowance {
    Allowance {
        microusd: None,
        tokens: Some(most),
    }
}

impl App {
    pub async fn hands_out(&self, words: &str) -> u32 {
        let task = self.hand_out(Some("builder"), words).await;
        task.expect("it is handed out").number
    }

    /// Why the last answer of a task failed.
    pub async fn failed(&self, number: u32) -> String {
        let why = |view: &ProjectView| match &view.task(number)?.task.stage {
            TaskStage::Failed { why } => Some(why.clone()),
            _ => None,
        };
        let view = self.once(|view| why(view).is_some()).await;
        why(&view).expect("it failed")
    }

    pub async fn gives(&self, number: u32, budget: Option<Allowance>) -> Task {
        let given = self.work.ask(SetTaskBudget { number, budget }).await;
        given.expect("it answers").result.expect("it is kept")
    }

    /// Writes something else into the project's file, and waits until who has
    /// its tasks has heard of it.
    pub async fn changes(&self, change: impl FnOnce(&mut ProjectFile)) {
        let looked = self.projects.ask(LookAtProjects).await;
        let found = looked.expect("it answers").now;
        let found = found.get("shop").expect("it is there").clone();
        let mut project = found.project.clone();
        change(&mut project);
        let text = project.written_into(&found.text).expect("written");
        let to = SaveProjectTo::Over(found.shown);
        let saved = self.projects.ask(SaveProject { to, text }).await;
        let saved = saved.expect("it answers").result.expect("it is saved");
        let is_heard = |view: &ProjectView| {
            let known = view.project.as_ref();
            known.is_some_and(|known| known.text == saved.text)
        };
        self.once(is_heard).await;
    }
}

/// The names of the places that changed, as a second agent is told them.
fn places_in(text: &str) -> impl Iterator<Item = &str> {
    let rows = text.lines().filter_map(|line| line.strip_prefix("- `"));
    rows.filter_map(|row| row.split('`').next())
}
