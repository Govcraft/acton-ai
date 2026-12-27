//! Keeping the files that a conversation's tools change.
//!
//! A scripted model writes real files in a scratch folder, and the list of
//! changes is asked for afterwards. The tool `run` stands for a command: it
//! may change any file, so nobody can say beforehand which.

mod mock_llm;

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use acton_ai::conversation::{Conversation, TurnOptions};
use acton_ai::kept_files::{
    CopyKept, FileNow, FileWas, ForgetKept, KeepFilesOf, KeepTurnFiles, KeptFiles, KeptFilesConfig,
    KeptFilesErrorKind, KeptFilesRemoved, LetGoOfFiles, ListChanges, NotKept, PutBack, Restored,
    TurnChanges, WhyLeft,
};
use acton_ai::memory::{
    CreateSession, DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig,
};
use acton_ai::prelude::*;
use acton_ai::session::back::undoable;
use acton_ai::tools::{MayChange, ToolExecutionFuture, ToolExecutorTrait};
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use tokio::sync::mpsc;

const PATIENCE: Duration = Duration::from_secs(20);

/// A workspace, a folder for what is kept, and a runtime whose model plays
/// a script.
struct Fixture {
    ai: ActonAI,
    /// Answers for as long as it is held.
    _server: MockServer,
    folder: tempfile::TempDir,
}

fn write(path: &str, content: &str) -> Round {
    let arguments = json!({"path": path, "content": content});
    Round::tool_call("call_w", "write_file", arguments)
}

fn edit(path: &str, old: &str, new: &str) -> Round {
    let arguments = json!({"path": path, "old_string": old, "new_string": new});
    Round::tool_call("call_e", "edit_file", arguments)
}

/// A command that writes `content` to `path`.
fn run(path: &str, content: &str) -> Round {
    Round::tool_call("call_r", "run", json!({"path": path, "content": content}))
}

fn repeatable(name: &str) -> ToolDefinition {
    let mut definition = ToolDefinition::new(name, "For this test", json!({"type": "object"}));
    definition.idempotent = true;
    definition
}

/// A program's own tool, which writes one whole file and says which.
#[derive(Debug)]
struct Whole(PathBuf);

impl ToolExecutorTrait for Whole {
    fn execute(&self, _args: Value) -> ToolExecutionFuture {
        let file = self.0.join("a.txt");
        Box::pin(async move {
            std::fs::write(file, "saved").expect("the tool writes");
            Ok(json!("saved"))
        })
    }

    fn may_change(&self, _args: &Value) -> MayChange {
        MayChange::File(self.0.join("a.txt"))
    }
}

/// One that only looks, and doesn't say so.
#[derive(Debug)]
struct Look;

impl ToolExecutorTrait for Look {
    fn execute(&self, _args: Value) -> ToolExecutionFuture {
        Box::pin(async { Ok(json!("seen")) })
    }
}

fn done() -> Round {
    Round::text("done")
}

impl Fixture {
    async fn new(script: Vec<Round>) -> Self {
        let folder = tempfile::tempdir().expect("a scratch folder");
        let work = folder.path().join("work");
        std::fs::create_dir(&work).expect("a workspace");
        let server = MockServer::start(script).await;
        let definition = ToolDefinition::new("run", "Runs", json!({"type": "object"}));
        let there = work.clone();
        let ai = ActonAI::builder()
            .app_name("kept-files")
            .provider(ProviderConfig::openai_compatible(
                server.base_url().to_string(),
                "mock-model",
            ))
            .workspace(&work)
            .with_builtin_tools(&["write_file", "edit_file", "read_file"])
            .with_tool(definition, move |args: Value| {
                let there = there.clone();
                async move {
                    if let Some(path) = args["remove"].as_str() {
                        std::fs::remove_file(there.join(path)).expect("it goes");
                        return Ok(json!("ran"));
                    }
                    let path = there.join(args["path"].as_str().unwrap_or_default());
                    let content = args["content"].as_str().unwrap_or_default();
                    std::fs::write(path, content).expect("the command writes");
                    Ok(json!("ran"))
                }
            })
            .with_tool_executor(repeatable("save"), Whole(work.clone()))
            .with_tool_executor(repeatable("look"), Look)
            .launch()
            .await
            .expect("it launches");
        Self {
            ai,
            _server: server,
            folder,
        }
    }

    fn config(&self) -> KeptFilesConfig {
        KeptFilesConfig::new(self.kept_folder())
    }

    fn kept_folder(&self) -> PathBuf {
        self.folder.path().join("kept")
    }

    fn file(&self, name: &str) -> PathBuf {
        let work = self.folder.path().join("work");
        std::fs::canonicalize(work).expect("a workspace").join(name)
    }

    fn put(&self, name: &str, content: impl AsRef<[u8]>) {
        std::fs::write(self.file(name), content).expect("it is written");
    }

    async fn chat(&self) -> Chat {
        self.chat_with(self.config()).await
    }

    async fn chat_with(&self, config: KeptFilesConfig) -> Chat {
        let kept = KeptFiles::start(self.ai.runtime(), config).await;
        let conversation = self.ai.conversation().build().await;
        let chat = Chat { kept, conversation };
        chat.keep(chat.conversation.id()).await.expect("it opens");
        chat
    }
}

struct Chat {
    kept: ActorHandle,
    conversation: Conversation,
}

impl Chat {
    async fn keep(&self, conversation: &ConversationId) -> Result<(), KeptFilesErrorKind> {
        let asked = KeepFilesOf::new(conversation.clone());
        let opened = self.kept.ask(asked).await.expect("an answer");
        opened.result.map_err(|error| error.kind)
    }

    async fn turn(&self) -> TurnId {
        let turn = TurnId::new();
        let begin = KeepTurnFiles::new(self.conversation.id().clone(), turn.clone());
        let ready = self.kept.ask(begin).await.expect("an answer");
        let options = TurnOptions::new()
            .turn_id(turn.clone())
            .keep_files(&ready.result.expect("it is kept"));
        let answer = self.conversation.send_with("go", options).await;
        assert_eq!(answer.expect("the turn ends").text, "done");
        turn
    }

    async fn changes(&self) -> Vec<TurnChanges> {
        self.changes_of(self.conversation.id()).await
    }

    async fn changes_of(&self, conversation: &ConversationId) -> Vec<TurnChanges> {
        let asked = ListChanges::new(conversation.clone());
        let listed = self.kept.ask(asked).await.expect("an answer");
        listed.result.expect("they are listed")
    }

    /// The one file on the list for the turn at `index`.
    async fn only(&self, index: usize) -> (FileWas, FileNow) {
        let changes = self.changes().await;
        let [file] = changes[index].files.as_slice() else {
            panic!("one file: {changes:?}");
        };
        (file.was, file.now)
    }

    /// Waits until the list is as `want` says.
    async fn until(&self, want: impl Fn(&[TurnChanges]) -> bool) -> Vec<TurnChanges> {
        tokio::time::timeout(PATIENCE, async {
            loop {
                let changes = self.changes().await;
                if want(&changes) {
                    return changes;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("it comes to that")
    }

    async fn put_back(&self, back: PutBack) -> Restored {
        let answer = self.kept.ask(back).await.expect("an answer");
        answer.result.expect("it is tried")
    }

    /// Going back to before `turn`.
    fn before(&self, turn: &TurnId) -> PutBack {
        PutBack::new(self.conversation.id().clone(), turn.clone())
    }

    async fn let_go(&self) {
        let asked = LetGoOfFiles::new(self.conversation.id().clone());
        self.kept.ask(asked).await.expect("an answer");
    }
}

/// How many contents are kept for a conversation.
fn copies(kept: &Path, conversation: &ConversationId) -> usize {
    std::fs::read_dir(kept.join(conversation.to_string()).join("contents"))
        .map_or(0, Iterator::count)
}

// -- What the list says ----------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_turn_lists_the_files_its_tools_wrote() {
    let fixture = Fixture::new(vec![
        edit("old.txt", "one", "two"),
        write("new.txt", "fresh"),
        done(),
        edit("old.txt", "two", "three"),
        done(),
        done(),
    ])
    .await;
    fixture.put("old.txt", "one");
    let chat = fixture.chat().await;
    let turns = [chat.turn().await, chat.turn().await, chat.turn().await];

    let changes = chat.changes().await;

    let listed: Vec<_> = changes.iter().map(|change| change.turn.clone()).collect();
    assert_eq!(listed, turns);
    let files: Vec<_> = changes[0]
        .files
        .iter()
        .map(|file| (file.path.clone(), file.was, file.now))
        .collect();
    assert_eq!(
        files,
        [
            (fixture.file("old.txt"), FileWas::There, FileNow::AsLeft),
            (fixture.file("new.txt"), FileWas::Absent, FileNow::AsLeft),
        ]
    );
    assert_eq!(changes[1].files.len(), 1);
    // The last turn wrote nothing, which is not the same as not knowing.
    assert!(changes[2].files.is_empty());
    assert_eq!(changes[2].others, 0);
    // "one" and "two". What a tool wrote last is on the disk, not kept.
    let conversation = chat.conversation.id();
    assert_eq!(copies(&fixture.kept_folder(), conversation), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_after_an_edit_is_told_from_somebody_else() {
    let fixture = Fixture::new(vec![
        edit("a.txt", "one", "two"),
        run("a.txt", "TWO"),
        run("elsewhere.txt", "?"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    chat.turn().await;

    let after_command = chat.only(0).await;
    let others = chat.changes().await[0].others;
    fixture.put("a.txt", "mine");
    let after_person = chat.only(0).await;
    std::fs::remove_file(fixture.file("a.txt")).expect("it goes");
    let after_removal = chat.only(0).await;

    assert_eq!(after_command, (FileWas::There, FileNow::CommandToo));
    assert_eq!(others, 2);
    assert_eq!(after_person.1, FileNow::ChangedSince);
    assert_eq!(after_removal.1, FileNow::Gone);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_between_two_writes_by_the_model_is_not_forgotten() {
    let fixture = Fixture::new(vec![
        write("a.txt", "model"),
        done(),
        write("a.txt", "model again"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    chat.turn().await;
    fixture.put("a.txt", "the person's work");
    chat.turn().await;

    // Going back over both would lose what the person wrote in between.
    assert_eq!(chat.only(0).await.1, FileNow::ChangedSince);
    // Going back over the second gives it back.
    assert_eq!(chat.only(1).await.1, FileNow::AsLeft);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_is_what_it_was_is_left_out() {
    let fixture = Fixture::new(vec![
        write("a.txt", "two"),
        write("b.txt", "made"),
        done(),
        write("a.txt", "one"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    chat.turn().await;
    chat.turn().await;
    std::fs::remove_file(fixture.file("b.txt")).expect("it goes");

    let changes = chat.changes().await;

    assert!(changes[0].files.is_empty(), "{changes:?}");
    assert_eq!(changes[1].files.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_large_file_is_changed_and_listed_as_not_kept() {
    let fixture = Fixture::new(vec![write("big.bin", "small now"), done()]).await;
    fixture.put("big.bin", vec![b'x'; 1024 * 1024 + 1]);
    let config = fixture.config().with_file_limit_mb(1);
    let chat = fixture.chat_with(config).await;
    chat.turn().await;

    let written = std::fs::read_to_string(fixture.file("big.bin"));
    assert_eq!(written.expect("it is there"), "small now");
    assert_eq!(chat.only(0).await.1, FileNow::NotKept(NotKept::TooLarge));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_that_was_refused_changes_nothing_on_the_list() {
    let outside = "/nowhere/at/all.txt";
    let fixture = Fixture::new(vec![
        write(outside, "no"),
        edit("a.txt", "not in it", "x"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    chat.turn().await;

    let changes = chat.changes().await;
    assert!(changes[0].files.is_empty(), "{changes:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_an_agent_writes_belongs_to_the_turn_that_asked() {
    let fixture = Fixture::new(vec![
        Round::tool_call("call_d", "helper", json!({"task": "write it"})),
        write("a.txt", "the agent's"),
        Round::text("written"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let config = AgentConfig::new("You help.")
        .with_name("helper")
        .with_tools(&["write_file"]);
    let agent = Agent::create(&fixture.ai, config).expect("an agent");
    let agent = agent.start().await;
    let mut chat = fixture.chat().await;
    chat.conversation = fixture
        .ai
        .conversation()
        .with_delegate(Delegate::new("helper", "Ask the helper.", &agent))
        .expect("a delegate")
        .build()
        .await;
    chat.keep(chat.conversation.id()).await.expect("it opens");
    chat.turn().await;

    assert_eq!(chat.only(0).await, (FileWas::There, FileNow::AsLeft));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tool_that_is_safe_to_repeat_can_still_name_a_file() {
    let fixture = Fixture::new(vec![
        Round::tool_call("call_s", "save", json!({})),
        Round::tool_call("call_l", "look", json!({})),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    chat.turn().await;

    assert_eq!(chat.only(0).await, (FileWas::There, FileNow::AsLeft));
    // One that says nothing is taken to look only.
    assert_eq!(chat.changes().await[0].others, 0);
}

// -- Putting files back ----------------------------------------------------

impl Fixture {
    fn read(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.file(name)).ok()
    }
}

fn paths(restored: &Restored) -> Vec<(PathBuf, FileNow)> {
    let files = restored.put_back.iter();
    files.map(|file| (file.path.clone(), file.found)).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn going_back_puts_files_back_and_can_be_undone() {
    let fixture = Fixture::new(vec![
        write("a.txt", "two"),
        write("new/b.txt", "made"),
        done(),
        write("a.txt", "three"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let turns = [chat.turn().await, chat.turn().await];

    let restored = chat.put_back(chat.before(&turns[0])).await;

    assert_eq!(
        paths(&restored),
        [
            (fixture.file("a.txt"), FileNow::AsLeft),
            (fixture.file("new/b.txt"), FileNow::AsLeft),
        ]
    );
    assert!(restored.left.is_empty());
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    assert_eq!(fixture.read("new/b.txt"), None);
    let changes = chat.changes().await;
    assert!(changes[0].files.is_empty(), "nothing is left to put back");
    let undo = restored.undo.expect("it can be undone");
    assert_eq!((&changes[2].turn, changes[2].going_back), (&undo, true));

    let undone = chat.put_back(chat.before(&undo)).await;

    assert_eq!(undone.put_back.len(), 2);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("three"));
    assert_eq!(fixture.read("new/b.txt").as_deref(), Some("made"));
    // As if nobody had gone back.
    assert_eq!(chat.changes().await[0].files.len(), 2);
    let names = std::fs::read_dir(fixture.file("")).expect("a folder");
    assert_eq!(names.count(), 2, "no file of ours stays behind");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn going_back_takes_a_commands_change_along_and_says_so() {
    let fixture = Fixture::new(vec![write("a.txt", "two"), run("a.txt", "TWO"), done()]).await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let turn = chat.turn().await;

    let restored = chat.put_back(chat.before(&turn)).await;

    let expected = [(fixture.file("a.txt"), FileNow::CommandToo)];
    assert_eq!(paths(&restored), expected);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    // It may have been the person's work, so it has to come back.
    let undo = restored.undo.expect("it can be undone");
    chat.put_back(chat.before(&undo)).await;
    assert_eq!(fixture.read("a.txt").as_deref(), Some("TWO"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_a_command_removed_comes_back() {
    let remove = Round::tool_call("call_r", "run", json!({"remove": "a.txt"}));
    let fixture = Fixture::new(vec![write("a.txt", "two"), remove, done()]).await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let turn = chat.turn().await;
    assert_eq!(fixture.read("a.txt"), None);

    let restored = chat.put_back(chat.before(&turn)).await;

    let expected = [(fixture.file("a.txt"), FileNow::CommandToo)];
    assert_eq!(paths(&restored), expected);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_somebody_else_changed_goes_back_only_when_named_as_it_is() {
    let fixture = Fixture::new(vec![
        write("a.txt", "two"),
        write("in/b.txt", "two"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    std::fs::create_dir(fixture.file("in")).expect("a folder");
    fixture.put("in/b.txt", "one");
    let chat = fixture.chat().await;
    let turn = chat.turn().await;
    fixture.put("a.txt", "mine");
    std::fs::remove_dir_all(fixture.file("in")).expect("it goes");
    let (a, b) = (fixture.file("a.txt"), fixture.file("in/b.txt"));

    let unnamed = chat.put_back(chat.before(&turn)).await;

    assert!(unnamed.put_back.is_empty() && unnamed.undo.is_none());
    assert_eq!(
        unnamed.left,
        [
            (a.clone(), WhyLeft::ChangedSince),
            (b.clone(), WhyLeft::Gone)
        ]
    );
    assert_eq!(chat.changes().await.len(), 1, "nothing happened");

    // The person ticks both, and goes on typing in one of them.
    let shown = chat.changes().await[0].files.clone();
    let named = || chat.before(&turn).and(&shown[0]).and(&shown[1]);
    fixture.put("a.txt", "mine, longer");
    let too_late = chat.put_back(named()).await;

    assert_eq!(paths(&too_late), [(b, FileNow::Gone)]);
    assert_eq!(too_late.left, [(a.clone(), WhyLeft::ChangedAgain)]);
    assert_eq!(fixture.read("in/b.txt").as_deref(), Some("one"));
    assert_eq!(fixture.read("a.txt").as_deref(), Some("mine, longer"));

    fixture.put("a.txt", "mine");
    let restored = chat.put_back(named()).await;
    assert_eq!(paths(&restored), [(a, FileNow::ChangedSince)]);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    let undo = restored.undo.expect("it can be undone");
    chat.put_back(chat.before(&undo)).await;
    assert_eq!(fixture.read("a.txt").as_deref(), Some("mine"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_was_not_kept_stays() {
    let fixture = Fixture::new(vec![write("big.bin", "small now"), done()]).await;
    fixture.put("big.bin", vec![b'x'; 1024 * 1024 + 1]);
    let config = fixture.config().with_file_limit_mb(1);
    let chat = fixture.chat_with(config).await;
    let turn = chat.turn().await;

    let restored = chat.put_back(chat.before(&turn)).await;

    let why = WhyLeft::NotKept(NotKept::TooLarge);
    assert_eq!(restored.left, [(fixture.file("big.bin"), why)]);
    assert_eq!(fixture.read("big.bin").as_deref(), Some("small now"));
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn going_back_keeps_permissions_and_follows_no_link() {
    use std::os::unix::fs::PermissionsExt as _;
    let fixture = Fixture::new(vec![
        write("run.sh", "two"),
        write("in/a.txt", "two"),
        done(),
    ])
    .await;
    fixture.put("run.sh", "one");
    let mode = std::fs::Permissions::from_mode(0o750);
    std::fs::set_permissions(fixture.file("run.sh"), mode).expect("it is set");
    std::fs::create_dir(fixture.file("in")).expect("a folder");
    fixture.put("in/a.txt", "one");
    let chat = fixture.chat().await;
    let turn = chat.turn().await;
    // The folder is somewhere else now, and a link leads there.
    let elsewhere = fixture.folder.path().join("elsewhere");
    std::fs::rename(fixture.file("in"), &elsewhere).expect("it moves");
    std::os::unix::fs::symlink(&elsewhere, fixture.file("in")).expect("a link");

    let restored = chat.put_back(chat.before(&turn)).await;

    assert_eq!(
        restored.left,
        [(fixture.file("in/a.txt"), WhyLeft::ThroughALink)]
    );
    let there = std::fs::read_to_string(elsewhere.join("a.txt"));
    assert_eq!(there.expect("it is there"), "two");
    assert_eq!(fixture.read("run.sh").as_deref(), Some("one"));
    let about = std::fs::metadata(fixture.file("run.sh")).expect("it is there");
    assert_eq!(about.permissions().mode() & 0o777, 0o750);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_goes_back_while_a_turn_can_change_files() {
    let fixture = Fixture::new(vec![write("a.txt", "two"), done()]).await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let first = chat.turn().await;
    let running = TurnId::new();
    let begin = KeepTurnFiles::new(chat.conversation.id().clone(), running.clone());
    let held = chat.kept.ask(begin).await.expect("an answer");
    let back = || chat.kept.ask(chat.before(&first));

    let refused = back().await.expect("an answer").result;
    drop(held);
    let unknown = chat.kept.ask(chat.before(&TurnId::new())).await;
    let done = back().await.expect("an answer").result;

    let kind = refused.expect_err("a turn runs").kind;
    assert_eq!(kind, KeptFilesErrorKind::TurnRunning { turn: running });
    let kind = unknown
        .expect("an answer")
        .result
        .expect_err("no turn")
        .kind;
    assert!(matches!(kind, KeptFilesErrorKind::TurnNotKept { .. }));
    assert_eq!(done.expect("it is over").put_back.len(), 1);
}

// -- When keeping fails ----------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_goes_on_when_nobody_keeps_its_files_any_more() {
    let fixture = Fixture::new(vec![write("a.txt", "two"), run("b.txt", "b"), done()]).await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let turn = TurnId::new();
    let begin = KeepTurnFiles::new(chat.conversation.id().clone(), turn.clone());
    let ready = chat.kept.ask(begin).await.expect("an answer");
    let options = TurnOptions::new()
        .turn_id(turn)
        .keep_files(&ready.result.expect("it is kept"));
    chat.kept.stop().await.expect("it stops");

    let answer = chat.conversation.send_with("go", options);
    let answer = tokio::time::timeout(Duration::from_secs(15), answer).await;

    let answer = answer.expect("it does not hang").expect("the turn ends");
    assert_eq!(answer.text, "done");
    let written = std::fs::read_to_string(fixture.file("a.txt"));
    assert_eq!(written.expect("it is there"), "two");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_conversation_is_kept_by_one_at_a_time() {
    let fixture = Fixture::new(vec![write("a.txt", "x"), done()]).await;
    let chat = fixture.chat().await;
    let other = KeptFiles::start(fixture.ai.runtime(), fixture.config()).await;
    let keep = || other.ask(KeepFilesOf::new(chat.conversation.id().clone()));
    let conversation = chat.conversation.id().clone();

    let refused = keep().await.expect("an answer").result;
    // One that nobody keeps can't be given a turn.
    let turn = KeepTurnFiles::new(conversation.clone(), TurnId::new());
    let no_turn = other.ask(turn).await.expect("an answer").result;
    chat.turn().await;
    chat.let_go().await;
    let opened = keep().await.expect("an answer").result;

    let kind = refused.expect_err("it is open").kind;
    let expected = conversation.clone();
    assert_eq!(
        kind,
        KeptFilesErrorKind::OpenElsewhere {
            conversation: expected
        }
    );
    let kind = no_turn.expect_err("it is not kept").kind;
    assert_eq!(kind, KeptFilesErrorKind::NotOpen { conversation });
    opened.expect("it is free");
    // The list can be read by whoever has not opened it.
    assert_eq!(chat.changes().await.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_conversation_without_a_turn_leaves_nothing() {
    let fixture = Fixture::new(vec![]).await;
    let chat = fixture.chat().await;
    let folder = fixture
        .kept_folder()
        .join(chat.conversation.id().to_string());
    assert!(folder.is_dir());

    chat.let_go().await;

    assert!(!folder.exists());
}

// -- Room ------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_oldest_turns_lose_their_copies_first() {
    let script = (0..4).flat_map(|_| [write("a.bin", "small"), done()]);
    let fixture = Fixture::new(script.collect()).await;
    let chat = fixture.chat_with(fixture.config().with_limit_mb(1)).await;
    let mut turns = Vec::new();
    for letter in *b"abcd" {
        // Two of them are more than the limit.
        fixture.put("a.bin", vec![letter; 700 * 1024]);
        turns.push(chat.turn().await);
    }
    // Room is made as a turn begins, and never at the cost of the last.
    let begin = KeepTurnFiles::new(chat.conversation.id().clone(), TurnId::new());
    chat.kept.ask(begin).await.expect("an answer");

    let changes = chat.until(|changes| changes.len() == 2).await;

    assert_eq!(changes[0].turn, turns[3]);
    assert_eq!(
        copies(&fixture.kept_folder(), chat.conversation.id()),
        1,
        "the contents go with their turns"
    );
}

// -- Branches --------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_branch_takes_over_the_turns_it_has() {
    let fixture = Fixture::new(vec![
        write("a.txt", "two"),
        done(),
        write("a.txt", "three"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let first = chat.turn().await;
    chat.turn().await;
    let (from, to) = (chat.conversation.id().clone(), ConversationId::new());
    let copy = || {
        let copy = CopyKept::new(from.clone(), to.clone(), [first.clone()]);
        chat.kept.ask(copy)
    };

    let too_early = copy().await.expect("an answer").result;
    chat.keep(&to).await.expect("it opens");
    let copied = copy().await.expect("an answer").result;
    let again = copy().await.expect("an answer").result;
    let forgotten = chat.kept.ask(ForgetKept::new(from.clone())).await;

    too_early.expect_err("nobody keeps it");
    assert_eq!((copied, again), (Ok(1), Ok(0)));
    assert_eq!(forgotten.expect("an answer").result, Ok(2));
    assert!(chat.changes().await.is_empty());
    let changes = chat.changes_of(&to).await;
    assert_eq!(changes.len(), 1);
    // The second turn is not on this list, so its change is nobody's.
    assert_eq!(changes[0].files[0].now, FileNow::ChangedSince);
    assert_eq!(copies(&fixture.kept_folder(), &to), 1);
}

/// The files are the same for the chat that went back and the one that goes
/// on, so either can undo it, and the other then has nothing to undo.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_branch_undoes_the_going_back_it_came_from() {
    let fixture = Fixture::new(vec![
        write("a.txt", "two"),
        done(),
        write("a.txt", "three"),
        write("b.txt", "new"),
        done(),
    ])
    .await;
    fixture.put("a.txt", "one");
    let chat = fixture.chat().await;
    let first = chat.turn().await;
    let second = chat.turn().await;
    let undo = chat.put_back(chat.before(&second)).await.undo;
    let undo = undo.expect("two files went back");
    let (from, to) = (chat.conversation.id().clone(), ConversationId::new());
    chat.keep(&to).await.expect("it opens");
    let copy = CopyKept::new(from, to.clone(), [first.clone(), undo.clone()]);
    let copied = chat.kept.ask(copy).await.expect("an answer").result;
    assert_eq!(copied, Ok(2));

    // What the going back wrote is not somebody else's change, and the file
    // it removed is none of the first turn's.
    let (a, b) = (fixture.file("a.txt"), fixture.file("b.txt"));
    let changes = chat.changes_of(&to).await;
    let left: Vec<_> = changes[0].files.iter().map(|file| file.now).collect();
    assert_eq!(left, [FileNow::AsLeft]);
    assert_eq!(undoable(&changes).map(|last| &last.turn), Some(&undo));

    let restored = chat.put_back(PutBack::new(to.clone(), undo)).await;
    assert_eq!(restored.put_back.len(), 2, "{restored:?}");
    assert_eq!(fixture.read("a.txt").as_deref(), Some("three"));
    assert_eq!(fixture.read("b.txt").as_deref(), Some("new"));

    // The chat that went back has nothing left to undo, and knows its own
    // work when it sees it.
    let here = chat.changes().await;
    assert_eq!(undoable(&here), None);
    assert!(here[1].files.iter().all(|file| file.now == FileNow::AsLeft));

    // So does the branch, also of the turn that it never had.
    let further = chat.put_back(PutBack::new(to, first)).await;
    let expected = [(a, FileNow::AsLeft), (b, FileNow::AsLeft)];
    assert_eq!(paths(&further), expected);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    assert_eq!(fixture.read("b.txt"), None);
}

/// The person names a file that they had changed, and it goes back. What is
/// there then is the chat's work again, and goes back further unasked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_a_going_back_wrote_goes_back_further_without_being_named() {
    let fixture = Fixture::new(vec![
        write("a.txt", "one"),
        done(),
        write("a.txt", "two"),
        done(),
    ])
    .await;
    let chat = fixture.chat().await;
    let first = chat.turn().await;
    let second = chat.turn().await;
    fixture.put("a.txt", "mine");
    let shown = chat.changes().await[1].files[0].clone();
    chat.put_back(chat.before(&second).and(&shown)).await;
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));

    let further = chat.put_back(chat.before(&first)).await;

    let expected = [(fixture.file("a.txt"), FileNow::AsLeft)];
    assert_eq!(paths(&further), expected, "{further:?}");
    assert_eq!(fixture.read("a.txt"), None);
}

/// Going back can write what somebody else had put there. That is still
/// theirs, and so it is after it was undone and done again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn somebody_elses_change_stays_theirs_when_a_going_back_restores_it() {
    let fixture = Fixture::new(vec![
        write("a.txt", "one"),
        done(),
        write("a.txt", "two"),
        done(),
    ])
    .await;
    let chat = fixture.chat().await;
    chat.turn().await;
    fixture.put("a.txt", "mine");
    let mut back = chat.turn().await;
    for wanted in ["mine", "two", "mine"] {
        let restored = chat.put_back(chat.before(&back)).await;
        assert_eq!(fixture.read("a.txt").as_deref(), Some(wanted));
        assert_eq!(chat.only(0).await.1, FileNow::ChangedSince, "{wanted}");
        back = restored.undo.expect("it went back");
    }
}

/// Three turns: one makes `a.txt`, one changes it and makes `b.txt`, and one
/// changes it again and makes `c.txt`.
async fn three_turns() -> (Fixture, Chat, [TurnId; 3]) {
    let fixture = Fixture::new(vec![
        write("a.txt", "one"),
        done(),
        write("a.txt", "two"),
        write("b.txt", "new"),
        done(),
        write("a.txt", "three"),
        write("c.txt", "newer"),
        done(),
    ])
    .await;
    let chat = fixture.chat().await;
    let turns = [chat.turn().await, chat.turn().await, chat.turn().await];
    (fixture, chat, turns)
}

/// After going back far, a person can go to a later message. The files are
/// then as they were before that one, and what the first going back did is
/// nobody else's change.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_going_back_can_be_to_a_later_turn() {
    let (fixture, chat, [_, second, third]) = three_turns().await;
    let [a, b] = [fixture.file("a.txt"), fixture.file("b.txt")];
    chat.put_back(chat.before(&second)).await;
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    assert_eq!(fixture.read("b.txt"), None);

    let promised = chat.changes().await[2].with_later.clone();
    let promised: Vec<_> = promised
        .into_iter()
        .map(|file| (file.path, file.now))
        .collect();
    let restored = chat.put_back(chat.before(&third)).await;

    let expected = [(a, FileNow::AsLeft), (b, FileNow::AsLeft)];
    assert_eq!(paths(&restored), expected, "{restored:?}");
    assert_eq!(promised, expected);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("two"));
    assert_eq!(fixture.read("b.txt").as_deref(), Some("new"));
    assert_eq!(fixture.read("c.txt"), None);

    // And back to the earlier one, and all of it undone, step by step.
    let far = chat.put_back(chat.before(&second)).await;
    assert_eq!(paths(&far), expected, "{far:?}");
    for (back, a) in [(far, "two"), (restored, "one")] {
        let undone = chat
            .put_back(chat.before(&back.undo.expect("it went back")))
            .await;
        assert!(undone.left.is_empty(), "{undone:?}");
        assert_eq!(fixture.read("a.txt").as_deref(), Some(a));
    }
}

/// What a person changed after a going back is theirs, and so is what they
/// had put there after the turn that the files would go to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_persons_change_is_told_from_what_a_going_back_wrote() {
    let (fixture, chat, [_, second, third]) = three_turns().await;
    chat.put_back(chat.before(&second)).await;
    fixture.put("a.txt", "mine");

    let restored = chat.put_back(chat.before(&third)).await;

    let left = [(fixture.file("a.txt"), WhyLeft::ChangedSince)];
    assert_eq!(restored.left, left);
    assert_eq!(fixture.read("a.txt").as_deref(), Some("mine"));
    assert_eq!(fixture.read("b.txt").as_deref(), Some("new"));

    let fixture = Fixture::new(vec![
        write("a.txt", "one"),
        done(),
        write("a.txt", "two"),
        done(),
        write("a.txt", "three"),
        done(),
        write("a.txt", "four"),
        done(),
    ])
    .await;
    let chat = fixture.chat().await;
    for _ in 0..3 {
        chat.turn().await;
    }
    // By hand they make it what an earlier turn had made of it.
    fixture.put("a.txt", "one");
    let last = chat.turn().await;
    chat.put_back(chat.before(&last)).await;
    assert_eq!(fixture.read("a.txt").as_deref(), Some("one"));
    let listed = &chat.changes().await[2].with_later;
    let listed: Vec<_> = listed.iter().map(|file| file.now).collect();
    assert_eq!(listed, [FileNow::ChangedSince]);
}

// -- With the session ------------------------------------------------------

struct Saved {
    store: ActorHandle,
    database: PathBuf,
}

impl Saved {
    async fn new(fixture: &Fixture, name: &str) -> Self {
        Self::on(fixture.ai.runtime(), fixture.folder.path().join(name)).await
    }

    async fn on(runtime: &ActorRuntime, database: PathBuf) -> Self {
        let mut runtime = runtime.clone();
        let store = MemoryStore::spawn(&mut runtime).await;
        let config = PersistenceConfig::new(database.to_string_lossy());
        let started = store.ask(InitMemoryStore { config }).await;
        started.expect("an answer").result.expect("it opens");
        Self { store, database }
    }

    async fn session(&self, name: &str) -> ConversationId {
        let create = CreateSession::named(name, AgentId::new());
        let created = self.store.ask(create).await.expect("an answer");
        created.result.expect("it is created")
    }

    async fn delete(&self, name: &str) {
        let name = name.to_string();
        let deleted = self.store.ask(DeleteSession { name }).await;
        deleted.expect("an answer").result.expect("it is deleted");
    }

    /// Keeps files as a program with this database does, and has each of
    /// `conversations` begin a turn.
    async fn program(&self, fixture: &Fixture, conversations: &[&ConversationId]) -> ActorHandle {
        let config = fixture
            .config()
            .with_sessions_in(&self.store, &self.database);
        let kept = KeptFiles::start(fixture.ai.runtime(), config).await;
        for conversation in conversations {
            let id = (*conversation).clone();
            let opened = kept.ask(KeepFilesOf::new(id.clone())).await;
            opened.expect("an answer").result.expect("it opens");
            let ready = kept.ask(KeepTurnFiles::new(id, TurnId::new())).await;
            ready.expect("an answer").result.expect("it is kept");
        }
        kept
    }
}

#[acton_actor]
struct Listener {
    tell: Option<mpsc::UnboundedSender<KeptFilesRemoved>>,
}

async fn removals(ai: &ActonAI) -> mpsc::UnboundedReceiver<KeptFilesRemoved> {
    let (tell, heard) = mpsc::unbounded_channel();
    let mut listener = ai.runtime().clone().new_actor::<Listener>();
    listener.model.tell = Some(tell);
    listener.act_on_sync::<KeptFilesRemoved>(|actor, ctx| {
        if let Some(tell) = &actor.model.tell {
            let _ = tell.send(ctx.message().clone());
        }
    });
    listener.handle().subscribe::<KeptFilesRemoved>().await;
    listener.start().await;
    heard
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_kept_goes_with_its_session() {
    let fixture = Fixture::new(vec![]).await;
    let saved = Saved::new(&fixture, "chats.db").await;
    let (open, closed) = (saved.session("open").await, saved.session("closed").await);
    let kept = saved.program(&fixture, &[&open, &closed]).await;
    let let_go = kept.ask(LetGoOfFiles::new(closed.clone())).await;
    let_go.expect("an answer");
    let mut heard = removals(&fixture.ai).await;

    for (name, conversation) in [("open", open), ("closed", closed)] {
        let folder = fixture.kept_folder().join(conversation.to_string());
        assert!(folder.is_dir());
        saved.delete(name).await;
        let removed = tokio::time::timeout(PATIENCE, heard.recv()).await;
        let removed = removed.expect("in time").expect("it is said");
        assert_eq!(removed.conversation, conversation);
        assert_eq!(removed.result, Ok(1));
        assert!(!folder.exists());
    }
}

/// Has what is kept of `conversation` look as if it was kept two days ago.
fn two_days_ago(kept: &Path, conversation: &ConversationId) {
    let then = SystemTime::now() - Duration::from_secs(2 * 24 * 60 * 60);
    for name in ["changes.jsonl", "of.json"] {
        let file = kept.join(conversation.to_string()).join(name);
        if file.exists() {
            let file = std::fs::File::options().write(true).open(file);
            let set = file.expect("it opens").set_modified(then);
            set.expect("its time can be set");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_leaves_a_chat_that_may_not_be_saved_yet() {
    let fixture = Fixture::new(vec![]).await;
    let saved = Saved::new(&fixture, "chats.db").await;
    let (new, old) = (ConversationId::new(), ConversationId::new());
    let engine = saved.program(&fixture, &[&new, &old]).await;
    engine.stop().await.expect("it stops");
    two_days_ago(&fixture.kept_folder(), &old);

    // An app starts its next engine before it saves the chat's first turn.
    let next = saved.program(&fixture, &[]).await;
    let folder = |id: &ConversationId| fixture.kept_folder().join(id.to_string());
    tokio::time::timeout(PATIENCE, async {
        while folder(&old).exists() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("what is old goes");
    // The end of the actor waits for the whole pass.
    next.stop().await.expect("it stops");

    assert!(folder(&new).join("changes.jsonl").is_file());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_removes_only_what_its_own_database_lost() {
    let fixture = Fixture::new(vec![]).await;
    let ours = Saved::new(&fixture, "ours.db").await;
    let theirs = Saved::new(&fixture, "theirs.db").await;
    let (gone, stays) = (ours.session("gone").await, ours.session("stays").await);
    let (other, unsaved) = (theirs.session("other").await, ConversationId::new());
    let nameless = ConversationId::new();
    let still_open = ConversationId::new();

    let program = ours.program(&fixture, &[&gone, &stays]).await;
    let another = theirs.program(&fixture, &[&other]).await;
    let plain = KeptFiles::start(fixture.ai.runtime(), fixture.config()).await;
    for (kept, conversation) in [(&plain, &nameless), (&program, &unsaved)] {
        let opened = kept.ask(KeepFilesOf::new(conversation.clone())).await;
        opened.expect("an answer").result.expect("it opens");
        let begin = KeepTurnFiles::new(conversation.clone(), TurnId::new());
        let ready = kept.ask(begin).await.expect("an answer");
        ready.result.expect("it is kept");
    }
    for kept in [program, another, plain] {
        kept.stop().await.expect("it stops");
    }
    // A chat in another program that has not saved its session yet.
    let _busy = ours.program(&fixture, &[&still_open]).await;
    // In a runtime of its own, where nobody who keeps files hears of it.
    let (_host, elsewhere) = ActorHost::launch().await.expect("the actors start");
    let beside = Saved::on(&elsewhere, ours.database.clone()).await;
    beside.delete("gone").await;

    for conversation in [&gone, &stays, &other, &unsaved, &nameless, &still_open] {
        two_days_ago(&fixture.kept_folder(), conversation);
    }
    let there = |conversation: &ConversationId| {
        let folder = fixture.kept_folder().join(conversation.to_string());
        folder.is_dir()
    };
    assert!(there(&gone));
    let _again = ours.program(&fixture, &[]).await;
    tokio::time::timeout(PATIENCE, async {
        while there(&gone) || there(&unsaved) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("what has no session goes");

    assert!(there(&stays));
    assert!(there(&other), "it belongs to another database");
    assert!(there(&nameless), "nobody knows whose it is");
    assert!(there(&still_open), "somebody has it open");
}
