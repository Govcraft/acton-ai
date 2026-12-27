//! A plain `chat` opens the chat of the project it is started in.
//!
//! Before this, every `acton-ai chat` without `--session` opened one session
//! named `main`, so a conversation about one codebase came along into the
//! next. These run the built program in several directories against one
//! session database and look at which session each run used.
pub mod mock_llm;

use mock_llm::{provider_toml, MockServer, Round};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};

/// More starts than a container has cores, so they really do overlap.
const STARTS: usize = 16;

/// A config file and the directories of a few projects beside it.
struct Fixture {
    root: tempfile::TempDir,
}

impl Fixture {
    /// `settings` goes ahead of the provider, where a `[cli]` table has to
    /// come after it in the file.
    fn new(server: &MockServer, settings: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("acton-ai.toml"),
            format!(
                "default_provider = \"mock\"\n{}\n{settings}",
                provider_toml("mock", server, "test-model")
            ),
        )
        .unwrap();
        Self { root }
    }

    /// A directory under the fixture, created with its parents. With
    /// `checkout`, it is the top of a Git checkout.
    fn directory(&self, relative: &str, checkout: bool) -> PathBuf {
        let directory = self.root.path().join(relative);
        std::fs::create_dir_all(&directory).unwrap();
        if checkout {
            std::fs::create_dir(directory.join(".git")).unwrap();
        }
        directory
    }

    /// Starts the command in `directory` and returns the wait for it.
    fn invoke(&self, directory: &Path, args: &[&str]) -> impl std::future::Future<Output = Output> {
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
        command
            .current_dir(directory)
            // The session database goes next to the config, so every
            // project here shares one, as every project on a machine does.
            .arg("--config")
            .arg(self.root.path().join("acton-ai.toml"))
            .args(args)
            .env_remove("ACTON_PROVIDER")
            .env_remove("ACTON_SESSION")
            .env("OPENAI_API_KEY", "test-key")
            // Where earlier versions kept what was typed.
            .env("XDG_DATA_HOME", self.root.path().join("data"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let child = command.spawn().expect("the command starts");
        async move { child.wait_with_output().await.expect("the command ends") }
    }

    /// Sends one message with a plain `chat` and returns the session that
    /// answered it.
    async fn chat_in(&self, directory: &Path, extra: &[&str]) -> String {
        let mut args = vec!["--json", "chat", "-m", "hello"];
        args.extend_from_slice(extra);
        let output = self.invoke(directory, &args).await;
        assert!(output.status.success(), "{output:?}");
        let answer: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        answer["session"]
            .as_str()
            .expect("the answer names its session")
            .to_string()
    }

    async fn sessions(&self) -> Vec<serde_json::Value> {
        let output = self
            .invoke(self.root.path(), &["--json", "session", "list"])
            .await;
        assert!(output.status.success(), "{output:?}");
        if output.stdout.is_empty() {
            return Vec::new();
        }
        serde_json::from_slice(&output.stdout).unwrap()
    }
}

fn session<'a>(sessions: &'a [serde_json::Value], name: &str) -> &'a serde_json::Value {
    sessions
        .iter()
        .find(|session| session["name"] == name)
        .unwrap_or_else(|| panic!("no session '{name}' in {sessions:#?}"))
}

/// The directory as the program names it: with symlinks resolved.
fn resolved(directory: &Path) -> String {
    directory
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn each_project_gets_its_own_chat_and_a_subdirectory_finds_its_projects() {
    let server = MockServer::start(vec![Round::text("ok"); 5]).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("work/api", true);
    let inside_api = fixture.directory("work/api/src/handlers", false);
    let web = fixture.directory("work/web", false);
    let other_api = fixture.directory("play/api", true);

    assert_eq!(fixture.chat_in(&api, &[]).await, "api");
    assert_eq!(fixture.chat_in(&inside_api, &[]).await, "api");
    assert_eq!(fixture.chat_in(&web, &[]).await, "web");
    // A second project with the same directory name gets its own chat.
    assert_eq!(fixture.chat_in(&other_api, &[]).await, "api-2");
    // The workspace decides, not where the command happens to be typed.
    let workspace = api.to_string_lossy().into_owned();
    assert_eq!(
        fixture
            .chat_in(fixture.root.path(), &["--workspace", &workspace])
            .await,
        "api"
    );

    let sessions = fixture.sessions().await;
    assert_eq!(sessions.len(), 3, "{sessions:#?}");
    let api_chat = session(&sessions, "api");
    assert_eq!(api_chat["message_count"], 6, "{api_chat:#?}");
    assert_eq!(api_chat["project"], resolved(&api));
    assert_eq!(session(&sessions, "web")["message_count"], 2);
    assert_eq!(session(&sessions, "web")["project"], resolved(&web));
    assert_eq!(session(&sessions, "api-2")["project"], resolved(&other_api));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_from_before_stays_where_it_was_and_opens_by_its_name() {
    let server = MockServer::start(vec![Round::text("ok"); 4]).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("api", true);
    let web = fixture.directory("web", true);

    // What every plain `chat` used to open, and a session named by hand.
    assert_eq!(fixture.chat_in(&api, &["--session", "main"]).await, "main");
    assert_eq!(
        fixture
            .chat_in(&api, &["--session", "notes", "--create"])
            .await,
        "notes"
    );

    // A plain chat now opens the project's own and adds nothing to either.
    assert_eq!(fixture.chat_in(&api, &[]).await, "api");
    // Both open by name from any other project.
    assert_eq!(fixture.chat_in(&web, &["--session", "main"]).await, "main");

    let sessions = fixture.sessions().await;
    assert_eq!(sessions.len(), 3, "{sessions:#?}");
    assert_eq!(session(&sessions, "main")["message_count"], 4);
    assert_eq!(session(&sessions, "notes")["message_count"], 2);
    assert_eq!(session(&sessions, "api")["message_count"], 2);
    // A session somebody named belongs to no project.
    assert!(session(&sessions, "main").get("project").is_none());
    assert!(session(&sessions, "notes").get("project").is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_name_nobody_has_used_is_still_refused_without_create() {
    let server = MockServer::start(vec![]).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("api", true);

    let output = fixture
        .invoke(&api, &["chat", "--session", "typo", "-m", "hello"])
        .await;

    assert!(!output.status.success(), "{output:?}");
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("typo"), "{said}");
    assert!(fixture.sessions().await.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_configured_default_session_is_opened_in_every_project() {
    let server = MockServer::start(vec![Round::text("ok"); 2]).await;
    let fixture = Fixture::new(&server, "[cli]\ndefault_session = \"team\"\n");
    let api = fixture.directory("api", true);
    let web = fixture.directory("web", true);

    assert_eq!(fixture.chat_in(&api, &[]).await, "team");
    assert_eq!(fixture.chat_in(&web, &[]).await, "team");

    let sessions = fixture.sessions().await;
    assert_eq!(sessions.len(), 1, "{sessions:#?}");
    assert_eq!(sessions[0]["message_count"], 4);
}

/// Takes a session as a chat in another terminal has it: a lock on its
/// file beside the database, held until the returned file is dropped.
fn open_in_another_terminal(fixture: &Fixture, session: &str) -> std::fs::File {
    let locks = fixture.root.path().join("session-locks");
    std::fs::create_dir_all(&locks).unwrap();
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(locks.join(format!("{session}.lock")))
        .unwrap();
    file.try_lock().expect("nothing else has the session");
    file
}

/// A session takes one writer at a time. Started together in a project
/// with no chat, each run that overlaps another gets a chat of its own, so
/// no two write into one history: every chat holds whole exchanges, each
/// answer names the chat it went to, and all of them are the project's.
#[tokio::test(flavor = "multi_thread")]
async fn chats_started_together_in_a_new_project_never_share_a_session_while_they_run() {
    let server = MockServer::start(vec![Round::text("ok"); STARTS]).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("api", true);

    let runs = (0..STARTS).map(|_| fixture.invoke(&api, &["--json", "chat", "-m", "hello"]));
    let outputs = futures::future::join_all(runs).await;

    let mut answered: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for output in &outputs {
        assert!(output.status.success(), "{output:?}");
        let answer: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let name = answer["session"].as_str().expect("a session").to_string();
        assert!(name == "api" || name.starts_with("api-"), "{answer:#?}");
        *answered.entry(name).or_default() += 1;
    }
    let sessions = fixture.sessions().await;
    assert_eq!(sessions.len(), answered.len(), "{sessions:#?}");
    for (name, runs) in &answered {
        let session = session(&sessions, name);
        assert_eq!(session["message_count"], 2 * runs, "{session:#?}");
        assert_eq!(session["project"], resolved(&api), "{session:#?}");
    }
    assert!(answered.contains_key("api"), "{answered:?}");
}

/// The project's chat is open in another terminal. A plain `chat` takes
/// the project's next one and says so; asked for by name, the open one is
/// refused, and so are a job that would save to it and its deletion.
#[tokio::test(flavor = "multi_thread")]
async fn a_chat_open_in_another_terminal_is_left_to_that_terminal() {
    let server = MockServer::start(vec![Round::text("ok"); 4]).await;
    let fixture = Fixture::new(
        &server,
        "[jobs.answer]\nsystem_prompt = \"Answer.\"\nmessage_template = \"Go.\"\n",
    );
    let api = fixture.directory("api", true);
    assert_eq!(fixture.chat_in(&api, &[]).await, "api");

    let elsewhere = open_in_another_terminal(&fixture, "api");

    let moved = fixture
        .invoke(&api, &["--json", "chat", "-m", "hello"])
        .await;
    assert!(moved.status.success(), "{moved:?}");
    let answer: serde_json::Value = serde_json::from_slice(&moved.stdout).unwrap();
    assert_eq!(answer["session"], "api-2", "{answer:#?}");
    let said = String::from_utf8_lossy(&moved.stderr);
    assert!(
        said.contains("'api' is open in another terminal, so this is 'api-2', a new chat"),
        "{said}"
    );

    let named = fixture
        .invoke(&api, &["chat", "--session", "api", "-m", "hello"])
        .await;
    assert!(!named.status.success(), "{named:?}");
    let said = String::from_utf8_lossy(&named.stderr);
    assert!(
        said.contains("session 'api' is open in another terminal"),
        "{said}"
    );
    assert!(
        said.contains("one writer at a time. Close it there, or start another one here:"),
        "{said}"
    );
    assert!(said.contains("chat --session NAME --create"), "{said}");

    let deleted = fixture
        .invoke(&api, &["session", "delete", "api", "--force"])
        .await;
    assert!(!deleted.status.success(), "{deleted:?}");
    assert!(
        String::from_utf8_lossy(&deleted.stderr).contains("open in another terminal"),
        "{deleted:?}"
    );

    let job = fixture
        .invoke(&api, &["run-job", "answer", "--session", "api"])
        .await;
    assert!(!job.status.success(), "{job:?}");
    assert!(
        String::from_utf8_lossy(&job.stderr).contains("session 'api' is open in another terminal"),
        "{job:?}"
    );

    // Nothing was added to the open chat, and nothing was asked for it.
    let sessions = fixture.sessions().await;
    assert_eq!(session(&sessions, "api")["message_count"], 2);
    assert_eq!(session(&sessions, "api-2")["message_count"], 2);
    assert_eq!(session(&sessions, "api-2")["project"], resolved(&api));
    assert_eq!(server.request_count(), 2);

    // Closed there, the chat can be had again. With two chats and none
    // open, the one used last is continued, and the run says which.
    drop(elsewhere);
    let named = fixture
        .invoke(&api, &["--json", "chat", "--session", "api", "-m", "hello"])
        .await;
    assert!(named.status.success(), "{named:?}");
    assert_eq!(fixture.chat_in(&api, &[]).await, "api");

    // Deleted, it takes the records of its turns with it, and no others.
    let turns = |session: &serde_json::Value| {
        let conversation = session["conversation_id"].as_str().expect("an ID");
        fixture.root.path().join("turns").join(conversation)
    };
    let sessions = fixture.sessions().await;
    let (gone, stays) = (
        turns(session(&sessions, "api")),
        turns(session(&sessions, "api-2")),
    );
    assert!(gone.exists() && stays.exists());
    // What `/again` keeps: under the conversation, beside the turns.
    let runs = |turns: &Path| {
        let root = turns.parent().and_then(Path::parent).expect("a folder");
        root.join("again").join(turns.file_name().expect("an ID"))
    };
    for turns in [&gone, &stays] {
        let records = runs(turns).join("turn_01").join("again_01").join("records");
        std::fs::create_dir_all(&records).expect("a folder");
        std::fs::write(records.join("0001-turn-t1.json"), "{}").expect("written");
    }
    let deleted = fixture
        .invoke(&api, &["session", "delete", "api", "--force"])
        .await;
    assert!(deleted.status.success(), "{deleted:?}");
    let said = String::from_utf8_lossy(&deleted.stderr);
    assert!(
        said.contains("Deleted session 'api'. The records of its"),
        "{said}"
    );
    assert!(said.contains("1 run made with /again"), "{said}");
    assert!(!gone.exists() && stays.exists());
    assert!(!runs(&gone).exists() && runs(&stays).exists());
}

/// The messages typed in a session are kept beside the database under the
/// session's conversation, and go with it. The file that earlier versions
/// shared between all sessions of a name is only named.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_deleted_session_takes_what_was_typed_in_it() {
    let server = MockServer::start(vec![Round::text("hi"), Round::text("hi")]).await;
    let fixture = Fixture::new(&server, "");
    let root = fixture.root.path();
    for name in ["one", "two"] {
        fixture
            .chat_in(root, &["--session", name, "--create"])
            .await;
    }
    let sessions = fixture.sessions().await;
    let typed = |name: &str| {
        let conversation = session(&sessions, name)["conversation_id"]
            .as_str()
            .expect("an ID");
        root.join("typed").join(format!("{conversation}.txt"))
    };
    std::fs::create_dir_all(root.join("typed")).expect("a folder");
    std::fs::write(typed("one"), "typed in one\n").expect("written");
    std::fs::write(typed("two"), "typed in two\n").expect("written");
    let shared = root.join("data/acton-ai/history/one.txt");
    std::fs::create_dir_all(shared.parent().expect("a folder")).expect("a folder");
    std::fs::write(&shared, "typed before\n").expect("written");

    let deleted = fixture
        .invoke(root, &["--json", "session", "delete", "one", "--force"])
        .await;
    assert!(deleted.status.success(), "{deleted:?}");
    let said: serde_json::Value = serde_json::from_slice(&deleted.stdout).expect("JSON");
    assert_eq!(said["deleted"], "one");
    assert_eq!(said["typed_messages_left"], shared.to_str().expect("text"));
    assert!(!typed("one").exists() && typed("two").exists() && shared.exists());

    // Nothing of an earlier version has this name, so there is nothing to
    // say of it.
    let deleted = fixture
        .invoke(root, &["session", "delete", "two", "--force"])
        .await;
    let said = String::from_utf8_lossy(&deleted.stderr);
    assert!(!said.contains("earlier version"), "{said}");
    assert!(!typed("two").exists());
}

/// What could not be removed is named, all of it: the session is gone, so
/// nothing would lead the person to it later.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn deleting_a_session_names_everything_that_is_left() {
    let server = MockServer::start(vec![Round::text("hi")]).await;
    let fixture = Fixture::new(&server, "");
    let root = fixture.root.path();
    fixture
        .chat_in(root, &["--session", "one", "--create"])
        .await;
    let sessions = fixture.sessions().await;
    let conversation = session(&sessions, "one")["conversation_id"]
        .as_str()
        .expect("an ID");
    // Neither is what the command would have made.
    let typed = root.join("typed").join(format!("{conversation}.txt"));
    std::fs::create_dir_all(&typed).expect("a folder");
    let runs = root.join("again").join(conversation);
    std::fs::create_dir_all(runs.parent().expect("a folder")).expect("a folder");
    std::fs::write(&runs, "in the way").expect("written");
    let shared = root.join("data/acton-ai/history/one.txt");
    std::fs::create_dir_all(shared.parent().expect("a folder")).expect("a folder");
    std::fs::write(&shared, "typed before\n").expect("written");

    let deleted = fixture
        .invoke(root, &["session", "delete", "one", "--force"])
        .await;

    assert!(!deleted.status.success());
    let said = String::from_utf8_lossy(&deleted.stderr);
    assert!(said.contains("the session is deleted"), "{said}");
    for left in [&typed, &runs, &shared] {
        assert!(said.contains(&left.display().to_string()), "{said}");
        assert!(left.exists());
    }
    assert!(!root.join("turns").join(conversation).exists());
}
