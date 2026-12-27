//! Going back in a saved chat: the session goes on from an earlier message,
//! and what it had is kept as a chat of its own.

use acton_ai::clock::EventTime;
use acton_ai::memory::persistence::connect;
use acton_ai::memory::{
    AlsoIn, BranchSession, Branched, ClaimSession, CompactionOutcome, CompactionRecord,
    CreateSession, DeleteSession, InitMemoryStore, ListSessionSummaries, LoadConversation,
    LoadConversationHistory, LoadSessionSettings, LoadTurnNotes, MemoryStore, NewProjectSession,
    OpenProjectSession, PersistenceConfig, PersistenceError, PersistenceErrorKind, ReleaseSession,
    ResolveSession, SaveSessionSettings, SaveSessionTurn, SessionBranch, SessionClaim, SessionInfo,
    SessionTurn, SetSessionTitle, TurnNote,
};
use acton_ai::messages::Message;
use acton_ai::prelude::*;

const PROJECT: &str = "/work/api";

struct Fixture {
    _host: ActorHost,
    runtime: ActorRuntime,
    folder: tempfile::TempDir,
}

impl Fixture {
    async fn new() -> Self {
        let (host, runtime) = ActorHost::launch().await.expect("the actors start");
        Self {
            _host: host,
            runtime,
            folder: tempfile::tempdir().expect("a scratch folder"),
        }
    }

    fn config(&self) -> PersistenceConfig {
        let database = self.folder.path().join("acton-ai.db");
        PersistenceConfig::new(database.to_string_lossy())
    }

    /// A store on the fixture's database. Two of them stand for two programs.
    async fn store(&mut self) -> Store {
        let config = self.config();
        self.store_on(config).await
    }

    async fn store_on(&mut self, config: PersistenceConfig) -> Store {
        let store = MemoryStore::spawn(&mut self.runtime).await;
        let started = store.ask(InitMemoryStore { config }).await;
        started.expect("an answer").result.expect("it opens");
        Store(store)
    }

    /// Runs one statement beside the stores.
    async fn sql(&self, statement: &str) {
        let (_database, conn) = connect(&self.config()).await.expect("it opens");
        conn.execute(statement, ()).await.expect("it runs");
    }
}

struct Store(ActorHandle);

impl Store {
    async fn claim(&self, name: &str) -> SessionClaim {
        let name = name.to_string();
        let claimed = self.0.ask(ClaimSession { name }).await;
        claimed.expect("an answer").result.expect("it is ready")
    }

    async fn release(&self, name: &str) {
        let name = name.to_string();
        let released = self.0.ask(ReleaseSession { name }).await;
        released.expect("an answer");
    }

    /// A claimed chat of the project with one question and answer for each
    /// of `questions`, and a note for each turn.
    async fn chat(&self, name: &str, questions: &[&str]) -> Chat {
        self.claim(name).await;
        let mut create = CreateSession::named(name, AgentId::new());
        create.project = Some(PROJECT.to_string());
        create.system_prompt = Some("Be brief.".to_string());
        create.metadata = Some("the app's own".to_string());
        let created = self.0.ask(create).await.expect("an answer");
        let conversation = created.result.expect("it is created");
        let mut turns = Vec::new();
        for question in questions {
            turns.push(self.turn(name, &conversation, question).await);
        }
        Chat {
            conversation,
            turns,
        }
    }

    async fn turn(&self, name: &str, conversation: &ConversationId, question: &str) -> TurnId {
        let turn_id = TurnId::new();
        let turn = SessionTurn::new(
            name,
            conversation.clone(),
            vec![Message::user(question)],
            vec![Message::assistant(format!("On {question}."))],
        )
        .with_note(TurnNote::new(turn_id.clone(), format!("About {question}")));
        self.save(turn).await;
        turn_id
    }

    async fn save(&self, turn: SessionTurn) {
        let saved = self.0.ask(SaveSessionTurn { turn }).await;
        saved.expect("an answer").result.expect("it is saved");
    }

    async fn branch(&self, branch: SessionBranch) -> Result<Branched, PersistenceError> {
        let branched = self.0.ask(BranchSession { branch }).await;
        branched.expect("an answer").result
    }

    async fn session(&self, name: &str) -> Option<SessionInfo> {
        let name = name.to_string();
        let resolved = self.0.ask(ResolveSession { name }).await;
        resolved.expect("an answer").result.expect("it is read")
    }

    async fn all_said(&self, conversation: &ConversationId) -> Vec<String> {
        let conversation_id = conversation.clone();
        let loaded = self.0.ask(LoadConversation { conversation_id }).await;
        texts(&loaded.expect("an answer").result.expect("it is read"))
    }

    async fn history(&self, conversation: &ConversationId) -> Vec<String> {
        let conversation_id = conversation.clone();
        let loaded = self.0.ask(LoadConversationHistory { conversation_id });
        texts(&loaded.await.expect("an answer").result.expect("it is read"))
    }

    async fn notes(&self, conversation: &ConversationId) -> Vec<String> {
        let conversation_id = conversation.clone();
        let loaded = self.0.ask(LoadTurnNotes { conversation_id }).await;
        let notes = loaded.expect("an answer").result.expect("they are read");
        notes.into_iter().map(|note| note.text).collect()
    }

    async fn settings(&self, name: &str) -> Option<String> {
        let name = name.to_string();
        let loaded = self.0.ask(LoadSessionSettings { name }).await;
        loaded.expect("an answer").result.expect("they are read")
    }

    async fn set(&self, name: &str, settings: Option<&str>) {
        let (name, settings) = (name.to_string(), settings.map(str::to_string));
        let saved = self.0.ask(SaveSessionSettings { name, settings }).await;
        saved.expect("an answer").result.expect("they are saved");
    }

    async fn also_in(&self, session: &str) -> Vec<String> {
        let session = session.to_string();
        let found = self.0.ask(AlsoIn { session }).await;
        found.expect("an answer").result.expect("they are read")
    }

    async fn delete(&self, name: &str) {
        let name = name.to_string();
        let deleted = self.0.ask(DeleteSession { name }).await;
        deleted.expect("an answer").result.expect("it is deleted");
    }

    /// The chat a program that starts in the project is given.
    async fn open_project(&self, open_elsewhere: &[&str]) -> (String, bool, Vec<String>) {
        let request = NewProjectSession {
            project: PROJECT.to_string(),
            preferred_name: "api".to_string(),
            agent_id: AgentId::new(),
            system_prompt: None,
            open_elsewhere: open_elsewhere.iter().map(ToString::to_string).collect(),
        };
        let opened = self.0.ask(OpenProjectSession { request }).await;
        let opened = opened.expect("an answer").result.expect("it is opened");
        (opened.session.name, opened.created, opened.others)
    }
}

struct Chat {
    conversation: ConversationId,
    turns: Vec<TurnId>,
}

fn texts(messages: &[Message]) -> Vec<String> {
    let texts = messages.iter().map(|message| message.content.to_text());
    texts.map(|text| text.into_owned()).collect()
}

fn back_to(keep: usize, holding: usize) -> SessionBranch {
    SessionBranch::new("main", ConversationId::new(), keep, holding, "main-before")
}

fn folded(session: Option<SessionInfo>) -> Option<bool> {
    Some(session?.set_aside?.folded)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_session_goes_on_from_the_message_and_the_old_chat_keeps_everything() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    let old = store.chat("main", &["one", "two", "three"]).await;
    store.set("main", Some(r#"{"model":"small"}"#)).await;
    let name = "main".to_string();
    let title = Some("My chat".to_string());
    let titled = store.0.ask(SetSessionTitle { name, title }).await;
    titled.unwrap().result.unwrap();

    let branch = back_to(2, 6)
        .with_notes(old.turns[..1].to_vec())
        .with_title("main, before 14:31")
        .before_message("two");
    let new = branch.conversation.clone();
    let Branched {
        session, set_aside, ..
    } = store.branch(branch).await.expect("it goes back");

    assert_eq!(session.name, "main");
    assert_eq!(session.conversation_id, new);
    assert_eq!(session.message_count, 2);
    assert_eq!(session.title.as_deref(), Some("My chat"));
    assert_eq!(session.set_aside, None);
    assert_eq!(store.all_said(&new).await, ["one", "On one."]);
    assert_eq!(store.notes(&new).await, ["About one"]);

    assert_eq!(set_aside.name, "main-before");
    assert_eq!(set_aside.conversation_id, old.conversation);
    assert_eq!(set_aside.message_count, 6);
    assert_eq!(set_aside.title.as_deref(), Some("main, before 14:31"));
    let mark = set_aside.set_aside.expect("a mark");
    assert_eq!((&mark.by, mark.before.as_str()), (&new, "two"));
    assert!(mark.folded);
    assert_eq!(store.notes(&old.conversation).await.len(), 3);

    for name in ["main", "main-before"] {
        let session = store.session(name).await.expect("it is there");
        assert_eq!(session.system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(session.metadata.as_deref(), Some("the app's own"));
        assert_eq!(session.project.as_deref(), Some(PROJECT));
        let settings = store.settings(name).await;
        assert_eq!(settings.as_deref(), Some(r#"{"model":"small"}"#));
    }

    // The next turn follows what was kept.
    let turn = SessionTurn::new("main", new.clone(), vec![Message::user("2b")], vec![]);
    store.save(turn.starting_at(session.message_count)).await;
    assert_eq!(store.all_said(&new).await, ["one", "On one.", "2b"]);
    assert_eq!(store.all_said(&old.conversation).await.len(), 6);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_from_before_a_summary_can_be_gone_back_to() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    let old = store.chat("main", &["one", "two"]).await;
    let conversation = old.conversation.clone();
    let asked = vec![Message::user("three")];
    let turn = SessionTurn::new("main", conversation, asked, vec![Message::assistant("3")]);
    store.save(turn.with_compactions(vec![summary_of(2)])).await;
    store.turn("main", &old.conversation, "four").await;
    assert_eq!(store.history(&old.conversation).await.len(), 7);

    // A summary is kept as a user message, and nobody wrote it.
    assert!(store.branch(back_to(5, 9)).await.is_err());

    let before = back_to(2, 9);
    let new = before.conversation.clone();
    store.branch(before).await.expect("it goes back");
    assert_eq!(store.history(&new).await, ["one", "On one."]);

    // And one from after it: the summary stands for the same messages.
    let mut after = back_to(7, 9);
    after.session = "main-before".to_string();
    let new = after.conversation.clone();
    let expected = store.history(&old.conversation).await[..5].to_vec();
    store.branch(after).await.expect("it goes back");
    assert_eq!(store.history(&new).await, expected);
}

fn summary_of(messages: usize) -> CompactionRecord {
    CompactionRecord {
        summary: "They began.".to_string(),
        outcome: CompactionOutcome {
            messages_before: messages + 3,
            messages_after: 4,
            tokens_before: 40,
            tokens_after: 20,
            messages_elided: messages,
        },
        elided_prefix_len: messages,
    }
}

/// The person a wrong answer here would hurt: they start a second chat while
/// the first is open, and find themselves in its past.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn another_program_is_not_given_a_chat_that_was_set_aside() {
    let mut fixture = Fixture::new().await;
    let mine = fixture.store().await;
    let theirs = fixture.store().await;
    mine.chat("main", &["one", "two"]).await;
    mine.branch(back_to(2, 4)).await.expect("it goes back");
    mine.release("main-before").await;

    assert_eq!(theirs.claim("main").await, SessionClaim::OpenElsewhere);
    let opened = theirs.open_project(&["main"]).await;
    assert_eq!(opened, ("api".into(), true, vec!["main".into()]));

    // Opened by its name it is a chat like any other.
    assert_eq!(theirs.claim("main-before").await, SessionClaim::Held);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_old_chat_counts_again_once_it_is_used_or_alone() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    store.chat("main", &["one", "two"]).await;
    store.branch(back_to(2, 4)).await.expect("it goes back");
    assert_eq!(folded(store.session("main-before").await), Some(true));

    // A turn saved a day later.
    let used = "UPDATE sessions SET last_active = datetime('now', '+1 day') \
                WHERE name = 'main-before'";
    fixture.sql(used).await;
    assert_eq!(folded(store.session("main-before").await), Some(false));
    assert_eq!(store.open_project(&[]).await.0, "main-before");

    let unused = "UPDATE sessions SET last_active = datetime('now', '-1 day') \
                  WHERE name = 'main-before'";
    fixture.sql(unused).await;
    assert_eq!(store.open_project(&[]).await.0, "main");
    store.delete("main").await;
    assert_eq!(folded(store.session("main-before").await), Some(false));
    assert_eq!(store.open_project(&[]).await.0, "main-before");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_same_messages_are_found_without_the_chat_between() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    store.chat("main", &["one", "two", "three"]).await;
    store.chat("other", &["something else"]).await;
    store.branch(back_to(4, 6)).await.expect("it goes back");
    store.branch(back_to(2, 4)).await.expect("it goes back");
    let mut found = store.also_in("main").await;
    found.sort();
    assert_eq!(found, ["main-before", "main-before-2"]);

    store.delete("main-before-2").await;
    assert_eq!(store.also_in("main").await, ["main-before"]);
    assert_eq!(store.also_in("main-before").await, ["main"]);
    assert!(store.also_in("other").await.is_empty());

    // Back to the first message: nothing is shared any more.
    store.branch(back_to(0, 2)).await.expect("it goes back");
    assert!(store.also_in("main").await.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_mark_outlives_a_change_of_settings_and_is_not_shown_as_one() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    store.chat("main", &["one", "two"]).await;
    store.set("main", Some("not json")).await;
    store.branch(back_to(2, 4)).await.expect("it goes back");
    let settings = store.settings("main-before").await;
    assert_eq!(settings.as_deref(), Some("not json"));

    for settings in [Some(r#"{"model":"large"}"#), None] {
        store.set("main-before", settings).await;
        assert_eq!(store.settings("main-before").await.as_deref(), settings);
        assert_eq!(folded(store.session("main-before").await), Some(true));
    }
    let listed = store.0.ask(ListSessionSummaries).await.expect("an answer");
    let listed = listed.result.expect("it is read");
    let marks = listed.iter().filter(|session| session.set_aside.is_some());
    assert_eq!(marks.count(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_cannot_be_gone_back_to_changes_nothing() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    let old = store.chat("main", &["one", "two"]).await;

    for (keep, holding, why) in [
        // An answer, the end, and past it.
        (
            1,
            4,
            PersistenceErrorKind::NoMessageToGoBackTo { position: 1 },
        ),
        (
            4,
            4,
            PersistenceErrorKind::NoMessageToGoBackTo { position: 4 },
        ),
        (
            9,
            4,
            PersistenceErrorKind::NoMessageToGoBackTo { position: 9 },
        ),
        // A turn the caller has not saved, or has not heard of.
        (
            2,
            6,
            PersistenceErrorKind::TurnOutOfPlace {
                expected: 6,
                found: 4,
            },
        ),
    ] {
        let refused = store.branch(back_to(keep, holding)).await;
        assert_eq!(refused.unwrap_err().kind(), &why);
    }
    let mut nobody = back_to(2, 4);
    nobody.session = "nobody".to_string();
    assert!(store.branch(nobody).await.is_err());

    let session = store.session("main").await.expect("it is there");
    assert_eq!(session.conversation_id, old.conversation);
    assert_eq!(store.session("main-before").await, None);
    // Nor is the name still taken for it.
    let other = fixture.store().await;
    assert_eq!(other.claim("main-before").await, SessionClaim::Held);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn asked_twice_the_store_goes_back_once() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    store.chat("main", &["one", "two", "three"]).await;
    let branch = back_to(4, 6);
    let first = store.branch(branch.clone()).await.expect("it goes back");
    let again = store.branch(branch).await.expect("it is answered again");
    assert_eq!(first, again);
    assert_eq!(store.also_in("main").await, ["main-before"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_old_chat_gets_a_free_name_and_is_claimed() {
    let mut fixture = Fixture::new().await;
    let mine = fixture.store().await;
    let theirs = fixture.store().await;
    mine.chat("main", &["one", "two"]).await;
    // One name is a session's, and the next is claimed for one to come.
    mine.chat("main-before", &["other"]).await;
    assert_eq!(theirs.claim("main-before-2").await, SessionClaim::Held);

    let branched = mine.branch(back_to(2, 4)).await.expect("it goes back");
    let name = branched.set_aside.name;
    assert_eq!(name, "main-before-3");
    assert_eq!(theirs.claim(&name).await, SessionClaim::OpenElsewhere);
    assert_eq!(mine.claim(&name).await, SessionClaim::HeldHere);
    mine.release(&name).await;
    assert_eq!(theirs.claim(&name).await, SessionClaim::Held);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_claimed_name_is_passed_over_in_memory_too() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store_on(PersistenceConfig::in_memory()).await;
    store.chat("main", &["one", "two"]).await;
    store.claim("main-before").await;
    let branched = store.branch(back_to(2, 4)).await.expect("it goes back");
    assert_eq!(branched.set_aside.name, "main-before-2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_that_is_open_elsewhere_does_not_go_back() {
    let mut fixture = Fixture::new().await;
    let mine = fixture.store().await;
    let theirs = fixture.store().await;
    mine.chat("main", &["one", "two"]).await;
    let refused = theirs.branch(back_to(2, 4)).await.unwrap_err();
    assert!(refused.is_session_open_elsewhere(), "{refused}");
}

/// They refer to the session by name, and it goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scheduled_entries_stay_with_the_session() {
    let mut fixture = Fixture::new().await;
    let store = fixture.store().await;
    store.chat("main", &["one", "two"]).await;
    let entry = "INSERT INTO heartbeat_entries (id, session_name, summary) \
                 VALUES ('entry', 'main', 'look again')";
    fixture.sql(entry).await;
    store.branch(back_to(2, 4)).await.expect("it goes back");
    store.delete("main-before").await;

    let (_database, conn) = connect(&fixture.config()).await.expect("it opens");
    let now = EventTime::parse_rfc3339("2100-01-01T00:00:00Z").expect("a time");
    let entries = acton_ai::memory::list_entries_for_session(&conn, "main", now).await;
    assert_eq!(entries.expect("they are read").len(), 1);
}
