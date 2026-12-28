//! How an open chat's model hears that the skills it can use have changed,
//! as an application outside the CLI sees it.

mod mock_llm;

use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_ai::agreements::Answer as Agreed;
use acton_ai::memory::{InitMemoryStore, MemoryStore, PersistenceConfig};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Clear, Submit, TryAgain, CLOSE_LIMIT};
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, Row, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::View;
use acton_ai::skills::SkillFolders;
use mock_llm::{MockServer, Round};
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// A runtime that reads a person's and a project's skills, with a store for
/// its chats.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    sessions: ActorHandle,
    server: MockServer,
    folder: tempfile::TempDir,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        let at = folder.path();
        std::fs::create_dir_all(at.join("shop/.git")).expect("a project");
        let server = MockServer::start(script).await;
        let provider = ProviderConfig::openai_compatible(server.base_url(), "mock-model");
        let folders = SkillFolders::new()
            .with_own_in(at.join("own"))
            .with_project(at.join("shop"), at.join("answers.jsonl"));
        let ai = ActonAI::builder().app_name("chat-session-skills");
        let ai = ai.provider(provider).skill_folders(folders).launch().await;
        let ai = ai.expect("it launches");
        let store = MemoryStore::spawn(&mut ai.runtime().clone()).await;
        let config = PersistenceConfig::new(at.join("sessions.db").to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            sessions,
            server,
            folder,
        }
    }

    fn own(&self) -> PathBuf {
        self.folder.path().join("own")
    }

    fn of_project(&self) -> PathBuf {
        self.folder.path().join("shop/.agents/skills")
    }

    async fn open(&self) -> Session {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&self.ai).system("Be brief.");
        let conversation = conversation.build().await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        let open = OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_rows(rows);
        open.ask(&self.sessions).await.expect("the session starts")
    }

    /// The person says yes to the skill of the project that waits.
    async fn agree(&self) {
        let now = self.ai.look_at_skills().await.expect("it looks");
        let now = now.expect("there are skills");
        let shown = now.waiting().next().expect("one waits").shown.clone();
        let taken = self.ai.answer_about_skill(shown, Agreed::Use).await;
        taken.expect("it is kept");
    }

    /// The text that request number `at` has for the model.
    fn request(&self, at: usize) -> String {
        self.server.requests()[at].to_string()
    }
}

fn write(folder: &Path, name: &str, about: &str, text: &str) {
    let folder = folder.join(name);
    std::fs::create_dir_all(&folder).expect("a skill's folder");
    let text = format!("---\nname: {name}\ndescription: {about}\n---\n{text}\n");
    std::fs::write(folder.join("SKILL.md"), text).expect("a skill");
}

async fn chat(session: &Session) -> ActorHandle {
    session.running().await.expect("it runs")
}

async fn say(session: &Session, text: &str) {
    let chat = chat(session).await;
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
}

/// The chat once it has so many rows and all are saved.
async fn at_rest(session: &Session, rows: usize) -> View {
    let there = |view: &View| view.rows.len() == rows && view.unsaved.rows.is_empty();
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(there)).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// The rows, one line each.
fn read(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| match &row.what {
            What::Question(asked) => format!("> {}", asked.text),
            What::Answer(answer) => answer.text.to_string(),
            What::SkillsChanged(changes) => changes.text.replace('\n', " "),
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn the_model_hears_once_which_skills_changed_and_never_of_one_that_waits() {
    let answers = ["1.", "2.", "3.", "4.", "4½.", "5."].map(Round::text);
    let app = App::new(answers.into()).await;
    write(&app.own(), "notes", "Writes notes", "Short ones.");
    write(&app.own(), "old", "Is old", "x");
    let session = app.open().await;

    // It has seen no list yet, so nothing is news.
    say(&session, "one").await;
    at_rest(&session, 2).await;

    write(&app.own(), "notes", "Writes notes", "Long ones.");
    write(&app.own(), "tidy", "Tidies up", "x");
    std::fs::remove_dir_all(app.own().join("old")).expect("it goes");
    write(&app.of_project(), "deploy", "Ships it", "x");
    say(&session, "two").await;
    let view = at_rest(&session, 5).await;
    assert!(view.went_without.is_empty());
    let told = "- changed: `notes` (Writes notes) What you read of it before no longer holds. \
                Call activate_skill to read it again before you use it. - gone: `old`. Its rules \
                no longer hold, also where your earlier answers followed them. Do such work \
                without them. - new: `tidy` (Tidies up)";
    let said = read(&view.rows);
    assert_eq!(said, ["> one", "1.", told, "> two", "2."]);
    assert!(app.request(1).contains("- new: `tidy` (Tidies up)"));
    assert!(!app.request(1).contains("deploy"));

    say(&session, "three").await;
    at_rest(&session, 7).await;
    assert_eq!(app.request(2).matches("- new: `tidy`").count(), 1);

    app.agree().await;
    say(&session, "four").await;
    let said = read(&at_rest(&session, 10).await.rows);
    assert_eq!(said[7], "- new: `deploy` (Ships it)");

    // Its new text waits for another yes. The model hears that it is gone,
    // the person that it is there to look at.
    write(&app.of_project(), "deploy", "Ships it", "y");
    say(&session, "four and a half").await;
    let rows = at_rest(&session, 13).await.rows;
    match &rows[10].what {
        What::SkillsChanged(told) => {
            assert_eq!(
                (&told.gone, &told.to_agree_again),
                (&vec!["deploy".into()], &told.gone)
            );
        }
        other => panic!("{other:?}"),
    }

    // The saved chat reads the same.
    let left = session.close(CLOSE_LIMIT).await;
    let again = app.open().await;
    assert_eq!(read(&again.view().rows), read(&left.rows));

    // A chat that begins again has heard of none.
    chat(&again).await.ask(Clear).await.expect("it answers");
    write(&app.own(), "late", "Comes late", "x");
    say(&again, "five").await;
    assert_eq!(read(&at_rest(&again, 2).await.rows), ["> five", "5."]);
}

#[tokio::test]
async fn news_of_skills_waits_while_a_question_is_tried_again() {
    let broken = Round::refused(400, "no");
    let app = App::new(vec![broken, Round::text("Now."), Round::text("Next.")]).await;
    let session = app.open().await;
    say(&session, "one").await;
    at_rest(&session, 2).await;

    write(&app.own(), "tidy", "Tidies up", "x");
    chat(&session).await.send(TryAgain).await;
    assert_eq!(read(&at_rest(&session, 3).await.rows)[2], "Now.");
    assert!(!app.request(1).contains("- new: `tidy`"));

    say(&session, "two").await;
    let said = read(&at_rest(&session, 6).await.rows);
    assert_eq!(said[3..5], ["- new: `tidy` (Tidies up)", "> two"]);
}

/// The model of a chat that is opened again goes by what it read before. It
/// hears what no longer holds with the first question, and once.
#[tokio::test]
async fn the_model_of_a_reopened_chat_hears_what_changed_meanwhile() {
    let app = App::new(vec![
        Round::tool_call("call_1", "list_skills", serde_json::json!({})),
        Round::tool_call(
            "call_2",
            "activate_skill",
            serde_json::json!({ "name": "notes" }),
        ),
        Round::text("1."),
        Round::text("2."),
        Round::text("3."),
    ])
    .await;
    write(&app.own(), "notes", "Writes notes", "Short ones.");
    write(&app.own(), "old", "Is old", "x");
    let session = app.open().await;
    say(&session, "one").await;
    at_rest(&session, 2).await;
    session.close(CLOSE_LIMIT).await;

    write(&app.own(), "notes", "Writes notes", "Long ones.");
    std::fs::remove_dir_all(app.own().join("old")).expect("it goes");
    let again = app.open().await;
    say(&again, "two").await;
    let rows = at_rest(&again, 5).await.rows;
    match &rows[2].what {
        What::SkillsChanged(told) => {
            assert_eq!(
                (&told.changed, &told.gone),
                (&vec!["notes".into()], &vec!["old".into()])
            );
        }
        other => panic!("{other:?}"),
    }
    again.close(CLOSE_LIMIT).await;

    let third = app.open().await;
    say(&third, "three").await;
    let said = read(&at_rest(&third, 7).await.rows);
    assert_eq!(said[5..], ["> three", "3."]);
    assert_eq!(app.request(4).matches("- gone: `old`").count(), 1);
}
