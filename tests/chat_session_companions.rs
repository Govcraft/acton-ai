//! What an open chat tells the model besides the question, as an
//! application outside the CLI sees it: a project's instructions, and what
//! changed in its memory.

mod mock_llm;

use std::time::Duration;

use acton_ai::agents::AgentFile;
use acton_ai::agreements::{Agreements, Answer as Agreed};
use acton_ai::config::conversation::ConversationChoice;
use acton_ai::config::tool::Asker;
use acton_ai::instructions::{
    AnswerAbout, DecideLater, InForceNow, InstructionFiles, InstructionFilesConfig, LookNow,
};
use acton_ai::memory::{
    FactAuthor, FactStore, FactStoreConfig, InitMemoryStore, MemoryStore, NewFact,
    PersistenceConfig, ProjectMemory, ProjectMemoryConfig, SaveFact, WhatWasTold,
};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Clear, Stop, Submit, TryAgain, CLOSE_LIMIT};
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};
use acton_ai::session::note::Ending;
use acton_ai::session::open::OpenChat;
use acton_ai::session::row::{Question, Row, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::{View, Without};
use mock_llm::{runtime_pointed_at, MockServer, Round};
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

const PROJECT: &str = "/work/api";

/// What an application has its actors under.
#[acton_actor]
struct Desk;

/// A runtime with a store for its chats and one for facts.
struct App {
    ai: ActonAI,
    store: ActorHandle,
    facts: ActorHandle,
    sessions: ActorHandle,
    server: MockServer,
    folder: tempfile::TempDir,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let ai = runtime_pointed_at(&server, "chat-session-companions").await;
        let folder = tempfile::tempdir().expect("a folder");
        let mut runtime = ai.runtime().clone();
        let store = MemoryStore::spawn(&mut runtime).await;
        let path = folder.path().join("sessions.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let ready = store.ask(InitMemoryStore { config }).await;
        ready.expect("it answers").result.expect("it opens");
        let config = FactStoreConfig::at(folder.path().join("facts.db"));
        let facts = FactStore::start(&mut runtime, &config, ai.secret_source()).await;
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            store,
            facts: facts.expect("it opens"),
            sessions,
            server,
            folder,
        }
    }

    /// Somebody else saves a fact about the project.
    async fn learn(&self, content: &str) {
        let fact = NewFact {
            project: PROJECT.to_string(),
            content: content.to_string(),
            tags: Vec::new(),
            author: FactAuthor::person(),
        };
        let refuse_nearly_the_same = false;
        let saved = self.facts.ask(SaveFact {
            fact,
            refuse_nearly_the_same,
        });
        saved
            .await
            .expect("it answers")
            .result
            .expect("it is saved");
    }

    /// Opens the chat `main` with the project's memory, and with `files`.
    async fn open(&self, files: Option<&ActorHandle>) -> Session {
        self.open_with(files.map(Asker::from)).await
    }

    async fn open_with(&self, files: Option<Asker>) -> Session {
        let opened = OpenChat::named("main").or_create().ask(&self.store).await;
        let opened = opened.expect("it opens");
        let config = ProjectMemoryConfig::new(self.facts.clone(), PROJECT).for_session("main");
        let memory = ProjectMemory::start(&mut self.ai.runtime().clone(), config).await;
        let memory = memory.expect("it starts");
        let told = memory.ask(WhatWasTold).await.expect("it answers");
        let conversation = opened.conversation(&self.ai).system("Be brief.");
        let conversation = conversation.build().await;
        let rows = opened.rows(&self.store).await.expect("it is read");
        let mut open = OpenSession::new(&self.ai, &conversation)
            .saved_as(&opened, &self.store)
            .with_memory(&memory, told)
            .with_rows(rows);
        if let Some(files) = files {
            open = open.with_instructions(files);
        }
        open.ask(&self.sessions).await.expect("the session starts")
    }

    /// The instruction files of a project that says this.
    async fn instructions(&self, text: &str) -> ActorHandle {
        let config = self.project_that_says(text).await;
        InstructionFiles::start(&mut self.ai.runtime().clone(), config).await
    }

    /// The same, with a supervisor that starts them again.
    async fn supervised_instructions(&self, text: &str) -> SupervisedChild {
        let config = self.project_that_says(text).await;
        let mut runtime = self.ai.runtime().clone();
        let desk = runtime.new_supervisor::<Desk>(SupervisionStrategy::OneForOne);
        let desk = desk.start().await;
        let broker = Some(runtime.broker());
        let child = ActorConfig::for_supervised_child("files", desk.clone(), broker);
        desk.supervise_with::<InstructionFiles, _>(
            &runtime,
            child.expect("a child"),
            move |files: &mut ManagedActor<Idle, InstructionFiles>| {
                InstructionFiles::configure(files, &config);
            },
        )
        .await
        .expect("it is supervised")
    }

    async fn project_that_says(&self, text: &str) -> InstructionFilesConfig {
        let project = self.folder.path().join("project");
        std::fs::create_dir(&project).expect("a folder");
        std::fs::write(project.join("AGENTS.md"), text).expect("a file");
        let mut runtime = self.ai.runtime().clone();
        let agreements = Agreements::spawn(&mut runtime, self.folder.path().join("agreed")).await;
        InstructionFilesConfig::new(agreements).for_folder(&project)
    }

    fn requests(&self) -> Vec<String> {
        let requests = self.server.requests();
        requests.iter().map(ToString::to_string).collect()
    }
}

async fn chat(session: &Session) -> ActorHandle {
    session.running().await.expect("it runs")
}

async fn say(session: &Session, text: &str) {
    let chat = chat(session).await;
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
}

async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

/// The chat once it has so many rows and all are saved.
async fn at_rest(session: &Session, rows: usize) -> View {
    let there = |view: &View| view.rows.len() == rows && view.unsaved.rows.is_empty();
    once(session, there).await
}

/// The rows, one line each.
fn read(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| match &row.what {
            What::Question(asked) => format!("> {}", asked.text),
            What::Answer(answer) => answer.text.to_string(),
            What::MemoryChanged(changes) => format!("memory {}", changes.text),
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn what_changed_in_memory_goes_before_the_next_question_and_is_saved_there() {
    let answers = ["First.", "Second.", "Third.", "Fourth."].map(Round::text);
    let app = App::new(answers.into()).await;
    app.learn("Tests need cargo nextest").await;
    let session = app.open(None).await;

    say(&session, "one").await;
    let view = at_rest(&session, 2).await;
    assert!(view.went_without.is_empty());
    let first = &app.requests()[0];
    assert!(first.contains("Be brief.") && first.contains("Tests need cargo nextest"));

    app.learn("Deploys go to staging").await;
    say(&session, "two").await;
    let rows = at_rest(&session, 5).await.rows;
    let said = read(&rows);
    assert_eq!(
        [&*said[1], &*said[3], &*said[4]],
        ["First.", "> two", "Second."]
    );
    let news = &said[2];
    assert!(news.starts_with("memory - new:"), "{news}");
    assert!(news.contains("Deploys go to staging"), "{news}");

    // It is told once.
    say(&session, "three").await;
    at_rest(&session, 7).await;
    assert_eq!(
        app.requests()[2].matches("Deploys go to staging").count(),
        1
    );

    // The saved chat reads the same.
    let left = session.close(CLOSE_LIMIT).await;
    let again = app.open(None).await;
    let kept = again.view().rows;
    assert_eq!(read(&kept), read(&left.rows));
    // So does what is known of the answer that came after the news.
    let What::Answer(second) = &kept[4].what else {
        panic!("an answer");
    };
    assert!(second.answered_by.is_some(), "{second:?}");

    // A chat that begins again knows only its prompt, which has both now.
    chat(&again).await.ask(Clear).await.expect("it answers");
    say(&again, "four").await;
    assert_eq!(read(&at_rest(&again, 2).await.rows), ["> four", "Fourth."]);
}

#[tokio::test]
async fn news_waits_while_a_question_is_tried_again() {
    let broken = Round::refused(400, "no");
    let app = App::new(vec![broken, Round::text("Now."), Round::text("Next.")]).await;
    let session = app.open(None).await;
    say(&session, "one").await;
    at_rest(&session, 2).await;

    app.learn("Deploys go to staging").await;
    chat(&session).await.send(TryAgain).await;
    let rows = at_rest(&session, 3).await.rows;
    assert_eq!(read(&rows)[2], "Now.");
    assert!(!app.requests()[1].contains("staging"));

    say(&session, "two").await;
    let said = read(&at_rest(&session, 6).await.rows);
    assert!(said[3].contains("Deploys go to staging"), "{said:?}");
    assert_eq!(said[4], "> two");
}

#[tokio::test]
async fn a_projects_instructions_count_from_the_question_after_the_yes() {
    let app = App::new(["One.", "Two.", "Three."].map(Round::text).into()).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;

    say(&session, "one").await;
    at_rest(&session, 2).await;
    assert!(!app.requests()[0].contains("Use tabs."));

    let looked = files.ask(LookNow).await.expect("it looks").view;
    let shown = looked.next().expect("it asks").shown.clone();
    let answer = Agreed::Use;
    let taken = files.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    say(&session, "two").await;
    assert!(at_rest(&session, 4).await.went_without.is_empty());
    assert!(app.requests()[1].contains("Use tabs."));

    // With nobody to say what is in force, nothing is.
    files.stop().await.expect("it stops");
    say(&session, "three").await;
    let view = at_rest(&session, 6).await;
    assert!(matches!(&*view.went_without, [Without::Instructions(_)]));
    let third = &app.requests()[2];
    assert!(third.contains("Be brief.") && !third.contains("Use tabs."));
}

#[tokio::test]
async fn a_question_waits_for_the_answer_about_an_instruction_file() {
    let app = App::new(["One.", "Two.", "Three."].map(Round::text).into()).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;
    let there = session.attend().await;

    // It waits, and so does what is sent after it.
    say(&session, "one").await;
    let asked = once(&session, |view| !view.asked_files.is_empty()).await;
    say(&session, "two").await;
    assert!(app.requests().is_empty());

    let shown = asked.asked_files[0].clone();
    let answer = Agreed::Use;
    let taken = files.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    let view = at_rest(&session, 4).await;
    assert!(view.asked_files.is_empty());
    assert!(app.requests().iter().all(|sent| sent.contains("Use tabs.")));

    // A file that changed is asked about again. When whoever could answer
    // leaves, the question goes without it.
    std::fs::write(app.folder.path().join("project/AGENTS.md"), "Use spaces.").expect("a file");
    say(&session, "three").await;
    once(&session, |view| !view.asked_files.is_empty()).await;
    assert_eq!(app.requests().len(), 2);
    drop(there);
    let view = at_rest(&session, 6).await;
    assert!(view.asked_files.is_empty());
    let third = &app.requests()[2];
    assert!(!third.contains("Use tabs.") && !third.contains("Use spaces."));
}

#[tokio::test]
async fn a_restart_of_the_instruction_files_costs_the_chat_nothing() {
    let app = App::new(["One.", "Two."].map(Round::text).into()).await;
    let mut files = app.supervised_instructions("Use tabs.").await;
    let session = app.open_with(Some(files.clone().into())).await;
    let _there = session.attend().await;

    // It ends while a question waits for the person, who then answers the
    // one that took its place.
    say(&session, "one").await;
    let asked = once(&session, |view| !view.asked_files.is_empty()).await;
    let shown = asked.asked_files[0].clone();
    let second = restarted(&mut files).await;
    let answer = Agreed::Use;
    let taken = second.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    let view = at_rest(&session, 2).await;
    assert!(view.went_without.is_empty(), "{:?}", view.went_without);
    assert!(app.requests()[0].contains("Use tabs."));

    // It ends between two questions.
    restarted(&mut files).await;
    say(&session, "two").await;
    let view = at_rest(&session, 4).await;
    assert!(view.went_without.is_empty(), "{:?}", view.went_without);
    assert!(app.requests()[1].contains("Use tabs."));
}

/// Ends the one that runs, and gives the one its supervisor starts next.
async fn restarted(files: &mut SupervisedChild) -> ActorHandle {
    let before = files.status().generation();
    let running = files.current().expect("it runs");
    running.stop().await.expect("it stops");
    let next = timeout(PATIENCE, files.wait_generation(before.next())).await;
    next.expect("it is started again").expect("it runs")
}

#[tokio::test]
async fn a_file_that_is_put_off_or_a_stop_ends_the_wait() {
    let app = App::new(vec![Round::text("Two.")]).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;
    let _there = session.attend().await;

    say(&session, "one").await;
    let asked = once(&session, |view| !view.asked_files.is_empty()).await;
    let row = asked.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    let view = at_rest(&session, 2).await;
    assert!(view.asked_files.is_empty() && app.requests().is_empty());

    say(&session, "two").await;
    let asked = once(&session, |view| !view.asked_files.is_empty()).await;
    let shown = asked.asked_files[0].clone();
    files.send(DecideLater { shown }).await;
    assert_eq!(read(&at_rest(&session, 4).await.rows)[3], "Two.");
    assert!(!app.requests()[0].contains("Use tabs."));

    // One that nobody can answer about any more is no reason to wait.
    std::fs::write(app.folder.path().join("project/AGENTS.md"), "Use spaces.").expect("a file");
    say(&session, "three").await;
    once(&session, |view| !view.asked_files.is_empty()).await;
    files.stop().await.expect("it stops");
    let view = at_rest(&session, 6).await;
    assert!(matches!(&*view.went_without, [Without::Instructions(_)]));
}

/// Says nothing to whoever asks.
#[acton_actor]
struct Silent;

#[tokio::test]
async fn a_question_that_waits_for_an_answer_can_be_stopped() {
    let app = App::new(vec![Round::text("Here.")]).await;
    let mut silent = app.ai.runtime().clone().new_actor::<Silent>();
    let (hears, mut heard) = tokio::sync::mpsc::unbounded_channel();
    silent.mutate_on::<InForceNow>(move |_, ctx| {
        // Whoever asks keeps waiting for as long as this is held.
        let _ = hears.send(ctx.reply_envelope());
        Reply::ready()
    });
    let silent = silent.start().await;
    let session = app.open(Some(&silent)).await;

    say(&session, "one").await;
    let asked = heard.recv().await.expect("it is asked");
    let running = session.view().turn.expect("it runs");
    chat(&session).await.send(Stop { row: running.row }).await;
    let view = at_rest(&session, 2).await;
    drop(asked);
    let What::Answer(answer) = &view.rows[1].what else {
        panic!("an answer");
    };
    assert_eq!(answer.ending, Ending::Stopped);
    assert!(app.requests().is_empty());
}

/// A question that was stopped before the model had it is taken up where it
/// stands, and no news comes between it and its tries.
#[tokio::test]
async fn news_waits_for_the_next_question_when_one_was_stopped_on_its_way() {
    let app = App::new(["One.", "Two."].map(Round::text).into()).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;
    let _there = session.attend().await;
    say(&session, "one").await;
    let waits = once(&session, |view| !view.asked_files.is_empty()).await;
    let row = waits.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    at_rest(&session, 2).await;

    app.learn("Deploys go to staging").await;
    chat(&session).await.send(TryAgain).await;
    let waits = once(&session, |view| !view.asked_files.is_empty()).await;
    let shown = waits.asked_files[0].clone();
    let answer = Agreed::Use;
    let taken = files.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    let tried = ["> one", "", "One."];
    assert_eq!(read(&at_rest(&session, 3).await.rows), tried);
    assert!(!app.requests()[0].contains("staging"));

    say(&session, "two").await;
    let rows = at_rest(&session, 6).await.rows;
    let What::MemoryChanged(news) = &rows[3].what else {
        panic!("the news comes with the next question: {rows:?}");
    };
    let counts = (news.saved, news.corrected, news.forgotten, news.not_shown);
    assert_eq!(counts, (1, 0, 0, 0));
    session.close(PATIENCE).await;
    let again = read(&app.open(None).await.view().rows);
    assert_eq!(again, read(&rows));
}

/// The first message after another agent was taken is stopped before the model
/// had it. It has what the model is told of that with it all the same.
#[tokio::test]
async fn a_question_that_was_stopped_on_its_way_has_the_news_of_who_answers() {
    let app = App::new(["One.", "Arrr."].map(Round::text).into()).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;
    let _there = session.attend().await;
    let agree = async || {
        let waits = once(&session, |view| !view.asked_files.is_empty()).await;
        let shown = waits.asked_files[0].clone();
        let answer = Agreed::Use;
        let taken = files.ask(AnswerAbout { shown, answer }).await;
        taken.expect("it answers").result.expect("it is kept");
    };
    say(&session, "one").await;
    agree().await;
    at_rest(&session, 2).await;

    let pirate = ConversationChoice::agent(&AgentFile::new("pirate", "Talks like one."));
    let taken = ChooseForConversation::new(pirate);
    let taken = chat(&session).await.ask(taken).await;
    assert_eq!(taken.expect("it answers"), ChoiceMade::Kept);
    let file = app.folder.path().join("project/AGENTS.md");
    std::fs::write(file, "Use spaces.").expect("a file");
    say(&session, "two").await;
    let waits = once(&session, |view| !view.asked_files.is_empty()).await;
    let row = waits.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    once(&session, |view| view.turn.is_none()).await;

    chat(&session).await.send(TryAgain).await;
    agree().await;
    let done = |view: &View| view.turn.is_none() && app.requests().len() == 2;
    once(&session, done).await;
    let sent = &app.requests()[1];
    let news = "The user has changed who answers.";
    assert_eq!(sent.matches(news).count(), 1, "{sent}");
    session.close(PATIENCE).await;
}

/// Two questions in a row are stopped: one while the model writes, the next
/// before the model had it. What was written still reaches the model.
#[tokio::test]
async fn an_answer_that_was_stopped_is_told_of_after_a_second_stop_too() {
    let story = "Anna repairs clocks. ".repeat(40);
    let slow = Round::text_by_word(&story).paced(Duration::from_millis(50));
    let app = App::new(vec![slow, Round::text("Anna.")]).await;
    let files = app.instructions("Use tabs.").await;
    let session = app.open(Some(&files)).await;
    let _there = session.attend().await;
    let waits = |view: &View| !view.asked_files.is_empty();
    let later = |view: View| DecideLater {
        shown: view.asked_files[0].clone(),
    };
    let project = app.folder.path().join("project/AGENTS.md");

    say(&session, "a story").await;
    files.send(later(once(&session, waits).await)).await;
    let writes = |view: &View| view.turn.as_ref().is_some_and(|turn| !turn.text.is_empty());
    let row = once(&session, writes).await.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    let wrote = read(&at_rest(&session, 2).await.rows)[1].clone();

    std::fs::write(&project, "Use spaces.").expect("a file");
    say(&session, "a sad one").await;
    let row = once(&session, waits).await.turn.expect("it runs").row;
    chat(&session).await.send(Stop { row }).await;
    at_rest(&session, 4).await;

    say(&session, "what is her name?").await;
    files.send(later(once(&session, waits).await)).await;
    let rows = at_rest(&session, 6).await.rows;
    let request = app.requests().pop().expect("it was asked");
    let places = [
        "a story",
        wrote.trim(),
        "a sad one",
        "You had not written",
        "her name?",
    ];
    let places = places.map(|said| request.find(said).expect(said));
    assert!(places.is_sorted(), "{places:?} in {request}");
    session.close(PATIENCE).await;
    let again = app.open(None).await.view().rows;
    assert_eq!(read(&again), read(&rows));
    // Nothing says that a turn still runs, also not of the one that the
    // model never had.
    let ending = |row: &Row| match &row.what {
        What::Answer(answer) => Some(answer.ending),
        _ => None,
    };
    let endings: Vec<Ending> = again.iter().filter_map(ending).collect();
    let stopped = Ending::Stopped;
    assert_eq!(endings, [stopped, stopped, Ending::Complete]);
}
