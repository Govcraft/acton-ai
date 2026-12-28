//! What an open chat says its next question is sent with, held against what
//! the question then is sent with, as an application outside the CLI sees
//! it.

mod mock_llm;

use std::time::Duration;

use acton_ai::again::{PromptFrom, SentWith};
use acton_ai::agreements::{Agreements, Answer as Agreed};
use acton_ai::config::conversation::ConversationChoice;
use acton_ai::config::from_str;
use acton_ai::instructions::{AnswerAbout, InstructionFiles, InstructionFilesConfig, LookNow};
use acton_ai::llm::ReasoningEffort;
use acton_ai::memory::{
    FactAuthor, FactStore, FactStoreConfig, NewFact, ProjectMemory, ProjectMemoryConfig, SaveFact,
    WhatWasTold,
};
use acton_ai::prelude::*;
use acton_ai::record::{KeepConversation, ReadRecord, RecordsConfig, RunRecord, TurnRecords};
use acton_ai::session::chat::Submit;
use acton_ai::session::choices::{ChoiceMade, ChooseForConversation};
use acton_ai::session::next::{NextIsSentWith, NotSaid};
use acton_ai::session::row::{Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::View;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::Value;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

const PROJECT: &str = "/work/api";

/// A chat with a project's instructions and facts, whose turns are on
/// record.
struct App {
    ai: ActonAI,
    records: ActorHandle,
    files: ActorHandle,
    session: Session,
    folder: tempfile::TempDir,
}

impl App {
    async fn new(one: &MockServer, other: &MockServer) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        let config = format!(
            "default_provider = \"one\"\n[defaults]\nmax_tool_rounds = 7\n{}temperature = 0.25\n{}",
            provider_toml("one", one, "small"),
            provider_toml("other", other, "large")
        );
        let ai = ActonAI::builder()
            .app_name("chat-session-next")
            .config_records_in(folder.path().join("config-records"))
            .date_in_prompt(true)
            .apply_config(from_str(&config).expect("a configuration"))
            .expect("it applies");
        let ai = ai.launch().await.expect("it launches");
        let mut runtime = ai.runtime().clone();

        let config = FactStoreConfig::at(folder.path().join("facts.db"));
        let facts = FactStore::start(&mut runtime, &config, ai.secret_source()).await;
        let facts = facts.expect("it opens");
        let fact = NewFact {
            project: PROJECT.to_string(),
            content: "Tests need cargo nextest".to_string(),
            tags: Vec::new(),
            author: FactAuthor::person(),
        };
        let saved = facts.ask(SaveFact {
            fact,
            refuse_nearly_the_same: false,
        });
        let saved = saved.await.expect("it answers").result;
        saved.expect("it is saved");
        let config = ProjectMemoryConfig::new(facts, PROJECT).for_session("main");
        let memory = ProjectMemory::start(&mut runtime, config).await;
        let memory = memory.expect("it starts");
        let told = memory.ask(WhatWasTold).await.expect("it answers");

        let project = folder.path().join("project");
        std::fs::create_dir(&project).expect("a folder");
        std::fs::write(project.join("AGENTS.md"), "Use tabs.").expect("a file");
        let agreed = Agreements::spawn(&mut runtime, folder.path().join("agreed")).await;
        let config = InstructionFilesConfig::new(agreed).for_folder(&project);
        let files = InstructionFiles::start(&mut runtime, config).await;

        let records = RecordsConfig::new(folder.path().join("turns"));
        let records = TurnRecords::start(&ai, records).await;
        let conversation = ai.conversation().system("Be brief.").build().await;
        let keep = KeepConversation::new(conversation.id().clone(), folder.path());
        records.ask(keep).await.expect("it answers");
        let session = OpenSession::new(&ai, &conversation)
            .with_memory(&memory, told)
            .with_instructions(&files)
            .with_records(&records)
            .ask(&Sessions::start(&ai).await)
            .await
            .expect("the session starts");
        Self {
            ai,
            records,
            files,
            session,
            folder,
        }
    }

    async fn chat(&self) -> ActorHandle {
        self.session.running().await.expect("it runs")
    }

    async fn next(&self) -> Result<SentWith, NotSaid> {
        let said = self.chat().await.ask(NextIsSentWith).await;
        said.expect("it answers").result
    }

    async fn once(&self, wanted: impl Fn(&View) -> bool + Sync) -> View {
        let mut watch = self.session.watch();
        let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
        let seen = seen.expect("it comes to that");
        seen.expect("the session is there").clone()
    }

    async fn say(&self, text: &str) {
        let said = Submit::new(Question::new(text));
        let submitted = self.chat().await.ask(said).await;
        assert_eq!(submitted.expect("it answers").refused, None);
    }

    /// The record of the answer in this row, once it is there.
    async fn record_of(&self, row: usize) -> RunRecord {
        let view = self
            .once(|view| view.rows.len() > row && view.turn.is_none())
            .await;
        let What::Answer(answer) = &view.rows[row].what else {
            panic!("an answer: {:?}", view.rows[row]);
        };
        let turn = answer.turn.clone().expect("a turn");
        let which = ReadRecord::of(self.session.conversation().clone(), turn);
        let read = self.records.ask(which).await.expect("it answers").result;
        RunRecord::clone(&read.expect("it can be read").expect("it is there").record)
    }

    async fn choose(&self, choice: ConversationChoice) {
        let chosen = ChooseForConversation::new(choice);
        let made = self.chat().await.ask(chosen).await.expect("it answers");
        assert_eq!(made, ChoiceMade::UntilClosed { why: None });
    }
}

/// Holds `said` against the first request that is on record.
fn is_what_was_sent(said: &SentWith, record: &RunRecord) {
    let first = &record.rounds[0];
    assert_eq!(first.provider, said.provider);
    let sampling = serde_json::to_value(&first.sampling).expect("JSON");
    assert_eq!(
        sampling,
        serde_json::to_value(&said.sampling).expect("JSON")
    );
    let rounds = &record.meta["settings"]["max_tool_rounds"];
    assert_eq!(rounds, &Value::from(said.max_tool_rounds));
    let sent = serde_json::to_value(first).expect("JSON");
    let system = &sent["messages_added"][0];
    assert_eq!(system["role"], "system");
    assert_eq!(
        system["content"].as_str(),
        said.system.as_deref(),
        "{system}"
    );
}

#[tokio::test]
async fn what_it_says_of_the_next_question_is_what_the_question_is_sent_with() {
    let one = MockServer::start(vec![Round::text("One."), Round::text("Two.")]).await;
    let other = MockServer::start(vec![Round::text("Three.")]).await;
    let app = App::new(&one, &other).await;

    // Nobody has agreed to the project's file, and nobody is asked for this.
    let first = app.next().await.expect("it says so");
    assert_eq!((first.provider.as_str(), first.max_tool_rounds), ("one", 7));
    assert_eq!(first.sampling.temperature, Some(0.25));
    assert_eq!(first.waiting.len(), 1);
    assert!(app.session.view().asked_files.is_empty());
    let from: Vec<_> = first.parts.iter().map(|part| part.from).collect();
    use PromptFrom::{Date, Instructions, Memory, Prompt};
    assert_eq!(from, [Prompt, Memory, Date]);

    let looked = app.files.ask(LookNow).await.expect("it looks").view;
    let shown = looked.next().expect("it asks").shown.clone();
    let answer = Agreed::Use;
    let taken = app.files.ask(AnswerAbout { shown, answer }).await;
    taken.expect("it answers").result.expect("it is kept");
    let agreed = app.next().await.expect("it says so");
    assert!(agreed.waiting.is_empty());
    let from: Vec<_> = agreed.parts.iter().map(|part| part.from).collect();
    assert_eq!(from, [Prompt, Instructions, Memory, Date]);
    assert_eq!(agreed.parts[0].text, "Be brief.");
    assert!(agreed.parts[1].text.contains("Use tabs."));
    assert!(agreed.parts[2].text.contains("cargo nextest"));
    app.say("one").await;
    is_what_was_sent(&agreed, &app.record_of(1).await);

    // The file is read for it as it is on disk now, and so is a choice made
    // in the chat.
    let info = app.ai.provider_info("other").expect("it has it");
    app.choose(ConversationChoice::provider(&info)).await;
    app.choose(ConversationChoice::Effort(Some(ReasoningEffort::High)))
        .await;
    let file = app.folder.path().join("project/AGENTS.md");
    std::fs::remove_file(file).expect("it goes");
    let moved = app.next().await.expect("it says so");
    assert_eq!(moved.provider, "other");
    assert_eq!(moved.sampling.reasoning_effort, Some(ReasoningEffort::High));
    assert!(!moved.system.as_ref().expect("a prompt").contains("tabs"));
    app.say("two").await;
    is_what_was_sent(&moved, &app.record_of(3).await);
}

#[tokio::test]
async fn a_chat_that_is_busy_does_not_say_it() {
    let slow = Round::text_by_word("This answer takes its time").paced(Duration::from_millis(400));
    let one = MockServer::start(vec![slow]).await;
    let other = MockServer::start(Vec::new()).await;
    let app = App::new(&one, &other).await;
    std::fs::remove_file(app.folder.path().join("project/AGENTS.md")).expect("it goes");
    app.say("one").await;
    app.once(|view| view.turn.is_some()).await;
    assert_eq!(app.next().await, Err(NotSaid::Busy));
}
