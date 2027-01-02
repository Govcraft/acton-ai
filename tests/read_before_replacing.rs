//! `write_file` doesn't replace a file that the model has not read, where a
//! turn or a conversation is told so.

mod mock_llm;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use acton_ai::prelude::*;
use mock_llm::{tool_results, MockServer, Round};
use serde_json::json;
use tempfile::TempDir;

/// A workspace, and a runtime that notes what it is asked about.
struct Place {
    work: TempDir,
    server: MockServer,
    ai: ActonAI,
    asked: Arc<Mutex<Vec<String>>>,
}

fn write(path: &str, content: &str) -> Round {
    let args = json!({"path": path, "content": content});
    Round::tool_call("call_w", "write_file", args)
}

fn read(path: &str) -> Round {
    Round::tool_call("call_r", "read_file", json!({"path": path}))
}

fn read_from(path: &str, offset: u64, limit: u64) -> Round {
    let args = json!({"path": path, "offset": offset, "limit": limit});
    Round::tool_call("call_r", "read_file", args)
}

fn edit(path: &str, old: &str, new: &str) -> Round {
    let args = json!({"path": path, "old_string": old, "new_string": new});
    Round::tool_call("call_e", "edit_file", args)
}

fn done() -> Round {
    Round::text("done")
}

impl Place {
    async fn new(script: Vec<Round>) -> Self {
        let work = tempfile::tempdir().expect("a folder");
        let server = MockServer::start(script).await;
        let asked: Arc<Mutex<Vec<String>>> = Arc::default();
        let notes = asked.clone();
        let (ai, asked) = (
            ActonAI::builder()
                .app_name("read-before-replacing")
                .provider(ProviderConfig::openai_compatible(
                    server.base_url().to_string(),
                    "mock-model",
                ))
                .workspace(work.path())
                .with_builtin_tools(&["write_file", "edit_file", "read_file"])
                .on_tool_approval(move |call: ToolInvocation| {
                    notes.lock().expect("unpoisoned").push(call.tool_name);
                    async { ApprovalDecision::Approve }
                })
                .launch()
                .await
                .expect("it launches"),
            asked,
        );
        Self {
            work,
            server,
            ai,
            asked,
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.work.path().join(name)
    }

    fn put(&self, name: &str, content: &str) {
        std::fs::write(self.file(name), content).expect("it is written");
    }

    fn holds(&self, name: &str) -> String {
        std::fs::read_to_string(self.file(name)).expect("it is there")
    }

    async fn turn(&self) {
        let prompt = self.ai.prompt("go").read_before_replacing();
        prompt.collect().await.expect("it answers");
    }

    /// What the tools said, one after the other.
    fn told(&self) -> Vec<String> {
        let requests = self.server.requests();
        let last = requests.last().expect("there was a request");
        tool_results(last).into_iter().map(String::from).collect()
    }

    /// How often the person was asked about a write.
    fn asked_about_writes(&self) -> usize {
        self.asked_about("write_file")
    }

    fn asked_about(&self, name: &str) -> usize {
        let asked = self.asked.lock().expect("unpoisoned");
        asked.iter().filter(|tool| *tool == name).count()
    }
}

#[tokio::test]
async fn a_file_is_replaced_once_the_model_has_read_it() {
    let script = vec![write("a.txt", "new"), read("a.txt"), write("a.txt", "new")];
    let place = Place::new(script.into_iter().chain([done()]).collect()).await;
    place.put("a.txt", "one\n");

    place.turn().await;

    let told = place.told();
    for part in ["a.txt is there already", "nothing was written", "read_file"] {
        assert!(told[0].contains(part), "{}", told[0]);
    }
    assert!(told[1].contains("one"), "{}", told[1]);
    assert!(told[2].contains("bytes_written"), "{}", told[2]);
    // Nobody is asked about what is refused anyway, and the model doesn't see
    // what goes between the tools and the one that keeps count.
    assert_eq!(place.asked_about_writes(), 1);
    let all = told.concat();
    assert!(!all.contains("_seen") && !all.contains("_known"), "{all}");
    assert_eq!(place.holds("a.txt"), "new");
}

#[tokio::test]
async fn what_the_turn_wrote_or_edited_itself_needs_no_reading() {
    let place = Place::new(vec![
        // New, and there but empty.
        write("new.txt", "one"),
        write("new.txt", "two"),
        edit("new.txt", "two", "three"),
        write("new.txt", "four"),
        write("empty.txt", "one"),
        // It holds that already.
        write("same.txt", "same"),
        done(),
    ])
    .await;
    place.put("empty.txt", "");
    place.put("same.txt", "same");

    place.turn().await;

    let told = place.told();
    assert!(told.iter().all(|it| it.contains("success")), "{told:?}");
    assert_eq!(place.holds("new.txt"), "four");
    assert_eq!(place.holds("empty.txt"), "one");
}

#[tokio::test]
async fn a_part_is_not_enough_and_an_edit_tells_nothing_of_the_rest() {
    let place = Place::new(vec![
        read_from("a.txt", 1, 2),
        edit("a.txt", "one", "1"),
        write("a.txt", "new"),
        read_from("a.txt", 1, 2),
        write("a.txt", "new"),
        read_from("a.txt", 3, 9),
        write("a.txt", "new"),
        done(),
    ])
    .await;
    place.put("a.txt", "one\ntwo\nthree\nfour\n");

    place.turn().await;

    let told = place.told();
    assert!(told[2].contains("have not read it"), "{}", told[2]);
    assert!(told[4].contains("only 2 of its 4 lines"), "{}", told[4]);
    assert!(told[6].contains("success"), "{}", told[6]);
}

#[tokio::test]
async fn nobody_is_asked_about_an_edit_that_finds_no_place_in_a_file_that_was_read() {
    let place = Place::new(vec![
        read("a.txt"),
        edit("a.txt", "one two too", "1"),
        edit("a.txt", "one", "1"),
        // Right again once the edit before it is made.
        edit("a.txt", "two", "one"),
        edit("a.txt", "one three", "done"),
        done(),
    ])
    .await;
    place.put("a.txt", "one two one\n");
    place.turn().await;
    let told = place.told();
    assert!(told[1].contains("not found"), "{}", told[1]);
    assert!(told[1].contains("one two one"), "{}", told[1]);
    assert!(told[2].contains("2 times"), "{}", told[2]);
    assert!(told[3].contains("success"), "{}", told[3]);
    assert!(told[4].starts_with("Error"), "{}", told[4]);
    assert_eq!(place.asked_about("edit_file"), 1);
    assert_eq!(place.holds("a.txt"), "one one one\n");
}

/// What the tool says of the edit shows lines of the file.
#[tokio::test]
async fn an_edit_of_a_file_that_was_not_read_is_asked_about_first() {
    let place = Place::new(vec![edit("a.txt", "there", "1"), done()]).await;
    place.put("a.txt", "one\n");
    place.turn().await;
    assert_eq!(place.asked_about("edit_file"), 1);
    assert!(place.told()[0].starts_with("Error"), "{}", place.told()[0]);
}

#[tokio::test]
async fn a_conversation_remembers_until_the_file_changes_or_it_is_cleared() {
    let script = [
        vec![read("a.txt"), done()],
        vec![write("a.txt", "two"), done()],
        vec![write("a.txt", "three"), done()],
        vec![read("a.txt"), write("a.txt", "three"), done()],
        vec![write("a.txt", "four"), done()],
    ];
    let place = Place::new(script.concat()).await;
    place.put("a.txt", "one");
    let conversation = place
        .ai
        .conversation()
        .read_before_replacing()
        .build()
        .await;
    let turn = async || {
        conversation.send("go").await.expect("it answers");
        place.told().last().expect("a tool ran").clone()
    };

    turn().await;
    assert!(turn().await.contains("success"));
    // Somebody else was there in between.
    place.put("a.txt", "somebody's");
    let refused = turn().await;
    assert!(refused.contains("has changed since"), "{refused}");
    assert_eq!(place.holds("a.txt"), "somebody's");
    assert!(turn().await.contains("success"));
    // The model has nothing left of what it read.
    conversation.clear().await;
    let refused = turn().await;
    assert!(refused.contains("have not read it"), "{refused}");
    assert_eq!(place.holds("a.txt"), "three");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_record_says_what_was_known_when_its_turn_began() {
    let script = vec![
        read("whole.txt"),
        read_from("part.txt", 1, 1),
        read("changed.txt"),
        done(),
        read("later.txt"),
        done(),
    ];
    let place = Place::new(script).await;
    for name in ["whole.txt", "part.txt", "changed.txt", "later.txt"] {
        place.put(name, "one\ntwo\n");
    }
    let chat = place.ai.conversation().read_before_replacing();
    let chat = chat.build().await;
    chat.send("go").await.expect("it answers");
    place.put("changed.txt", "three\n");

    let recorder = place.ai.record_run().await;
    let options = TurnOptions::default().record(&recorder);
    let turn = chat.send_with("go on", options).await;
    turn.expect("it answers");
    let record = recorder.finish().await.expect("there is one");

    let known = record.known_files.clone().expect("it was noted");
    let said: Vec<_> = known
        .iter()
        .map(|file| (file.path.to_str(), file.changed, file.read.is_some()))
        .collect();
    let expected = [
        (Some("changed.txt"), true, false),
        (Some("part.txt"), false, true),
        (Some("whole.txt"), false, false),
    ];
    assert_eq!(said, expected);
    let part = known[1].read.as_ref().expect("a part");
    assert_eq!((part.of, part.parts.as_slice()), (2, &[(1, 1)][..]));
    // It reads back, and no content is in it.
    let json = serde_json::to_value(&known).expect("JSON");
    assert!(!json.to_string().contains("one"), "{json}");
    assert_eq!(serde_json::from_value::<Vec<_>>(json).ok(), Some(known));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_agent_has_to_read_for_itself() {
    let hand_out = || Round::tool_call("call_d", "helper", json!({"task": "write it"}));
    let place = Place::new(vec![
        read("a.txt"),
        hand_out(),
        write("a.txt", "the agent's"),
        read("a.txt"),
        write("a.txt", "the agent's"),
        Round::text("written"),
        write("a.txt", "mine"),
        done(),
    ])
    .await;
    place.put("a.txt", "one");
    let config = AgentConfig::new("You help.")
        .with_name("helper")
        .with_tools(&["write_file", "read_file"]);
    let agent = Agent::create(&place.ai, config).expect("an agent");
    let agent = agent.start().await;
    let helper = Delegate::new("helper", "Ask the helper.", &agent);
    let prompt = place.ai.prompt("go").read_before_replacing();
    let prompt = prompt.with_delegate(helper);
    prompt.collect().await.expect("it answers");

    let requests = place.server.requests();
    let the_agents = tool_results(&requests[5]);
    assert!(the_agents[0].contains("have not read it"), "{the_agents:?}");
    assert!(the_agents[2].contains("success"), "{the_agents:?}");
    // And the one who asked has not read what the agent wrote.
    let told = place.told();
    assert!(told[2].contains("has changed since"), "{told:?}");
    assert_eq!(place.holds("a.txt"), "the agent's");
}

#[tokio::test]
async fn without_being_told_so_any_file_is_replaced() {
    let place = Place::new(vec![write("a.txt", "new"), done()]).await;
    place.put("a.txt", "one");
    place.ai.prompt("go").collect().await.expect("it answers");
    assert_eq!(place.holds("a.txt"), "new");
}

#[tokio::test]
async fn nobody_is_asked_about_a_tool_that_the_model_does_not_have() {
    let script = vec![Round::tool_call("call_b", "bash", json!({"command": "ls"}))];
    let place = Place::new(script.into_iter().chain([done()]).collect()).await;

    place.turn().await;

    let told = place.told();
    assert!(told[0].contains("bash"), "{told:?}");
    assert!(told[0].contains("not found"), "{told:?}");
    let asked = place.asked.lock().expect("unpoisoned");
    assert!(asked.is_empty(), "{asked:?}");
}
