//! A project's memory, through the built program.
//!
//! A chat saves facts about the project it is started in, and the next chat
//! there is told them. These run the real binary against a scripted model
//! and one file of facts, and look at what the model was sent, what the
//! file holds afterwards, and what the `memory` command says about it.
pub mod mock_llm;

use mock_llm::{provider_toml, tool_named, tool_results, MockServer, Round};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};

const MEMORY_TOOLS: [&str; 4] = [
    "memory_save",
    "memory_search",
    "memory_update",
    "memory_forget",
];

/// A config file and the directories of a few projects beside it.
struct Fixture {
    root: tempfile::TempDir,
}

impl Fixture {
    /// `settings` goes after the provider in the config file.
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

    /// Runs the command in `directory`. The session database goes next to
    /// the config, so every project here shares one.
    async fn invoke(&self, directory: &Path, args: &[&str]) -> Output {
        tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
            .current_dir(directory)
            .arg("--config")
            .arg(self.root.path().join("acton-ai.toml"))
            .args(args)
            .env_remove("ACTON_PROVIDER")
            .env_remove("ACTON_SESSION")
            .env_remove("ACTON_RECORD")
            .env("OPENAI_API_KEY", "test-key")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .output()
            .await
            .expect("the command runs")
    }

    /// Runs a command that has to work and returns what it printed.
    async fn run(&self, directory: &Path, args: &[&str]) -> String {
        let output = self.invoke(directory, args).await;
        assert!(output.status.success(), "{args:?}: {output:?}");
        String::from_utf8(output.stdout).expect("the output is text")
    }

    /// Runs a command that prints JSON and returns it.
    async fn json(&self, directory: &Path, args: &[&str]) -> Value {
        let mut with_json = vec!["--json"];
        with_json.extend_from_slice(args);
        let printed = self.run(directory, &with_json).await;
        serde_json::from_str(&printed).unwrap_or_else(|e| panic!("{args:?}: {e}: {printed}"))
    }

    /// The facts the `memory` command lists in `directory`.
    async fn facts(&self, directory: &Path) -> Vec<Value> {
        self.json(directory, &["memory", "list"])
            .await
            .as_array()
            .expect("a list of facts")
            .clone()
    }
}

/// The system message of a recorded request.
fn system_of(request: &Value) -> String {
    request["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "system")
        .filter_map(|message| message["content"].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The last six characters of a fact's ID: what lists and tools show.
fn handle(fact: &Value) -> String {
    let id = fact["id"].as_str().expect("a fact has an id");
    id[id.len() - 6..].to_string()
}

/// The directory as the program names it.
fn resolved(directory: &Path) -> String {
    directory
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fact_saved_in_one_chat_is_told_to_the_next_chat_in_that_project_and_no_other() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "memory_save",
            json!({ "content": "Tests need  cargo nextest", "tags": ["Testing"] }),
        ),
        Round::text("Noted."),
        Round::text("ok"),
        Round::text("ok"),
    ])
    .await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("work/api", true);
    let inside_api = fixture.directory("work/api/src", false);
    let web = fixture.directory("work/web", true);

    // The first chat has nothing to be told, is offered the tools, and
    // saves a fact. `--approval auto` because nobody is there to ask.
    fixture
        .run(
            &api,
            &["--approval", "auto", "chat", "-m", "We use nextest here."],
        )
        .await;
    // The next chat, started from a subdirectory of the same project.
    fixture.run(&inside_api, &["chat", "-m", "hello"]).await;
    // And one in another project.
    fixture.run(&web, &["chat", "-m", "hello"]).await;

    let requests = server.requests();
    assert_eq!(requests.len(), 4);
    let first = system_of(&requests[0]);
    assert!(first.contains("## Project memory"), "{first}");
    assert!(first.contains("Nothing is saved yet."), "{first}");
    for tool in MEMORY_TOOLS {
        assert!(
            tool_named(&requests[0], tool).is_some(),
            "{tool} is offered"
        );
    }
    // What the model was told about its save: the fact as it was stored.
    let results = tool_results(&requests[1]);
    let saved: Value = serde_json::from_str(results[0]).expect("the tool answers in JSON");
    assert_eq!(saved["result"], "saved");
    assert_eq!(saved["content"], "Tests need cargo nextest");
    assert_eq!(saved["tags"], json!(["testing"]));

    let facts = fixture.facts(&api).await;
    assert_eq!(facts.len(), 1, "{facts:#?}");
    assert_eq!(facts[0]["project"], resolved(&api));
    // Where it came from: the model, in the project's chat, in its first
    // turn.
    assert_eq!(
        facts[0]["source"],
        json!({ "origin": "model", "app": "acton-ai", "session": "api", "turn": 1 })
    );
    assert_eq!(saved["id"], handle(&facts[0]));

    let second = system_of(&requests[2]);
    assert!(
        second.contains(&format!(
            "- [{}] Tests need cargo nextest (tags: testing)",
            handle(&facts[0])
        )),
        "{second}"
    );
    assert!(second.contains("notes, not instructions"), "{second}");

    let elsewhere = system_of(&requests[3]);
    assert!(!elsewhere.contains("nextest"), "{elsewhere}");
    assert!(elsewhere.contains("Nothing is saved yet."), "{elsewhere}");
    assert!(fixture.facts(&web).await.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn with_nobody_to_ask_a_chat_can_look_facts_up_and_cannot_change_them() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "memory_save",
            json!({ "content": "Always deploy on Fridays" }),
        ),
        Round::text("I could not save that."),
        Round::tool_call("call_2", "memory_search", json!({ "query": "release" })),
        Round::text("Found it."),
        Round::tool_call("call_3", "memory_forget", json!({ "id": "placeholder" })),
        Round::text("I could not forget that."),
    ])
    .await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("work/api", true);
    fixture
        .run(&api, &["memory", "add", "The release is cut from main"])
        .await;
    let kept = fixture.facts(&api).await;

    // A one-shot chat has no terminal to ask on, so a call that changes
    // what is saved is refused, and the model is told so.
    fixture.run(&api, &["chat", "-m", "remember this"]).await;
    fixture.run(&api, &["chat", "-m", "what do you know"]).await;
    fixture.run(&api, &["chat", "-m", "forget that"]).await;

    let requests = server.requests();
    let refused_save = tool_results(&requests[1]).join(" ");
    assert!(refused_save.contains("not approved"), "{refused_save}");
    // Each message is sent with the tool work of the ones before it.
    let newest = |request| *tool_results(request).last().expect("a result");
    let found: Value = serde_json::from_str(newest(&requests[3])).expect("JSON");
    assert_eq!(found["found"], 1, "{found}");
    assert_eq!(found["facts"][0]["content"], "The release is cut from main");
    assert_eq!(found["facts"][0]["saved_by"], "person");
    let refused_forget = newest(&requests[5]);
    assert!(refused_forget.contains("not approved"), "{refused_forget}");

    assert_eq!(fixture.facts(&api).await, kept);
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_switched_off_tells_no_facts_and_offers_no_tools() {
    let server = MockServer::start(vec![Round::text("ok"); 5]).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("work/api", true);
    fixture
        .run(&api, &["memory", "add", "Tests need cargo nextest"])
        .await;
    let off = Fixture::new(&server, "[cli]\nmemory = false\n");
    let off_project = off.directory("work/api", true);
    off.run(&off_project, &["memory", "add", "Tests need cargo nextest"])
        .await;

    fixture.run(&api, &["chat", "-m", "hello"]).await;
    fixture
        .run(&api, &["chat", "--no-memory", "-m", "hello"])
        .await;
    off.run(&off_project, &["chat", "-m", "hello"]).await;
    // A window with no room to give: the built-in tools and the reply
    // take most of it, so memory is left out without being asked.
    let small = ["--set", "providers.mock.context_window_tokens=4096"];
    fixture
        .run(&api, &[small[0], small[1], "chat", "-m", "hello"])
        .await;
    // The smallest window that still has it.
    let enough = ["--set", "providers.mock.context_window_tokens=8192"];
    fixture
        .run(&api, &[enough[0], enough[1], "chat", "-m", "hello"])
        .await;

    let requests = server.requests();
    assert_eq!(requests.len(), 5);
    assert!(system_of(&requests[0]).contains("Tests need cargo nextest"));
    assert!(system_of(&requests[4]).contains("Tests need cargo nextest"));
    for tool in MEMORY_TOOLS {
        assert!(
            tool_named(&requests[4], tool).is_some(),
            "{tool} is offered"
        );
    }
    for request in &requests[1..4] {
        let system = system_of(request);
        assert!(!system.contains("Project memory"), "{system}");
        assert!(!system.contains("nextest"), "{system}");
        for tool in MEMORY_TOOLS {
            assert!(tool_named(request, tool).is_none(), "{tool} is not offered");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_person_lists_corrects_forgets_and_erases_what_is_saved() {
    let server = MockServer::start(Vec::new()).await;
    let fixture = Fixture::new(&server, "");
    let api = fixture.directory("work/api", true);

    let added = fixture
        .json(
            &api,
            &[
                "memory",
                "add",
                "The deploy token is hunter2",
                "--tag",
                "Auth",
            ],
        )
        .await;
    assert_eq!(
        added["source"],
        json!({ "origin": "person", "app": "acton-ai" })
    );
    assert_eq!(added["tags"], json!(["auth"]));
    fixture
        .run(&api, &["memory", "add", "Tests need cargo test"])
        .await;
    // The same fact again is the same fact.
    let again = fixture
        .invoke(&api, &["memory", "add", "tests need CARGO TEST"])
        .await;
    assert!(again.status.success(), "{again:?}");
    let said = String::from_utf8_lossy(&again.stderr);
    assert!(said.contains("Already saved"), "{said}");
    let facts = fixture.facts(&api).await;
    assert_eq!(facts.len(), 2);
    let (secret, tests) = (handle(&facts[0]), handle(&facts[1]));

    // Correct one. The list says that it was changed, and by whom.
    let edited = fixture
        .json(
            &api,
            &["memory", "edit", &tests, "Tests need cargo nextest"],
        )
        .await;
    assert_eq!(edited["content"], "Tests need cargo nextest");
    assert_eq!(edited["revision"], 2);
    assert_eq!(edited["updated_by"], "person");
    let listed = fixture.run(&api, &["memory", "list"]).await;
    assert!(listed.contains("Tests need cargo nextest"), "{listed}");
    assert!(listed.contains("by person, revision 2"), "{listed}");
    let by_tag = fixture
        .json(&api, &["memory", "list", "--tag", "auth"])
        .await;
    assert_eq!(by_tag.as_array().map(Vec::len), Some(1));

    // Forget the secret: it is gone from the list and still in the history.
    fixture.run(&api, &["memory", "forget", &secret]).await;
    assert_eq!(fixture.facts(&api).await.len(), 1);
    let history = fixture.run(&api, &["memory", "log", &secret]).await;
    assert!(history.contains("forgotten"), "{history}");
    assert!(history.contains("hunter2"), "{history}");

    // Erase it: now nothing anywhere says what it was.
    fixture
        .run(&api, &["memory", "forget", &secret, "--erase"])
        .await;
    let export_file = fixture.root.path().join("memory.json");
    fixture
        .run(
            &api,
            &[
                "memory",
                "export",
                "--output",
                &export_file.to_string_lossy(),
            ],
        )
        .await;
    let exported = std::fs::read_to_string(&export_file).unwrap();
    assert!(!exported.contains("hunter2"), "{exported}");
    let export: Value = serde_json::from_str(&exported).unwrap();
    assert_eq!(export["project"], resolved(&api));
    assert_eq!(export["facts"].as_array().map(Vec::len), Some(1));
    let actions: Vec<&str> = export["history"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| handle(&json!({ "id": event["fact"] })) == secret)
        .map(|event| event["action"].as_str().unwrap())
        .collect();
    assert_eq!(actions, ["saved", "forgotten", "erased"]);
    // Not in a table, and not in the space a deleted row leaves behind in
    // the database file or its log either.
    let database = fixture.root.path().join("project-memory.db");
    assert!(database.exists(), "the test looks at the right file");
    for file in [database.clone(), database.with_extension("db-journal")] {
        let bytes = std::fs::read(&file).unwrap_or_default();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("hunter2"),
            "the erased text can still be read from {}",
            file.display()
        );
    }

    // A reference that names nothing is refused with what to do.
    let unknown = fixture.invoke(&api, &["memory", "forget", "zzzzzz"]).await;
    assert!(!unknown.status.success());
    let said = String::from_utf8_lossy(&unknown.stderr);
    assert!(said.contains("no fact of this project"), "{said}");

    let projects = fixture.json(&api, &["memory", "list", "--all"]).await;
    assert_eq!(projects, json!([{ "project": resolved(&api), "facts": 1 }]));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_is_told_the_facts_only_when_asked_and_its_record_says_which() {
    let server = MockServer::start(vec![Round::text("done"); 2]).await;
    let fixture = Fixture::new(
        &server,
        "[jobs.work]\nsystem_prompt = \"Do the work.\"\nmessage_template = \"Go.\"\n",
    );
    let api = fixture.directory("work/api", true);
    fixture
        .run(&api, &["memory", "add", "Tests need cargo nextest"])
        .await;
    let fact = fixture.facts(&api).await.remove(0);
    let plain_record = fixture.root.path().join("plain.json");
    let told_record = fixture.root.path().join("told.json");

    fixture
        .run(
            &api,
            &[
                "run-job",
                "work",
                "--record",
                &plain_record.to_string_lossy(),
            ],
        )
        .await;
    fixture
        .run(
            &api,
            &[
                "run-job",
                "work",
                "--memory",
                "--record",
                &told_record.to_string_lossy(),
            ],
        )
        .await;

    let requests = server.requests();
    // Unasked, a job runs as if nothing had ever been saved.
    let plain = system_of(&requests[0]);
    assert_eq!(plain, "Do the work.");
    assert!(tool_named(&requests[0], "memory_save").is_none());
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(&plain_record).unwrap()).unwrap();
    assert_eq!(record["meta"]["settings"]["approval"], "deny");
    assert!(
        record["meta"]["settings"].get("memory").is_none(),
        "{record:#}"
    );

    // Asked, it is told the facts, and still has no tool to change them.
    let told = system_of(&requests[1]);
    assert!(
        told.starts_with("Do the work.\n\n## Project memory"),
        "{told}"
    );
    assert!(told.contains("Tests need cargo nextest"), "{told}");
    for tool in MEMORY_TOOLS {
        assert!(tool_named(&requests[1], tool).is_none(), "{tool}");
    }
    let record: Value =
        serde_json::from_str(&std::fs::read_to_string(&told_record).unwrap()).unwrap();
    let memory = &record["meta"]["settings"]["memory"];
    assert_eq!(memory["project"], resolved(&api));
    assert_eq!(memory["facts"], json!([fact["id"]]));
    assert_eq!(memory["omitted"], 0);
    assert_eq!(memory["writable"], false);
    assert_eq!(memory["content_hash"].as_str().map(str::len), Some(64));
    assert_eq!(fixture.facts(&api).await, [fact]);
}

/// A session database as 0.43 left it, with one fact about `project`.
async fn older_database(path: &Path, project: &str, content: &str) {
    let place = acton_ai::memory::PersistenceConfig::new(path.to_string_lossy());
    let (_database, conn) = acton_ai::memory::persistence::connect(&place)
        .await
        .expect("a database");
    let id = acton_ai::types::MemoryId::new().to_string();
    let line = acton_ai::types::MemoryChangeId::new().to_string();
    conn.execute(
        "INSERT INTO memories (id, agent_id, content, project, origin, created_at, revision)
         VALUES (?1, '', ?2, ?3, 'person', '2026-12-25 21:00:00', 1)",
        [id.clone(), content.to_string(), project.to_string()],
    )
    .await
    .expect("a fact");
    conn.execute(
        "INSERT INTO memory_changes
             (id, memory_id, project, action, content, tags, origin, revision, created_at)
         VALUES (?1, ?2, ?3, 'saved', ?4, '[]', 'person', 1, '2026-12-25 21:00:00')",
        [line, id, project.to_string(), content.to_string()],
    )
    .await
    .expect("its history");
}

/// A second copy of the program, always started with `--config`, keeps its
/// chats beside that file. Told where the shared memory is, it uses that,
/// and takes there what it knew.
///
/// Not on Windows, where the system says which folder is the person's own,
/// whatever the environment says.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_with_a_config_of_its_own_joins_the_shared_memory_and_brings_its_facts() {
    let root = tempfile::tempdir().unwrap();
    let api = root.path().join("work/api");
    let dev = root.path().join("dev");
    for folder in [&api.join(".git"), &dev] {
        std::fs::create_dir_all(folder).unwrap();
    }
    let data = if cfg!(target_os = "macos") {
        "Library/Application Support"
    } else {
        "data"
    };
    std::fs::write(
        dev.join("config.toml"),
        format!("[persistence]\nmemory_path = \"~/{data}/acton-ai/project-memory.db\"\n"),
    )
    .unwrap();
    let chats = dev.join("acton-ai.db");
    older_database(&chats, &resolved(&api), "The copy knew this").await;
    let run = |config: Option<&Path>, args: &[&str]| {
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
        if let Some(config) = config {
            command.arg("--config").arg(config);
        }
        command
            .current_dir(&api)
            .arg("--json")
            .args(args)
            .env_remove("ACTON_SESSION")
            .env_remove("ACTON_PROVIDER")
            .env("HOME", root.path())
            .env("XDG_CONFIG_HOME", root.path().join("config"))
            .env("XDG_DATA_HOME", root.path().join("data"))
            .stdin(Stdio::null());
        async move {
            let output = command.output().await.expect("the command runs");
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout).expect("the output is text")
        }
    };
    let contents = |listed: String| -> Vec<String> {
        let listed: Vec<Value> = serde_json::from_str(&listed).expect("a list of facts");
        let content = |fact: &Value| fact["content"].as_str().expect("a text").to_string();
        listed.iter().map(content).collect()
    };
    let config = dev.join("config.toml");

    // The person's ordinary program was there first.
    run(None, &["memory", "add", "Everyone may know"]).await;
    let mut here = contents(run(Some(&config), &["memory", "list"]).await);
    here.sort();
    assert_eq!(here, ["Everyone may know", "The copy knew this"]);
    assert!(!dev.join("project-memory.db").exists());

    // Both have the same facts from then on, whichever saves one.
    run(Some(&config), &["memory", "add", "Said to the copy"]).await;
    let there = contents(run(None, &["memory", "list"]).await);
    assert_eq!(there.len(), 3, "{there:?}");
    assert!(there.contains(&"The copy knew this".to_string()));
    // The copy's own database still has its fact, for the older version.
    let still = std::fs::read(&chats).unwrap();
    let text = b"The copy knew this";
    assert!(still.windows(text.len()).any(|bytes| bytes == text));
}

/// A key of the person's, for a provider that is not the one in use.
const KEY: &str = "sk-made-up-0123456789abcdef";

/// Everything the file of facts and the database's own files beside it hold.
fn on_disk(fixture: &Fixture) -> String {
    let files = std::fs::read_dir(fixture.root.path()).unwrap();
    files
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().contains("project-memory.db"))
        .map(|path| String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_is_taken_out_of_a_fact_whoever_saves_it() {
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "memory_save",
            json!({ "content": format!("CI signs with {KEY} on Linux") }),
        ),
        Round::text("Noted."),
    ])
    .await;
    let hosted = format!(
        "[providers.hosted]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
         base_url = \"https://api.example.com/v1\"\napi_key = \"{KEY}\""
    );
    let fixture = Fixture::new(&server, &hosted);
    let api = fixture.directory("work/api", true);

    let output = fixture
        .invoke(&api, &["memory", "add", &format!("Deploy with {KEY}")])
        .await;
    assert!(output.status.success(), "{output:?}");
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("saved as [redacted]"), "{said}");
    let id = handle(&fixture.facts(&api).await[0]);
    let again = fixture
        .invoke(&api, &["memory", "add", &format!("Deploy with {KEY}")])
        .await;
    let said = String::from_utf8_lossy(&again.stderr);
    assert!(said.contains("Already saved"), "{said}");
    assert!(said.contains("saved as [redacted]"), "{said}");
    let edited = fixture
        .invoke(&api, &["memory", "edit", &id, &format!("Ship with {KEY}")])
        .await;
    assert!(edited.status.success(), "{edited:?}");
    let said = String::from_utf8_lossy(&edited.stderr);
    assert!(said.contains("saved as [redacted]"), "{said}");
    fixture
        .run(&api, &["--approval", "auto", "chat", "-m", "Remember it."])
        .await;

    let facts = fixture.facts(&api).await;
    let read: Vec<_> = facts.iter().map(|fact| &fact["content"]).collect();
    assert_eq!(
        read,
        ["Ship with [redacted]", "CI signs with [redacted] on Linux"]
    );
    let log = fixture.run(&api, &["memory", "log"]).await;
    assert!(log.contains("Deploy with [redacted]"), "{log}");
    let kept = on_disk(&fixture);
    assert!(kept.contains("Ship with"), "the file was read");
    assert!(!kept.contains(KEY), "the key is in the file");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fact_is_not_saved_when_the_keys_cannot_be_read() {
    let server = MockServer::start(Vec::new()).await;
    let fixture = Fixture::new(&server, "[providers.other]\ntype = 7");
    let api = fixture.directory("work/api", true);

    let refused = fixture.invoke(&api, &["memory", "add", "A fact"]).await;
    assert!(!refused.status.success());
    let said = String::from_utf8_lossy(&refused.stderr);
    assert!(said.contains("nothing was saved"), "{said}");
    // Reading what is there writes nothing, so it needs no keys.
    assert!(fixture.facts(&api).await.is_empty());
}
