//! One project memory kept by several programs at once, as a desktop app
//! and the command line keep it.

use acton_ai::memory::{
    persistence::connect, ExportFacts, FactAction, FactAuthor, FactChange, FactError, FactExport,
    FactStore, FactStoreConfig, ForgetFact, ListFactEvents, ListFacts, NewFact, PersistenceConfig,
    SaveFact, UpdateFact,
};
use acton_ai::prelude::*;
use acton_ai::secrets::{SecretSource, Secrets};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// Set for a run of this test program that is one of the writers: the
/// folder they share.
const SHARED: &str = "ACTON_AI_TEST_MEMORY";
/// Which writer it is.
const WRITER: &str = "ACTON_AI_TEST_WRITER";
const WRITERS: u32 = 4;
const EACH: u32 = 15;
const PROJECT: &str = "/work/api";

/// The store as an application asks for it: the session database is there
/// from before, with facts in it.
fn place(shared: &Path) -> FactStoreConfig {
    FactStoreConfig::at(shared.join("project-memory.db"))
        .with_facts_from(shared.join("acton-ai.db"))
}

/// Adds one to the number the counting fact holds, as often as it takes to
/// have it counted: whoever was faster changed what the decision was made
/// on.
async fn count_one(store: &ActorHandle, author: &FactAuthor) {
    let known = store.ask(ListFacts {
        project: PROJECT.to_string(),
    });
    let known = known.await.expect("an answer").result.expect("the facts");
    let mut fact = known
        .into_iter()
        .find(|fact| fact.content.starts_with("Counted"))
        .expect("the counting fact");
    loop {
        let so_far: u32 = fact.content["Counted ".len()..].parse().expect("a number");
        let changed = store.ask(UpdateFact {
            project: PROJECT.to_string(),
            reference: fact.id.to_string(),
            change: FactChange {
                content: Some(format!("Counted {}", so_far + 1)),
                tags: None,
            },
            expected_revision: Some(fact.revision),
            author: author.clone(),
        });
        match changed.await.expect("an answer").result {
            Ok(_) => return,
            Err(FactError::ChangedSince { now }) => fact = *now,
            Err(other) => panic!("{other}"),
        }
    }
}

/// The process side of the test below. It does nothing in an ordinary run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writer() {
    let (Ok(shared), Ok(writer)) = (std::env::var(SHARED), std::env::var(WRITER)) else {
        return;
    };
    let shared = PathBuf::from(shared);
    let mut runtime = ActonApp::launch_async().await;
    // Ready, and off together once the test says so. Opening the store is
    // part of it: each finds facts that nobody has moved yet.
    std::fs::write(shared.join(format!("ready-{writer}")), "").expect("a file");
    wait_for(&shared.join("go"));
    let store = FactStore::start(&mut runtime, &place(&shared), SecretSource::default())
        .await
        .expect("the store opens");
    let author = FactAuthor::person().in_app(format!("app-{writer}"));
    for n in 0..EACH {
        let saved = store.ask(SaveFact {
            fact: NewFact {
                project: PROJECT.to_string(),
                content: format!("Writer {writer} says {n}"),
                tags: Vec::new(),
                author: author.clone(),
            },
            refuse_nearly_the_same: false,
        });
        saved.await.expect("an answer").result.expect("it is saved");
        count_one(&store, &author).await;
    }
    runtime.shutdown_all().await.expect("it stops");
}

fn wait_for(path: &Path) {
    let since = std::time::Instant::now();
    while !path.exists() {
        assert!(since.elapsed().as_secs() < 60, "no {}", path.display());
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// A session database as 0.43 left it, with one fact in it.
async fn older_database(path: &Path) {
    let (_database, conn) = connect(&PersistenceConfig::new(path.to_string_lossy()))
        .await
        .expect("a database");
    let id = acton_ai::types::MemoryId::new().to_string();
    let line = acton_ai::types::MemoryChangeId::new().to_string();
    conn.execute(
        "INSERT INTO memories (id, agent_id, content, project, origin, created_at, revision)
         VALUES (?1, '', 'Counted 0', '/work/api', 'person', '2026-12-25 21:00:00', 1)",
        [id.clone()],
    )
    .await
    .expect("a fact");
    conn.execute(
        "INSERT INTO memory_changes
             (id, memory_id, project, action, content, tags, origin, revision, created_at)
         VALUES (?1, ?2, '/work/api', 'saved', 'Counted 0', '[]', 'person', 1,
             '2026-12-25 21:00:00')",
        [line, id],
    )
    .await
    .expect("its history");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn programs_that_start_and_write_at_once_lose_nothing_of_each_others() {
    let dir = tempfile::tempdir().expect("a temp dir");
    older_database(&dir.path().join("acton-ai.db")).await;
    let this = std::env::current_exe().expect("this program");
    let writers: Vec<Child> = (0..WRITERS)
        .map(|writer| {
            Command::new(&this)
                .args(["writer", "--exact"])
                .env(SHARED, dir.path())
                .env(WRITER, writer.to_string())
                .stdout(Stdio::null())
                .spawn()
                .expect("a process")
        })
        .collect();
    for writer in 0..WRITERS {
        wait_for(&dir.path().join(format!("ready-{writer}")));
    }
    std::fs::write(dir.path().join("go"), "").expect("a file");
    for mut writer in writers {
        assert!(writer.wait().expect("it ends").success());
    }

    let mut runtime = ActonApp::launch_async().await;
    let store = FactStore::start(&mut runtime, &place(dir.path()), SecretSource::default())
        .await
        .expect("the store opens");
    let project = PROJECT.to_string();
    let facts = store.ask(ListFacts {
        project: project.clone(),
    });
    let facts = facts.await.expect("an answer").result.expect("the facts");
    let total = WRITERS * EACH;
    // The one that was there, once, with every change to it counted.
    assert_eq!(facts.len(), total as usize + 1);
    assert_eq!(facts[0].content, format!("Counted {total}"));
    assert_eq!(facts[0].revision, total + 1);
    let events = store.ask(ListFactEvents { project });
    let events = events.await.expect("an answer").result.expect("the lines");
    assert_eq!(events.len(), 1 + 2 * total as usize);
    runtime.shutdown_all().await.expect("it stops");
}

#[tokio::test]
async fn what_the_store_was_told_is_secret_is_in_no_text_and_no_tag() {
    const KEY: &str = "made-up-key-0123456789";
    let mut runtime = ActonApp::launch_async().await;
    let secrets = SecretSource::from(Secrets::new([KEY]));
    let store = FactStore::start(&mut runtime, &FactStoreConfig::in_memory(), secrets)
        .await
        .expect("the store opens");
    let saved = store.ask(SaveFact {
        fact: NewFact {
            project: PROJECT.to_string(),
            content: format!("Deploy with {KEY}"),
            tags: vec!["ci".to_string(), KEY.to_string()],
            author: FactAuthor::person(),
        },
        refuse_nearly_the_same: false,
    });
    let saved = saved.await.expect("an answer").result.expect("it is saved");
    assert_eq!(saved.fact.content, "Deploy with [redacted]");
    assert_eq!(saved.fact.tags, ["ci", "redacted"]);

    let changed = store.ask(UpdateFact {
        project: PROJECT.to_string(),
        reference: saved.fact.id.to_string(),
        change: FactChange {
            content: Some(format!("{KEY} is for CI")),
            tags: Some(vec![KEY.to_string()]),
        },
        expected_revision: None,
        author: FactAuthor::person(),
    });
    changed.await.expect("an answer").result.expect("a change");
    let events = store.ask(ListFactEvents {
        project: PROJECT.to_string(),
    });
    let events = events.await.expect("an answer").result.expect("the lines");
    assert_eq!(events.len(), 2);
    assert_eq!(events[1].content.as_deref(), Some("[redacted] is for CI"));
    assert!(!format!("{events:?}").contains(KEY));
    runtime.shutdown_all().await.expect("it stops");
}

/// One answer holds the facts and their history, and its file reads back as
/// what was written.
#[tokio::test]
async fn what_is_exported_reads_back_whole() {
    let mut runtime = ActonApp::launch_async().await;
    let place = FactStoreConfig::in_memory();
    let store = FactStore::start(&mut runtime, &place, SecretSource::default())
        .await
        .expect("the store opens");
    let author = FactAuthor::person().in_app("app");
    let mut ids = Vec::new();
    for (project, content) in [
        (PROJECT, "Kept"),
        (PROJECT, "Gone"),
        ("/work/other", "Elsewhere"),
    ] {
        let saved = store.ask(SaveFact {
            fact: NewFact {
                project: project.to_string(),
                content: content.to_string(),
                tags: vec!["one".to_string()],
                author: author.clone(),
            },
            refuse_nearly_the_same: false,
        });
        let saved = saved.await.expect("an answer").result.expect("it is saved");
        ids.push(saved.fact.id);
    }
    let forgotten = store.ask(ForgetFact {
        project: PROJECT.to_string(),
        reference: ids[1].to_string(),
        expected_revision: None,
        author,
    });
    let forgotten = forgotten.await.expect("an answer").result;
    forgotten.expect("it is forgotten");

    let export = store.ask(ExportFacts {
        project: PROJECT.to_string(),
    });
    let export = export.await.expect("an answer").result.expect("the facts");

    assert_eq!(export.project, PROJECT);
    let facts: Vec<_> = export.facts.iter().map(|fact| &fact.id).collect();
    assert_eq!(facts, [&ids[0]]);
    let history = export.history.iter().map(|line| (&line.fact, line.action));
    assert_eq!(
        history.collect::<Vec<_>>(),
        [
            (&ids[0], FactAction::Saved),
            (&ids[1], FactAction::Saved),
            (&ids[1], FactAction::Forgotten),
        ]
    );
    let file = export.to_json().expect("it is JSON");
    assert!(file.ends_with("}\n"), "{file}");
    let read: FactExport = serde_json::from_str(&file).expect("it reads back");
    assert_eq!(read, export);
    runtime.shutdown_all().await.expect("it stops");
}
