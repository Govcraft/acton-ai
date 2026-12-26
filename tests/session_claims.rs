//! One session is written by one store at a time, whoever runs the stores.
//!
//! Two stores on one database file stand for two programs: a chat in a
//! terminal and a window of another app, say. They share nothing but the
//! file and the folder of locks beside it.

use acton_ai::memory::{
    ClaimSession, CreateSession, DeleteSession, InitMemoryStore, MemoryStore, PersistenceConfig,
    PersistenceError, PersistenceErrorKind, ReleaseSession, ResolveSession, SessionClaim,
};
use acton_ai::prelude::*;
use std::path::{Path, PathBuf};

/// The actors, and a folder for the database.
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

    fn lock_file(&self, session: &str) -> PathBuf {
        let folder = self.folder.path().join("session-locks");
        folder.join(format!("{session}.lock"))
    }

    async fn store(&mut self, config: PersistenceConfig) -> ActorHandle {
        let store = MemoryStore::spawn(&mut self.runtime).await;
        store
            .ask(InitMemoryStore { config })
            .await
            .expect("the store answers")
            .result
            .expect("the database opens");
        store
    }

    async fn stop(mut self) {
        self.runtime.shutdown_all().await.expect("a clean shutdown");
    }
}

async fn claim(store: &ActorHandle, name: &str) -> SessionClaim {
    store
        .ask(ClaimSession {
            name: name.to_string(),
        })
        .await
        .expect("the store answers")
        .result
        .expect("the store is ready")
}

async fn release(store: &ActorHandle, name: &str) {
    store
        .ask(ReleaseSession {
            name: name.to_string(),
        })
        .await
        .expect("the store answers");
}

async fn create(store: &ActorHandle, name: &str) {
    store
        .ask(CreateSession::named(name, AgentId::new()))
        .await
        .expect("the store answers")
        .result
        .expect("the session is created");
}

async fn delete(store: &ActorHandle, name: &str) -> Result<(), PersistenceError> {
    store
        .ask(DeleteSession {
            name: name.to_string(),
        })
        .await
        .expect("the store answers")
        .result
}

async fn exists(store: &ActorHandle, name: &str) -> bool {
    store
        .ask(ResolveSession {
            name: name.to_string(),
        })
        .await
        .expect("the store answers")
        .result
        .expect("looked up")
        .is_some()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_claimed_in_one_store_is_open_elsewhere_for_another() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let mine = fixture.store(config.clone()).await;
    let theirs = fixture.store(config).await;

    assert_eq!(claim(&mine, "api").await, SessionClaim::Held);
    assert_eq!(claim(&mine, "api").await, SessionClaim::HeldHere);
    assert_eq!(claim(&theirs, "api").await, SessionClaim::OpenElsewhere);
    assert_eq!(claim(&theirs, "web").await, SessionClaim::Held);

    // A release by one that does not have it changes nothing.
    release(&theirs, "api").await;
    assert_eq!(claim(&theirs, "api").await, SessionClaim::OpenElsewhere);

    // One release lets it go, however often it was claimed.
    release(&mine, "api").await;
    assert_eq!(claim(&theirs, "api").await, SessionClaim::Held);
    assert_eq!(claim(&mine, "api").await, SessionClaim::OpenElsewhere);
    fixture.stop().await;
}

/// Requests that wait in one mailbox find what the ones before them left.
#[tokio::test(flavor = "multi_thread")]
async fn claims_and_releases_sent_together_are_answered_in_order() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let store = fixture.store(config).await;

    for _ in 0..20 {
        let (first, second, (), third, ()) = tokio::join!(
            biased;
            claim(&store, "api"),
            claim(&store, "api"),
            release(&store, "api"),
            claim(&store, "api"),
            release(&store, "api"),
        );
        assert_eq!(
            [first, second, third],
            [
                SessionClaim::Held,
                SessionClaim::HeldHere,
                SessionClaim::Held
            ]
        );
    }
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_open_elsewhere_is_not_deleted() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let mine = fixture.store(config.clone()).await;
    let theirs = fixture.store(config).await;
    create(&mine, "api").await;
    assert_eq!(claim(&theirs, "api").await, SessionClaim::Held);

    let refused = delete(&mine, "api").await.expect_err("it is open");
    assert!(refused.is_session_open_elsewhere(), "{refused}");
    assert_eq!(
        refused.kind(),
        &PersistenceErrorKind::SessionOpenElsewhere {
            name: "api".to_string()
        }
    );
    assert!(refused.to_string().contains("'api'"), "{refused}");
    assert!(exists(&mine, "api").await);

    release(&theirs, "api").await;
    delete(&mine, "api").await.expect("nobody has it open");
    assert!(!exists(&theirs, "api").await);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_deleted_session_is_nobodys_and_leaves_no_lock_file() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let mine = fixture.store(config.clone()).await;
    let theirs = fixture.store(config).await;
    create(&mine, "api").await;
    assert_eq!(claim(&mine, "api").await, SessionClaim::Held);
    assert!(fixture.lock_file("api").exists());

    delete(&mine, "api").await.expect("the store has it itself");

    #[cfg(unix)]
    assert!(!fixture.lock_file("api").exists());
    assert_eq!(claim(&theirs, "api").await, SessionClaim::Held);
    // A name nobody has, and that no session has, leaves nothing either.
    delete(&mine, "never").await.expect("it is gone");
    #[cfg(unix)]
    assert!(!fixture.lock_file("never").exists());
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_that_stops_lets_go_of_every_session() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let mine = fixture.store(config.clone()).await;
    let theirs = fixture.store(config).await;
    assert_eq!(claim(&mine, "api").await, SessionClaim::Held);
    assert_eq!(claim(&mine, "web").await, SessionClaim::Held);

    mine.stop().await.expect("the store stops");

    assert_eq!(claim(&theirs, "api").await, SessionClaim::Held);
    assert_eq!(claim(&theirs, "web").await, SessionClaim::Held);
    fixture.stop().await;
}

/// An actor that has a session open for as long as it runs. It claims the
/// session in the store and holds nothing itself.
#[acton_actor]
struct Writer;

/// Has a [`Writer`] claim a session, and answer with what came of it.
#[acton_message]
struct Open {
    store: ActorHandle,
    name: String,
}

#[acton_message]
struct Opened {
    claim: SessionClaim,
}

impl Request for Open {
    type Response = Opened;
}

/// The claim is the store's. An actor that asked for it can fail and be
/// started again by its supervisor, and the session is still this store's.
#[tokio::test(flavor = "multi_thread")]
async fn a_claim_outlives_the_actor_that_asked_for_it() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let mine = fixture.store(config.clone()).await;
    let theirs = fixture.store(config).await;

    let mut claims = Vec::new();
    for _ in 0..2 {
        let mut writer = fixture.runtime.new_actor::<Writer>();
        writer.mutate_on::<Open>(|_, envelope| {
            let reply = envelope.reply_envelope();
            let Open { store, name } = envelope.message().clone();
            Reply::pending(async move {
                let claim = claim(&store, &name).await;
                reply.send(Opened { claim }).await;
            })
        });
        let writer = writer.start().await;
        let opened = writer
            .ask(Open {
                store: mine.clone(),
                name: "api".to_string(),
            })
            .await
            .expect("the writer answers");
        claims.push(opened.claim);
        writer.stop().await.expect("the writer stops");
        // Nobody slips in while no writer is running.
        assert_eq!(claim(&theirs, "api").await, SessionClaim::OpenElsewhere);
    }

    assert_eq!(claims, [SessionClaim::Held, SessionClaim::HeldHere]);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn stores_that_name_other_folders_do_not_see_each_others_claims() {
    let mut fixture = Fixture::new().await;
    let named = fixture.folder.path().join("chat-locks");
    let config = fixture.config();
    let mine = fixture
        .store(config.clone().with_session_locks(&named))
        .await;
    let same = fixture
        .store(config.clone().with_session_locks(&named))
        .await;
    let other = fixture.store(config).await;

    assert_eq!(claim(&mine, "api").await, SessionClaim::Held);
    assert!(Path::new(&named).join("api.lock").exists());
    assert_eq!(claim(&same, "api").await, SessionClaim::OpenElsewhere);
    assert_eq!(claim(&other, "api").await, SessionClaim::Held);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_that_cannot_be_locked_can_still_be_used_and_deleted() {
    let mut fixture = Fixture::new().await;
    // A file stands where the folder of locks would go.
    std::fs::write(fixture.folder.path().join("session-locks"), b"").expect("written");
    let config = fixture.config();
    let store = fixture.store(config).await;

    for _ in 0..2 {
        let claimed = claim(&store, "api").await;
        assert!(
            matches!(&claimed, SessionClaim::Unprotected { why } if why.contains("session-locks")),
            "{claimed:?}"
        );
    }
    create(&store, "api").await;
    delete(&store, "api").await.expect("deleted unprotected");
    assert!(!exists(&store, "api").await);
    fixture.stop().await;
}

/// A session is claimed before it is created. One that never was leaves an
/// empty file, which the next store to start removes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_store_that_starts_clears_the_locks_of_sessions_that_never_were() {
    let mut fixture = Fixture::new().await;
    let config = fixture.config();
    let first = fixture.store(config.clone()).await;
    for name in ["saved", "typo", "open"] {
        assert_eq!(claim(&first, name).await, SessionClaim::Held);
    }
    create(&first, "saved").await;
    release(&first, "saved").await;
    release(&first, "typo").await;

    let second = fixture.store(config).await;

    assert!(fixture.lock_file("saved").exists());
    assert!(!fixture.lock_file("typo").exists());
    // Claimed and not created yet: it is still the first store's.
    assert_eq!(claim(&second, "open").await, SessionClaim::OpenElsewhere);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_with_no_database_claims_nothing() {
    let mut fixture = Fixture::new().await;
    let store = MemoryStore::spawn(&mut fixture.runtime).await;

    let refused = store
        .ask(ClaimSession {
            name: "api".to_string(),
        })
        .await
        .expect("the store answers")
        .result
        .expect_err("it has no database");

    assert!(refused.is_not_initialized(), "{refused}");
    fixture.stop().await;
}
