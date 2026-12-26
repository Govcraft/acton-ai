//! What an application's saved chats need from the `MemoryStore` actor: a
//! note per turn, and a list of sessions that carries none of what the
//! application stored in them.
//!
//! # Determinism
//!
//! Every write is `ask`ed, or sent ahead of a read the store handles after
//! it, so each assertion reads state the store has already written.

use acton_ai::memory::{
    CreateSession, DeleteSession, InitMemoryStore, ListConversations, ListSessionSummaries,
    LoadConversationHistory, LoadTurnNotes, MemoryStore, OperationCompleted, PersistenceConfig,
    PersistenceErrorKind, SaveSessionTurn, SessionCreated, SessionSummary, SessionTurn, TurnNote,
    UpdateSessionMetadata, MAX_TURN_NOTE_BYTES, SESSION_OPENING_CHARS,
};
use acton_ai::prelude::*;
use acton_ai::types::{ConversationId, TurnId};
use std::time::Duration;

/// A missing reply is a bug, not a slow database.
const REPLY_DEADLINE: Duration = Duration::from_secs(5);

async fn spawn_ready_store(runtime: &mut ActorRuntime) -> ActorHandle {
    let store = MemoryStore::spawn(runtime).await;
    store
        .send(InitMemoryStore {
            config: PersistenceConfig::in_memory(),
        })
        .await;
    store
        .ask_with_timeout(
            ListConversations {
                agent_id: AgentId::new(),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("store must answer once initialized");
    store
}

async fn create(store: &ActorHandle, name: &str, metadata: Option<&str>) -> ConversationId {
    let created: SessionCreated = store
        .ask_with_timeout(
            CreateSession {
                name: name.to_string(),
                agent_id: AgentId::new(),
                system_prompt: Some("a long system prompt".to_string()),
                metadata: metadata.map(str::to_string),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a create");
    created.result.expect("the session is created")
}

/// A turn of `session`: a question and its answer, either of which may be
/// missing, and the application's note about it.
fn turn(
    session: &str,
    conversation_id: &ConversationId,
    asked: Option<&str>,
    answered: Option<&str>,
    note: Option<TurnNote>,
) -> SessionTurn {
    SessionTurn {
        session: session.to_string(),
        conversation_id: conversation_id.clone(),
        asked: asked.map(Message::user).into_iter().collect(),
        compactions: Vec::new(),
        answered: answered.map(Message::assistant).into_iter().collect(),
        note,
    }
}

async fn notes(store: &ActorHandle, conversation_id: &ConversationId) -> Vec<TurnNote> {
    store
        .ask_with_timeout(
            LoadTurnNotes {
                conversation_id: conversation_id.clone(),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a load of notes")
        .result
        .expect("loading notes must not fail")
}

async fn history(store: &ActorHandle, conversation_id: &ConversationId) -> Vec<String> {
    store
        .ask_with_timeout(
            LoadConversationHistory {
                conversation_id: conversation_id.clone(),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a history load")
        .result
        .expect("loading a history must not fail")
        .iter()
        .map(|message| message.text().to_string())
        .collect()
}

async fn summaries(store: &ActorHandle) -> Vec<SessionSummary> {
    store
        .ask_with_timeout(ListSessionSummaries, REPLY_DEADLINE)
        .await
        .expect("the store must answer a list")
        .result
        .expect("listing must not fail")
}

#[tokio::test]
async fn notes_come_back_one_per_turn_in_the_order_the_turns_were_saved() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = spawn_ready_store(&mut runtime).await;
    let conversation_id = create(&store, "api", None).await;

    let answered = TurnNote::new(TurnId::new(), r#"{"rows":["read_file src/lib.rs"]}"#);
    // Stopped before it answered: the question is kept, and what the
    // person saw of the turn.
    let stopped = TurnNote::new(TurnId::new(), r#"{"stopped":true,"partial":"I was"}"#);
    // Failed before anything was worth keeping in the history. The note is
    // all there is of it.
    let failed = TurnNote::new(
        TurnId::new(),
        r#"{"error":"the provider could not be reached"}"#,
    );

    // Sent, not asked: the store's mailbox keeps them in order, and the
    // load behind them is answered after all four.
    for turn in [
        turn(
            "api",
            &conversation_id,
            Some("one?"),
            Some("one."),
            Some(answered.clone()),
        ),
        turn(
            "api",
            &conversation_id,
            Some("two?"),
            None,
            Some(stopped.clone()),
        ),
        turn("api", &conversation_id, None, None, Some(failed.clone())),
        // An application that keeps no note for a turn.
        turn(
            "api",
            &conversation_id,
            Some("three?"),
            Some("three."),
            None,
        ),
    ] {
        store.send(SaveSessionTurn { turn }).await;
    }

    assert_eq!(
        notes(&store, &conversation_id).await,
        [answered, stopped, failed]
    );
    // The notes are no part of the history a model is sent.
    assert_eq!(
        history(&store, &conversation_id).await,
        ["one?", "one.", "two?", "three?", "three."]
    );

    // Another conversation has none of them.
    let other = create(&store, "web", None).await;
    assert!(notes(&store, &other).await.is_empty());

    runtime.shutdown_all().await.expect("shutdown");
}

#[tokio::test]
async fn a_note_over_the_limit_is_refused_and_none_of_its_turn_is_saved() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = spawn_ready_store(&mut runtime).await;
    let conversation_id = create(&store, "api", None).await;

    let largest = TurnNote::new(TurnId::new(), "x".repeat(MAX_TURN_NOTE_BYTES));
    let saved = store
        .ask_with_timeout(
            SaveSessionTurn {
                turn: turn(
                    "api",
                    &conversation_id,
                    Some("one?"),
                    Some("one."),
                    Some(largest),
                ),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a save");
    assert_eq!(saved.result.expect("a note at the limit is saved"), 2);

    let too_long = TurnNote::new(TurnId::new(), "x".repeat(MAX_TURN_NOTE_BYTES + 1));
    let refused = store
        .ask_with_timeout(
            SaveSessionTurn {
                turn: turn(
                    "api",
                    &conversation_id,
                    Some("two?"),
                    Some("two."),
                    Some(too_long),
                ),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a save")
        .result
        .expect_err("a note over the limit is refused");
    assert!(
        matches!(
            refused.kind(),
            PersistenceErrorKind::TooLarge { bytes, limit, .. }
                if *bytes == MAX_TURN_NOTE_BYTES + 1 && *limit == MAX_TURN_NOTE_BYTES
        ),
        "{refused}"
    );
    assert!(
        refused.to_string().contains("nothing was saved"),
        "{refused}"
    );

    assert_eq!(history(&store, &conversation_id).await, ["one?", "one."]);
    assert_eq!(notes(&store, &conversation_id).await.len(), 1);

    runtime.shutdown_all().await.expect("shutdown");
}

#[tokio::test]
async fn a_turn_saved_twice_under_one_id_is_refused_whole() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = spawn_ready_store(&mut runtime).await;
    let conversation_id = create(&store, "api", None).await;
    let turn_id = TurnId::new();

    let save = |asked: &'static str, text: &'static str| {
        let turn = turn(
            "api",
            &conversation_id,
            Some(asked),
            None,
            Some(TurnNote::new(turn_id.clone(), text)),
        );
        store.ask_with_timeout(SaveSessionTurn { turn }, REPLY_DEADLINE)
    };
    save("one?", "first")
        .await
        .expect("answered")
        .result
        .expect("saved");
    save("one again?", "second")
        .await
        .expect("answered")
        .result
        .expect_err("a second note for the turn is refused");

    assert_eq!(history(&store, &conversation_id).await, ["one?"]);
    assert_eq!(notes(&store, &conversation_id).await[0].text, "first");

    runtime.shutdown_all().await.expect("shutdown");
}

#[tokio::test]
async fn deleting_a_session_removes_its_notes() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = spawn_ready_store(&mut runtime).await;
    let conversation_id = create(&store, "api", None).await;
    let kept = create(&store, "web", None).await;

    for (session, conversation) in [("api", &conversation_id), ("web", &kept)] {
        let note = TurnNote::new(TurnId::new(), session);
        store
            .send(SaveSessionTurn {
                turn: turn(
                    session,
                    conversation,
                    Some("one?"),
                    Some("one."),
                    Some(note),
                ),
            })
            .await;
    }
    let deleted: OperationCompleted = store
        .ask_with_timeout(
            DeleteSession {
                name: "api".to_string(),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer a delete");
    deleted.result.expect("the session is deleted");

    assert!(notes(&store, &conversation_id).await.is_empty());
    assert_eq!(notes(&store, &kept).await.len(), 1);

    runtime.shutdown_all().await.expect("shutdown");
}

#[tokio::test]
async fn the_light_list_has_what_a_sidebar_shows_and_nothing_an_app_stored() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = spawn_ready_store(&mut runtime).await;
    let api = create(&store, "api", Some(&"m".repeat(50_000))).await;
    let empty = create(&store, "empty", None).await;

    let long = "How do I ".to_string() + &"é".repeat(SESSION_OPENING_CHARS);
    store
        .send(SaveSessionTurn {
            turn: turn("api", &api, Some(&long), Some("Like this."), None),
        })
        .await;
    store
        .send(SaveSessionTurn {
            turn: turn("api", &api, Some("And then?"), Some("Then that."), None),
        })
        .await;
    // Metadata replaced after the fact is no part of the list either.
    let updated: OperationCompleted = store
        .ask_with_timeout(
            UpdateSessionMetadata {
                name: "api".to_string(),
                metadata: Some("n".repeat(50_000)),
            },
            REPLY_DEADLINE,
        )
        .await
        .expect("the store must answer an update");
    updated.result.expect("the metadata is replaced");

    let listed = summaries(&store).await;
    assert_eq!(listed.len(), 2);
    let of = |name: &str| listed.iter().find(|s| s.name == name).expect("listed");

    let session = of("api");
    assert_eq!(session.conversation_id, api);
    assert_eq!(session.message_count, 4);
    // The start of the first thing the person said, cut by characters.
    let opening = session.opening.as_deref().expect("an opening");
    assert_eq!(opening.chars().count(), SESSION_OPENING_CHARS);
    assert!(long.starts_with(opening), "{opening}");
    assert!(!session.created_at.is_empty() && !session.last_active.is_empty());
    assert_eq!(session.project, None);
    // The whole answer is far smaller than one session's metadata.
    let size = serde_json::to_string(&listed).expect("serializes").len();
    assert!(size < 2_000, "{size} bytes");

    let session = of("empty");
    assert_eq!(session.conversation_id, empty);
    assert_eq!(session.message_count, 0);
    assert_eq!(session.opening, None);

    runtime.shutdown_all().await.expect("shutdown");
}
