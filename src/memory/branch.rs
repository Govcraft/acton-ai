//! Going back in a session: the session goes on from an earlier message,
//! and what came after it is kept under another name.
//!
//! The messages before the point are copied into a new conversation, and
//! the session is given that one. The old conversation keeps every message
//! it had and gets a session of its own, which says what took its place.
//!
//! That mark is a field in the text the settings of a session are kept as.
//! A new column would need a new schema version, and with it an earlier
//! build could no longer open the database. An earlier build doesn't know
//! the field: it lists the old chat like any other, and loses the mark when
//! it saves that chat's settings. So nothing but the listing depends on it.
//! Which chats hold the same messages is read from the messages.

use super::persistence::{self, failed, MAX_SESSION_TITLE_BYTES};
use super::{PersistenceError, PersistenceErrorKind, SessionInfo};
use crate::clock::EventTime;
use crate::types::{ConversationId, MessageId, TurnId};
use libsql::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The field of a session's settings that holds its mark.
const MARK: &str = "set_aside";

/// Settings that were no JSON object, beside a mark.
const OTHER_TEXT: &str = "set_aside_text";

/// How much of [`SessionBranch::before`] is kept, in characters.
const BEFORE_CHARS: usize = 200;

/// Where a session goes on from, and what becomes of what it had.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionBranch {
    /// The session. It keeps its name, settings, prompt, metadata, title,
    /// project and scheduled entries.
    pub session: String,
    /// The ID of the conversation it goes on with. A new one, so that the
    /// caller can prepare what goes by that ID, such as a records folder.
    pub conversation: ConversationId,
    /// How many messages it keeps, counted as
    /// [`SessionInfo::message_count`] counts. The one after them has to be
    /// a user message: the one gone back to, which is not kept.
    pub keep: usize,
    /// How many messages the caller believes the session holds. Nothing is
    /// done when the store holds another number.
    pub holding: usize,
    /// The turns whose notes go along. A turn without a note may be named
    /// too. The store can't tell which messages a note is about.
    pub notes: Vec<TurnId>,
    /// The name the old chat should get. When it is taken, the first free
    /// one of `name-2`, `name-3` and so on is used.
    pub set_aside_as: String,
    /// What the old chat is called when it is shown.
    pub title: Option<String>,
    /// The first words of the message gone back to, for a list. Cut to 200
    /// characters.
    pub before: String,
}

impl SessionBranch {
    /// `session`, which holds `holding` messages, goes on from its first
    /// `keep` in the new `conversation`. What it had is kept as
    /// `set_aside_as`.
    #[must_use]
    pub fn new(
        session: impl Into<String>,
        conversation: ConversationId,
        keep: usize,
        holding: usize,
        set_aside_as: impl Into<String>,
    ) -> Self {
        Self {
            session: session.into(),
            conversation,
            keep,
            holding,
            notes: Vec::new(),
            set_aside_as: set_aside_as.into(),
            title: None,
            before: String::new(),
        }
    }

    /// Copies the notes of these turns.
    #[must_use]
    pub fn with_notes(mut self, turns: Vec<TurnId>) -> Self {
        self.notes = turns;
        self
    }

    /// Gives the old chat a title.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Says which message was gone back to.
    #[must_use]
    pub fn before_message(mut self, words: impl Into<String>) -> Self {
        self.before = words.into();
        self
    }
}

/// The two chats after a [`SessionBranch`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Branched {
    /// The session as it goes on. Its `message_count` is the position of
    /// the next turn.
    pub session: SessionInfo,
    /// The old chat. This store has it claimed, until it is released.
    pub set_aside: SessionInfo,
}

/// What says that a chat was set aside for another that goes on from an
/// earlier message of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SetAside {
    /// The conversation that took its place.
    pub by: ConversationId,
    /// When, in the form of [`SessionInfo::last_active`].
    pub at: String,
    /// The first words of the message that was gone back to.
    pub before: String,
    /// Whether a list may show it under the chat that took its place. `false`
    /// once it is used again, and when that chat is gone.
    pub folded: bool,
}

/// A [`SetAside`] as it is stored: without what can be read elsewhere.
#[derive(Debug, Serialize, Deserialize)]
struct Mark {
    by: ConversationId,
    at: String,
    #[serde(default)]
    before: String,
}

impl From<Mark> for SetAside {
    fn from(mark: Mark) -> Self {
        Self {
            by: mark.by,
            at: mark.at,
            before: mark.before,
            folded: false,
        }
    }
}

// =============================================================================
// The mark in the settings
// =============================================================================

/// The settings as whoever saved them wrote them, and the mark.
pub(super) fn split(settings: Option<String>) -> (Option<String>, Option<SetAside>) {
    let Some(mut fields) = marked(settings.as_deref()) else {
        return (settings, None);
    };
    let mark = fields.remove(MARK);
    let mark = mark.and_then(|mark| serde_json::from_value::<Mark>(mark).ok());
    let settings = match fields.remove(OTHER_TEXT) {
        Some(Value::String(text)) => Some(text),
        _ if fields.is_empty() => None,
        _ => Some(Value::Object(fields).to_string()),
    };
    (settings, mark.map(SetAside::from))
}

/// New settings for a session whose stored ones may hold a mark.
pub(super) fn keeping_the_mark(stored: Option<&str>, new: Option<&str>) -> Option<String> {
    match marked(stored).and_then(|mut fields| fields.remove(MARK)) {
        Some(mark) => Some(with_mark(new, mark)),
        None => new.map(str::to_string),
    }
}

fn with_mark(settings: Option<&str>, mark: Value) -> String {
    let mut fields = match settings.map(|text| (text, serde_json::from_str(text))) {
        Some((_, Ok(Value::Object(fields)))) => fields,
        Some((text, _)) => Map::from_iter([(OTHER_TEXT.to_string(), text.into())]),
        None => Map::new(),
    };
    fields.insert(MARK.to_string(), mark);
    Value::Object(fields).to_string()
}

/// The fields of settings that hold a mark.
fn marked(settings: Option<&str>) -> Option<Map<String, Value>> {
    let settings = settings.filter(|text| text.contains(MARK))?;
    match serde_json::from_str(settings) {
        Ok(Value::Object(fields)) if fields.contains_key(MARK) => Some(fields),
        _ => None,
    }
}

/// Fills in [`SetAside::folded`] for sessions as they were read, each given
/// as its mark and when it was last active.
pub(super) async fn settle<'a>(
    conn: &Connection,
    sessions: impl Iterator<Item = (Option<&'a mut SetAside>, &'a str)>,
) -> Result<(), PersistenceError> {
    const OPERATION: &str = "read_set_aside_sessions";
    for (mark, last_active) in sessions {
        // Few chats are.
        let Some(mark) = mark else { continue };
        let mut found = conn
            .query(
                "SELECT 1 FROM sessions WHERE conversation_id = ?1 LIMIT 1",
                [mark.by.to_string()],
            )
            .await
            .map_err(failed(OPERATION))?;
        let replaced = found.next().await.map_err(failed(OPERATION))?.is_some();
        // Each turn that is saved moves the time.
        mark.folded = replaced && last_active <= mark.at.as_str();
    }
    Ok(())
}

// =============================================================================
// The branch
// =============================================================================

/// What `branch` was answered with, when it was done before: the session
/// has the conversation it asks for.
pub(super) async fn done_before(
    conn: &Connection,
    branch: &SessionBranch,
) -> Result<Option<Branched>, PersistenceError> {
    let session = persistence::resolve_session(conn, &branch.session)
        .await?
        .ok_or_else(|| PersistenceError::not_found("session", &branch.session))?;
    if session.conversation_id != branch.conversation {
        return Ok(None);
    }
    let set_aside = persistence::list_sessions(conn)
        .await?
        .into_iter()
        .find(|other| {
            let mark = other.set_aside.as_ref();
            mark.is_some_and(|mark| mark.by == branch.conversation)
        });
    match set_aside {
        Some(set_aside) => Ok(Some(Branched { session, set_aside })),
        None => Err(PersistenceError::not_found(
            "the chat set aside for",
            &branch.session,
        )),
    }
}

/// Copies what the session keeps, gives it the copy, and gives the old
/// conversation a session named `name`: all of it or nothing.
///
/// `None` when `name` was taken in the meantime.
pub(super) async fn branch_session(
    conn: &Connection,
    branch: &SessionBranch,
    name: &str,
    now: EventTime,
) -> Result<Option<Branched>, PersistenceError> {
    const OPERATION: &str = "branch_session";
    let title = branch.title.as_deref().map(str::trim);
    let title = title.filter(|title| !title.is_empty());
    if let Some(title) = title.filter(|title| title.len() > MAX_SESSION_TITLE_BYTES) {
        return Err(PersistenceError::too_large(
            "session title",
            title.len(),
            MAX_SESSION_TITLE_BYTES,
        ));
    }

    let work = conn
        .transaction_with_behavior(libsql::TransactionBehavior::Immediate)
        .await
        .map_err(failed(OPERATION))?;
    if persistence::resolve_session(&work, name).await?.is_some() {
        return Ok(None);
    }
    let old = persistence::resolve_session(&work, &branch.session)
        .await?
        .ok_or_else(|| PersistenceError::not_found("session", &branch.session))?;
    let kept = rows_to_keep(&work, &old.conversation_id, branch).await?;

    let new = branch.conversation.to_string();
    work.execute(
        "INSERT INTO conversations (id, agent_id) VALUES (?1, ?2)",
        [new.clone(), old.agent_id.to_string()],
    )
    .await
    .map_err(failed(OPERATION))?;
    for row in kept {
        // The time is copied too: messages are read in its order.
        work.execute(
            "INSERT INTO messages (id, conversation_id, role, content, tool_calls, tool_call_id,
                                   created_at, content_parts, elided_prefix)
             SELECT ?1, ?2, role, content, tool_calls, tool_call_id,
                    created_at, content_parts, elided_prefix
             FROM messages WHERE rowid = ?3",
            libsql::params![MessageId::new().to_string(), new.clone(), row],
        )
        .await
        .map_err(failed(OPERATION))?;
    }
    copy_notes(&work, &old.conversation_id, branch).await?;

    // The old chat gets the new row. The session's own has scheduled entries
    // that go by it.
    let mark = Mark {
        by: branch.conversation.clone(),
        at: now.to_sql().max(old.last_active.clone()),
        before: branch.before.chars().take(BEFORE_CHARS).collect(),
    };
    let mark = serde_json::to_value(&mark)
        .map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;
    let settings = persistence::session_settings(&work, &branch.session).await?;
    persistence::allow_several_chats(&work).await?;
    work.execute(
        "INSERT INTO sessions (name, conversation_id, agent_id, system_prompt, created_at,
                               last_active, metadata, project, settings, title)
         SELECT ?1, conversation_id, agent_id, system_prompt, created_at,
                last_active, metadata, project, ?2, ?3
         FROM sessions WHERE name = ?4",
        libsql::params![
            name.to_string(),
            with_mark(settings.as_deref(), mark),
            title.map(str::to_string),
            branch.session.clone(),
        ],
    )
    .await
    .map_err(failed(OPERATION))?;
    work.execute(
        "UPDATE sessions SET conversation_id = ?1, last_active = ?2 WHERE name = ?3",
        [new, now.to_sql(), branch.session.clone()],
    )
    .await
    .map_err(failed(OPERATION))?;

    let there = |found: Option<SessionInfo>, name: &str| {
        found.ok_or_else(|| PersistenceError::not_found("session", name))
    };
    let session = persistence::resolve_session(&work, &branch.session).await?;
    let set_aside = persistence::resolve_session(&work, name).await?;
    let branched = Branched {
        session: there(session, &branch.session)?,
        set_aside: there(set_aside, name)?,
    };
    work.commit().await.map_err(failed(OPERATION))?;
    Ok(Some(branched))
}

/// The rows of the messages to keep, in the order they are read.
async fn rows_to_keep(
    conn: &Connection,
    conversation: &ConversationId,
    branch: &SessionBranch,
) -> Result<Vec<i64>, PersistenceError> {
    const OPERATION: &str = "branch_session";
    let read = |e: libsql::Error| PersistenceError::deserialization_failed(e.to_string());
    let mut rows = conn
        .query(
            "SELECT rowid, role = 'user' AND elided_prefix IS NULL FROM messages
             WHERE conversation_id = ?1 ORDER BY created_at ASC, rowid ASC",
            [conversation.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;
    let mut all = Vec::new();
    let mut goes_back_to_a_question = false;
    while let Some(row) = rows.next().await.map_err(failed(OPERATION))? {
        if all.len() == branch.keep {
            goes_back_to_a_question = row.get::<i64>(1).map_err(read)? == 1;
        }
        all.push(row.get::<i64>(0).map_err(read)?);
    }
    if all.len() != branch.holding {
        return Err(PersistenceError::turn_out_of_place(
            branch.holding,
            all.len(),
        ));
    }
    if !goes_back_to_a_question {
        return Err(PersistenceError::new(
            PersistenceErrorKind::NoMessageToGoBackTo {
                position: branch.keep,
            },
        ));
    }
    all.truncate(branch.keep);
    Ok(all)
}

async fn copy_notes(
    conn: &Connection,
    from: &ConversationId,
    branch: &SessionBranch,
) -> Result<(), PersistenceError> {
    const OPERATION: &str = "branch_session";
    if branch.notes.is_empty() {
        return Ok(());
    }
    let turns: Vec<String> = branch.notes.iter().map(ToString::to_string).collect();
    let turns = serde_json::to_string(&turns)
        .map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;
    conn.execute(
        "INSERT INTO turn_notes (conversation_id, turn_id, note, created_at)
         SELECT ?1, turn_id, note, created_at FROM turn_notes
         WHERE conversation_id = ?2 AND turn_id IN (SELECT value FROM json_each(?3))
         ORDER BY seq",
        [branch.conversation.to_string(), from.to_string(), turns],
    )
    .await
    .map_err(failed(OPERATION))?;
    Ok(())
}

/// The names of the other sessions that hold some of the same messages,
/// the one used last first.
///
/// A copy begins with the same message as what it was copied from, with the
/// same time. So this needs no mark, and stays right when a chat between
/// two others is deleted.
pub(super) async fn also_in(
    conn: &Connection,
    session: &str,
) -> Result<Vec<String>, PersistenceError> {
    const OPERATION: &str = "sessions_with_the_same_messages";
    let mut rows = conn
        .query(
            "SELECT DISTINCT other.name, other.last_active
             FROM (SELECT m.* FROM messages m
                   JOIN sessions s ON s.conversation_id = m.conversation_id
                   WHERE s.name = ?1
                   ORDER BY m.created_at ASC, m.rowid ASC LIMIT 1) first
             JOIN messages same ON same.created_at = first.created_at
                  AND same.role = first.role AND same.content = first.content
             JOIN sessions other ON other.conversation_id = same.conversation_id
             WHERE other.name <> ?1
             ORDER BY other.last_active DESC, other.name",
            [session.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;
    let mut names = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed(OPERATION))? {
        names.push(
            row.get(0)
                .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        );
    }
    Ok(names)
}
