//! Database schema and query functions for persistence.
//!
//! This module provides pure functions for database operations, taking
//! connections as parameters and returning results. All functions are
//! async and use libSQL for database access.

use crate::checkpoint::{
    decode_row, encode_record, CheckpointColumns, CheckpointRecord, CheckpointStatus,
};
use crate::clock::EventTime;
use crate::memory::branch::{self, SetAside};
use crate::memory::embeddings::{Embedding, Memory, ScoredMemory};
use crate::memory::error::PersistenceError;
use crate::memory::note::{self, Noted};
use crate::messages::{Content, Message, MessageRole};
use crate::owner_only;
use crate::types::{AgentId, CheckpointId, ConversationId, MemoryId, MessageId, TurnId};
use libsql::{Connection, Database};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Database schema version for migrations.
///
/// Version 3 added the nullable `sessions.metadata` column. A database
/// written at version 2 is upgraded in place by [`initialize_schema`], which
/// adds the column when it is missing and leaves everything else untouched.
///
/// Version 4 added the nullable `messages.content_parts` column, which holds
/// a message's ordered text and image parts as JSON when the message carries
/// an image. Text-only messages leave it `NULL`, so a database written by an
/// older version reads back unchanged and an older reader still finds every
/// message's text in `content`.
///
/// Version 5 added the nullable `messages.elided_prefix` column. It is set
/// on a row that holds a compaction summary, to the number of earlier
/// messages the summary took the place of, so a session read back holds the
/// summary and not also everything it covers. Every other row leaves it
/// `NULL`, and so does a summary saved by an older version.
///
/// Version 6 added the nullable `sessions.project` column and a unique index
/// over it. A session that is a project's own chat names the project's root
/// directory there; every other session leaves it `NULL`, so sessions
/// written by an older version keep their names and read back unchanged.
///
/// Version 7 added what a project's fact carries to `memories`: `project`,
/// `origin`, `session`, `turn`, `updated_at`, `updated_by` and `revision`,
/// with an index over `project`. A memory saved without them, by an older
/// version or through [`save_memory`], leaves all but `revision` `NULL` and
/// belongs to no project. It also added the `memory_changes` table, one row
/// for each time a fact was saved, changed or forgotten. A row there names
/// its fact without a foreign key, because it has to outlive the fact.
///
/// Version 8 lets a project have several chats: the unique index over
/// `sessions.project` became a plain one. No column changed. Since this
/// version the setup also removes the rows of older versions from
/// `schema_version`, because a build looks only for its own.
///
/// A build from before version 8 must not share a database with this one.
/// It knows nothing of the lock that keeps a session to one process, and
/// it expects a project to have one chat. What it does on a database this
/// build has opened: it runs its setup again, which puts its unique index
/// back. That fails, before anything is read or written, when a project
/// already has two chats. Otherwise it goes on as before, and this build
/// takes the index out again the next time it starts or makes a project's
/// second chat.
///
/// Version 9 added the nullable `sessions.settings` column: what a chat
/// remembers of the settings its person changed in it, as text the chat
/// writes and reads. The library never reads it. A session that has none
/// leaves it `NULL`, and an older build does not ask for the column.
///
/// Version 10 added the `turn_notes` table: one opaque text per turn that
/// an application gives with [`SessionTurn`] and reads back with
/// [`load_turn_notes`]. The library never reads a note and never sends one
/// to a model. An older build does not know the table and leaves it alone.
///
/// From version 10 on, a build refuses a database whose version is above
/// its own, with [`PersistenceErrorKind::NewerSchema`](super::error::PersistenceErrorKind::NewerSchema),
/// and changes nothing in it. Builds up to version 9 do not: they run their
/// own setup on it and go on, as described above.
pub const SCHEMA_VERSION: u32 = 10;

/// The longest note a turn can carry, in bytes.
///
/// A note holds what an application drew for one turn. A megabyte is room
/// for a long turn's tool rows and partial text, and keeps one runaway turn
/// from growing the database, and every later load of the session, without
/// bound.
pub const MAX_TURN_NOTE_BYTES: usize = 1024 * 1024;

/// The column a compaction summary keeps the count of messages it replaced
/// in.
const MESSAGE_ELIDED_COLUMN: &str = "elided_prefix";

/// The column a message with images keeps its ordered parts in.
const MESSAGE_PARTS_COLUMN: &str = "content_parts";

/// The column an embedder keeps its own per-session state in.
///
/// Free-form text — JSON by convention — that the store never interprets.
/// Named here so the migration and the fresh-schema definition agree.
const SESSION_METADATA_COLUMN: &str = "metadata";

/// The column that holds what a chat remembers of its settings.
const SESSION_SETTINGS_COLUMN: &str = "settings";

/// The column that holds what the person calls a session.
const SESSION_TITLE_COLUMN: &str = "title";

/// The column a project's own chat names its project in.
const SESSION_PROJECT_COLUMN: &str = "project";

/// The columns a project's fact adds to a memory, each with its type, in
/// the order schema version 7 added them.
const MEMORY_FACT_COLUMNS: [(&str, &str); 7] = [
    ("project", "TEXT"),
    ("origin", "TEXT"),
    ("session", "TEXT"),
    ("turn", "INTEGER"),
    ("updated_at", "TEXT"),
    ("updated_by", "TEXT"),
    ("revision", "INTEGER NOT NULL DEFAULT 1"),
];

/// Finds a project's facts without reading every memory. Created after the
/// column exists, so it is not part of [`CREATE_SCHEMA`].
const CREATE_MEMORY_PROJECT_INDEX: &str =
    "CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project)";

/// Finds a project's chats. Created after the column is known to exist, so
/// it is not part of [`CREATE_SCHEMA`]: that batch runs first, against a
/// table an older version may have written.
const CREATE_SESSION_PROJECT_INDEX: &str = "CREATE INDEX IF NOT EXISTS \
    idx_sessions_by_project ON sessions(project) WHERE project IS NOT NULL";

/// Up to schema version 7 a project had one chat, and a unique index of
/// this name held that. A project can have several since version 8, so the
/// index goes. A build from before version 8 that opens the database puts
/// it back, which is why it is also dropped before a project's second chat
/// is made.
const DROP_ONE_CHAT_PER_PROJECT: &str = "DROP INDEX IF EXISTS idx_sessions_project";

/// SQL statements for schema creation.
const CREATE_SCHEMA: &str = r"
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_conversations_agent_id ON conversations(agent_id);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT,
    tool_call_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    content_parts TEXT,
    elided_prefix INTEGER
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id ON messages(conversation_id);

CREATE TABLE IF NOT EXISTS turn_notes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_id TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (conversation_id, turn_id)
);
CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    project TEXT,
    origin TEXT,
    session TEXT,
    turn INTEGER,
    updated_at TEXT,
    updated_by TEXT,
    revision INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_memories_agent_id ON memories(agent_id);

CREATE TABLE IF NOT EXISTS agent_state (
    agent_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    name TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    system_prompt TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_active TEXT NOT NULL DEFAULT (datetime('now')),
    metadata TEXT,
    project TEXT,
    settings TEXT,
    title TEXT
);

CREATE TABLE IF NOT EXISTS heartbeat_entries (
    id TEXT PRIMARY KEY,
    session_name TEXT NOT NULL REFERENCES sessions(name) ON DELETE CASCADE,
    summary TEXT NOT NULL,
    schedule TEXT,
    tools TEXT,
    last_run TEXT,
    next_due TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_heartbeat_session ON heartbeat_entries(session_name);
CREATE INDEX IF NOT EXISTS idx_heartbeat_status ON heartbeat_entries(status);

CREATE TABLE IF NOT EXISTS memory_relations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_memory_relations_source ON memory_relations(source_id);
CREATE INDEX IF NOT EXISTS idx_memory_relations_target ON memory_relations(target_id);

CREATE TABLE IF NOT EXISTS memory_tags (
    memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    PRIMARY KEY (memory_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_memory_tags_tag ON memory_tags(tag);

CREATE TABLE IF NOT EXISTS memory_changes (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    project TEXT NOT NULL,
    action TEXT NOT NULL,
    content TEXT,
    tags TEXT,
    origin TEXT NOT NULL,
    session TEXT,
    turn INTEGER,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_changes_project ON memory_changes(project);
CREATE INDEX IF NOT EXISTS idx_memory_changes_memory ON memory_changes(memory_id);

CREATE TABLE IF NOT EXISTS turn_checkpoints (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    fingerprint TEXT NOT NULL,
    format_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    rounds_completed INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    usage TEXT NOT NULL,
    messages TEXT NOT NULL,
    tool_calls TEXT NOT NULL,
    final_text TEXT,
    stop_reason TEXT,
    structured_output TEXT,
    pending_round TEXT,
    resume_attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_status ON turn_checkpoints(status);
CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_conversation
    ON turn_checkpoints(conversation_id);
";

/// Configuration for the persistence layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistenceConfig {
    /// Path to the database file
    pub db_path: String,
    /// The folder where sessions are locked, so that one store at a time
    /// writes to each. `None` is a folder of the database's own, beside it:
    /// see [`with_session_locks`](Self::with_session_locks).
    pub session_locks: Option<PathBuf>,
}

impl PersistenceConfig {
    /// Creates a new persistence config with the given database path.
    #[must_use]
    pub fn new(db_path: impl Into<String>) -> Self {
        Self {
            db_path: db_path.into(),
            session_locks: None,
        }
    }

    /// Creates a config for an in-memory database (for testing).
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            db_path: ":memory:".to_string(),
            session_locks: None,
        }
    }

    /// Creates a config for a specific agent's database.
    #[must_use]
    pub fn for_agent(agent_id: &AgentId, base_path: &Path) -> Self {
        let db_path = base_path
            .join(format!("{}.db", agent_id))
            .to_string_lossy()
            .to_string();
        Self::new(db_path)
    }

    /// Locks sessions in `folder` and not in `session-locks` beside the
    /// database.
    ///
    /// Two stores keep out of each other's sessions only when they lock
    /// them in the same folder. The default follows the database, so any
    /// two programs on one database do. Name a folder only for a database
    /// that no store with another folder opens, or for one given as a
    /// `file:` address, which has no default.
    #[must_use]
    pub fn with_session_locks(mut self, folder: impl Into<PathBuf>) -> Self {
        self.session_locks = Some(folder.into());
        self
    }

    /// Returns true if this is an in-memory database.
    #[must_use]
    pub fn is_in_memory(&self) -> bool {
        self.db_path == ":memory:"
    }
}

impl Default for PersistenceConfig {
    fn default() -> Self {
        Self::new("acton-ai.db")
    }
}

/// Agent state snapshot for persistence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStateSnapshot {
    /// The agent ID
    pub agent_id: AgentId,
    /// Current conversation ID (if any)
    pub conversation_id: Option<ConversationId>,
    /// Current conversation messages
    pub conversation: Vec<Message>,
    /// The agent's system prompt
    pub system_prompt: String,
}

/// Opens a database connection.
///
/// # Arguments
///
/// * `config` - The persistence configuration
///
/// # Returns
///
/// A database handle on success.
///
/// # Errors
///
/// Returns an error if the database cannot be opened.
pub async fn open_database(config: &PersistenceConfig) -> Result<Database, PersistenceError> {
    let builder = if config.is_in_memory() {
        libsql::Builder::new_local(":memory:")
    } else {
        // A `file:` name is a URI with options, not a path to make.
        if !config.db_path.starts_with("file:") {
            keep_from_others(Path::new(&config.db_path));
        }
        libsql::Builder::new_local(&config.db_path)
    };

    let db = builder
        .build()
        .await
        .map_err(|e| PersistenceError::database_open(&config.db_path, e.to_string()))?;

    Ok(db)
}

/// Makes the database file the owner's alone before SQLite opens it.
///
/// It holds whole chats and the facts saved from them. SQLite would create
/// it with the mode the umask leaves, readable by every account on most
/// machines, and gives its `-wal` and `-shm` files the mode of the database.
/// So a missing database is created empty and private first, which SQLite
/// takes for a new one, and one an earlier version left readable is taken
/// back, with its two companions.
///
/// A failure here is not a reason to refuse the chat: a database that
/// cannot be created fails in `build` a moment later with the path in the
/// message, and one whose mode cannot be changed is still the person's to
/// use. It is logged.
fn keep_from_others(path: &Path) {
    let companion = |suffix: &str| {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        PathBuf::from(name)
    };
    let kept = owner_only::file(path)
        .and_then(|()| owner_only::keep(&companion("-wal")))
        .and_then(|()| owner_only::keep(&companion("-shm")));
    if let Err(error) = kept {
        tracing::warn!(
            path = %path.display(),
            %error,
            "could not make the database readable by its owner only",
        );
    }
}

/// How long a connection waits for another process to finish with the
/// database before it gives up.
///
/// Several runs started together, as an eval does, all open the same file.
/// SQLite lets one of them write at a time, and without a wait the others
/// fail at once with "database is locked". Each write here is short, so the
/// wait is long only when something is wrong.
pub const BUSY_WAIT: Duration = Duration::from_secs(30);

/// Opens the database and returns a connection that is ready to use: it
/// waits its turn when another process is writing, and the schema is there.
///
/// This is the way to open the database. The handle is returned with the
/// connection because an in-memory database lives only as long as it does.
///
/// # Errors
///
/// Returns an error if the database cannot be opened, or
/// [`PersistenceErrorKind::Busy`](super::error::PersistenceErrorKind::Busy)
/// if another process kept it busy for longer than [`BUSY_WAIT`].
pub async fn connect(
    config: &PersistenceConfig,
) -> Result<(Database, Connection), PersistenceError> {
    let db = open_database(config).await?;
    let conn = db
        .connect()
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    conn.busy_timeout(BUSY_WAIT)
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    initialize_schema(&conn)
        .await
        .map_err(|error| error.in_database(&config.db_path))?;
    Ok((db, conn))
}

/// Whether SQLite refused because another connection holds the lock.
fn is_busy(error: &libsql::Error) -> bool {
    /// `SQLITE_BUSY` and `SQLITE_LOCKED`, the primary result codes. The
    /// extended codes carry them in the low byte.
    const BUSY: i32 = 5;
    const LOCKED: i32 = 6;
    matches!(error, libsql::Error::SqliteFailure(code, _) if matches!(code & 0xff, BUSY | LOCKED))
}

/// Names the failure of `operation`, a function's name: a database that
/// another process kept busy as busy, in words a person can act on, and
/// anything else as the query that failed.
///
/// Every statement can meet a busy database, not only the writes: a read
/// waits for a writer that is checkpointing, and several chats side by
/// side share one file.
pub(crate) fn failed(operation: &'static str) -> impl Fn(libsql::Error) -> PersistenceError {
    move |error| {
        if is_busy(&error) {
            PersistenceError::busy(operation.replace('_', " "), BUSY_WAIT.as_secs())
        } else {
            PersistenceError::query_failed(operation, error.to_string())
        }
    }
}

/// Names a failure to set the schema up: a busy database as busy, and
/// anything else as the schema failure it is.
fn schema_error(error: &libsql::Error) -> PersistenceError {
    if is_busy(error) {
        PersistenceError::busy("set up the database", BUSY_WAIT.as_secs())
    } else {
        PersistenceError::schema_init(error.to_string())
    }
}

/// Whether this build has already set the schema up in this database,
/// and no older build has set its own up since.
///
/// A read, so a process starting against a database that is ready takes no
/// write lock and holds nobody up. A database with no version table yet is
/// simply not ready.
///
/// An older build looks only for its own version, and counts a database
/// that has it as its own. The setup therefore leaves no older version
/// behind, and one found here again means an older build has been at the
/// database: the setup runs once more to take back what that build put in.
async fn schema_is_current(conn: &Connection) -> bool {
    let Ok(mut rows) = conn
        .query(
            "SELECT COUNT(*) FROM schema_version WHERE version = ?1
             UNION ALL
             SELECT COUNT(*) FROM schema_version WHERE version < ?1",
            [SCHEMA_VERSION],
        )
        .await
    else {
        return false;
    };
    let mut counts = Vec::with_capacity(2);
    while let Ok(Some(row)) = rows.next().await {
        counts.push(row.get::<i64>(0).unwrap_or_default());
    }
    counts == [1, 0]
}

/// The newest schema version a database says it has. `None` when nothing
/// has set it up: it has no `schema_version` table, or an empty one.
///
/// A read that fails for any other reason is an error and not `None`. A
/// busy or damaged database is not one with nothing in it, and a caller
/// that took it for one would go on to set it up.
async fn newest_schema_version(conn: &Connection) -> Result<Option<u32>, PersistenceError> {
    let mut tables = conn
        .query(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'",
            (),
        )
        .await
        .map_err(|e| schema_error(&e))?;
    let has_table = match tables.next().await.map_err(|e| schema_error(&e))? {
        Some(row) => row.get::<i64>(0).map_err(|e| schema_error(&e))? > 0,
        None => false,
    };
    if !has_table {
        return Ok(None);
    }
    let mut rows = conn
        .query("SELECT MAX(version) FROM schema_version", ())
        .await
        .map_err(|e| schema_error(&e))?;
    let Some(row) = rows.next().await.map_err(|e| schema_error(&e))? else {
        return Ok(None);
    };
    let found: Option<i64> = row.get(0).map_err(|e| schema_error(&e))?;
    found
        .map(|found| {
            u32::try_from(found).map_err(|_| {
                PersistenceError::schema_init(format!(
                    "the database's schema version is {found}, which is not a version number"
                ))
            })
        })
        .transpose()
}

/// Where a database's schema stands against this build's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SchemaState {
    /// There is no database at the path, or one nothing has set up yet.
    /// Opening it creates the schema; there is nothing to copy first.
    Absent,
    /// This build set it up. Opening it changes nothing.
    Current,
    /// An older build set it up. Opening it upgrades it in place, so an
    /// application that wants the file as it was copies it before it opens
    /// the store.
    Behind {
        /// The schema version found.
        found: u32,
    },
    /// A newer build set it up. Opening it is refused.
    Ahead {
        /// The schema version found.
        found: u32,
    },
}

/// Looks at a database's schema version without changing the database.
///
/// For an application that wants to know, before it launches the store,
/// whether opening the database will upgrade it: on
/// [`SchemaState::Behind`] it can copy the database first, with
/// [`backup_database`], since a plain copy of the file can miss what is
/// still in the `-wal` file beside it. A database that is
/// not there is not created.
///
/// # Errors
///
/// Returns an error if the database is there and cannot be opened or
/// read. Only a database nothing has set up answers
/// [`SchemaState::Absent`]: one that is busy or damaged is an error, so
/// that it is never taken for one with nothing to copy.
pub async fn schema_state(config: &PersistenceConfig) -> Result<SchemaState, PersistenceError> {
    if config.is_in_memory()
        || config.db_path.starts_with("file:")
        || !Path::new(&config.db_path).exists()
    {
        return Ok(SchemaState::Absent);
    }
    let db = libsql::Builder::new_local(&config.db_path)
        .build()
        .await
        .map_err(|e| PersistenceError::database_open(&config.db_path, e.to_string()))?;
    let conn = db
        .connect()
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    conn.busy_timeout(BUSY_WAIT)
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;

    let found = newest_schema_version(&conn)
        .await
        .map_err(|error| error.in_database(&config.db_path))?;
    Ok(match found {
        None => SchemaState::Absent,
        Some(found) if found > SCHEMA_VERSION => SchemaState::Ahead { found },
        Some(_) if schema_is_current(&conn).await => SchemaState::Current,
        // A version below this build's is also left by an older build that
        // has been at a database this build set up.
        Some(found) => SchemaState::Behind {
            found: found.min(SCHEMA_VERSION.saturating_sub(1)),
        },
    })
}

/// Copies a session database to `to`, as it is, without opening the store.
///
/// For an application that found [`SchemaState::Behind`] and wants the
/// database as it was before opening it upgrades it. The copy is made by
/// SQLite itself (`VACUUM INTO`), so it holds what is still in the `-wal`
/// file beside the database, which a copy of the file alone can miss, and
/// it is one whole file with no companions. The source is only read: its
/// schema is not set up or upgraded.
///
/// The copy is readable and writable by its owner only, since it holds
/// whole chats. Nothing is written over: `to` must not exist.
///
/// # Errors
///
/// Returns an error when there is no database file to copy (an in-memory
/// database, a `file:` name, or a path with nothing at it), when `to`
/// already exists or cannot be created, and when the database cannot be
/// opened or read, also because another process holds it for longer than
/// the wait. After an error nothing is left at `to` that was not there
/// before.
pub async fn backup_database(
    config: &PersistenceConfig,
    to: &Path,
) -> Result<(), PersistenceError> {
    const BACKUP: &str = "back up the database";
    if config.is_in_memory()
        || config.db_path.starts_with("file:")
        || !Path::new(&config.db_path).exists()
    {
        return Err(PersistenceError::database_open(
            &config.db_path,
            "there is no database file here to copy",
        ));
    }
    // Made here, empty and private, and only if nothing is there: SQLite
    // writes into an empty file, so the copy is never anyone else's to
    // read and never replaces a file.
    owner_only::options()
        .write(true)
        .create_new(true)
        .open(to)
        .map_err(|error| {
            let why = if error.kind() == std::io::ErrorKind::AlreadyExists {
                "there is already a file there, and it was left as it is".to_string()
            } else {
                error.to_string()
            };
            PersistenceError::query_failed(
                BACKUP,
                format!("cannot write the copy to {}: {why}", to.display()),
            )
        })?;

    let copied = copy_into(config, to).await;
    if copied.is_err() {
        // The empty file made above is this call's own to take away.
        let _ = std::fs::remove_file(to);
    }
    copied
}

/// The copy itself, into the empty file [`backup_database`] made.
async fn copy_into(config: &PersistenceConfig, to: &Path) -> Result<(), PersistenceError> {
    let db = libsql::Builder::new_local(&config.db_path)
        .build()
        .await
        .map_err(|e| PersistenceError::database_open(&config.db_path, e.to_string()))?;
    let conn = db
        .connect()
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    conn.busy_timeout(BUSY_WAIT)
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    let target = to.to_str().ok_or_else(|| {
        PersistenceError::query_failed(
            "back up the database",
            format!("{} is not a name SQLite can be given", to.display()),
        )
    })?;
    conn.execute("VACUUM INTO ?1", [target])
        .await
        .map_err(|e| {
            PersistenceError::query_failed("back up the database", e.to_string())
                .in_database(&config.db_path)
        })?;
    Ok(())
}

/// Initializes the database schema.
///
/// Does nothing to a database this build has already set up. Otherwise the
/// whole setup is one transaction that takes the write lock before it looks
/// at anything, so of several processes starting together one does the work
/// and the others find it done.
///
/// # Arguments
///
/// * `conn` - The database connection
///
/// # Errors
///
/// Returns an error if the schema cannot be created.
pub async fn initialize_schema(conn: &Connection) -> Result<(), PersistenceError> {
    if schema_is_current(conn).await {
        return Ok(());
    }
    // A newer build's database is not this one's to set up: its tables may
    // mean things this build does not know. Refused before the write lock
    // is asked for, so nothing in it changes.
    // A read that failed is an error here, not a database to set up.
    if let Some(found) = newest_schema_version(conn)
        .await?
        .filter(|v| *v > SCHEMA_VERSION)
    {
        return Err(PersistenceError::newer_schema(found, SCHEMA_VERSION));
    }

    let setup = conn
        .transaction_with_behavior(libsql::TransactionBehavior::Immediate)
        .await
        .map_err(|e| schema_error(&e))?;

    setup
        .execute_batch(CREATE_SCHEMA)
        .await
        .map_err(|e| schema_error(&e))?;

    // `CREATE TABLE IF NOT EXISTS` leaves a table written by an older schema
    // exactly as it was, so columns added since are applied one by one,
    // each guarded by a look at what the table actually has. Idempotent:
    // a database already at the current version is not touched.
    ensure_session_metadata_column(&setup).await?;
    ensure_message_parts_column(&setup).await?;
    ensure_message_elided_column(&setup).await?;
    ensure_session_project_column(&setup).await?;
    ensure_session_settings_column(&setup).await?;
    ensure_session_title_column(&setup).await?;
    ensure_memory_fact_columns(&setup).await?;

    // Set schema version
    setup
        .execute(
            "INSERT OR REPLACE INTO schema_version (version) VALUES (?1)",
            [SCHEMA_VERSION],
        )
        .await
        .map_err(|e| schema_error(&e))?;

    // An older build that finds its own version here takes the database
    // for one it understands and skips its setup. Without it, that build
    // runs its setup, which is where it stops when it cannot go on: see
    // [`SCHEMA_VERSION`] on version 8.
    setup
        .execute(
            "DELETE FROM schema_version WHERE version < ?1",
            [SCHEMA_VERSION],
        )
        .await
        .map_err(|e| schema_error(&e))?;

    setup.commit().await.map_err(|e| schema_error(&e))
}

/// Adds `sessions.settings` to a database created before schema version 9.
///
/// A no-op when the column is already there.
async fn ensure_session_settings_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "sessions").await?;
    if has_column(&columns, SESSION_SETTINGS_COLUMN) {
        return Ok(());
    }

    conn.execute(
        &format!("ALTER TABLE sessions ADD COLUMN {SESSION_SETTINGS_COLUMN} TEXT"),
        (),
    )
    .await
    .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    tracing::info!(
        column = SESSION_SETTINGS_COLUMN,
        "upgraded the sessions table to schema version {SCHEMA_VERSION}"
    );
    Ok(())
}

/// Adds `sessions.title` to a database created before schema version 10.
/// Every session there keeps what it has and gets no title.
///
/// A no-op when the column is already there.
async fn ensure_session_title_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "sessions").await?;
    if has_column(&columns, SESSION_TITLE_COLUMN) {
        return Ok(());
    }

    conn.execute(
        &format!("ALTER TABLE sessions ADD COLUMN {SESSION_TITLE_COLUMN} TEXT"),
        (),
    )
    .await
    .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    tracing::info!(
        column = SESSION_TITLE_COLUMN,
        "upgraded the sessions table to schema version {SCHEMA_VERSION}"
    );
    Ok(())
}

/// Adds `sessions.metadata` to a database created before schema version 3.
///
/// A no-op when the column is already there.
async fn ensure_session_metadata_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "sessions").await?;
    if has_column(&columns, SESSION_METADATA_COLUMN) {
        return Ok(());
    }

    conn.execute(
        &format!("ALTER TABLE sessions ADD COLUMN {SESSION_METADATA_COLUMN} TEXT"),
        (),
    )
    .await
    .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    tracing::info!(
        column = SESSION_METADATA_COLUMN,
        "upgraded the sessions table to schema version {SCHEMA_VERSION}"
    );
    Ok(())
}

/// Adds `messages.content_parts` to a database created before schema
/// version 4.
///
/// A no-op when the column is already there.
async fn ensure_message_parts_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "messages").await?;
    if has_column(&columns, MESSAGE_PARTS_COLUMN) {
        return Ok(());
    }

    conn.execute(
        &format!("ALTER TABLE messages ADD COLUMN {MESSAGE_PARTS_COLUMN} TEXT"),
        (),
    )
    .await
    .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    tracing::info!(
        column = MESSAGE_PARTS_COLUMN,
        "upgraded the messages table to schema version {SCHEMA_VERSION}"
    );
    Ok(())
}

/// Adds `messages.elided_prefix` to a database created before schema
/// version 5.
///
/// A no-op when the column is already there.
async fn ensure_message_elided_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "messages").await?;
    if has_column(&columns, MESSAGE_ELIDED_COLUMN) {
        return Ok(());
    }

    conn.execute(
        &format!("ALTER TABLE messages ADD COLUMN {MESSAGE_ELIDED_COLUMN} INTEGER"),
        (),
    )
    .await
    .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    tracing::info!(
        column = MESSAGE_ELIDED_COLUMN,
        "upgraded the messages table to schema version {SCHEMA_VERSION}"
    );
    Ok(())
}

/// Adds `sessions.project` and its unique index to a database created before
/// schema version 6.
///
/// The column is added only when it is missing. The index is created
/// whenever it is: a fresh database gets the column from the table
/// definition and still needs the index.
async fn ensure_session_project_column(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "sessions").await?;
    if !has_column(&columns, SESSION_PROJECT_COLUMN) {
        conn.execute(
            &format!("ALTER TABLE sessions ADD COLUMN {SESSION_PROJECT_COLUMN} TEXT"),
            (),
        )
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

        tracing::info!(
            column = SESSION_PROJECT_COLUMN,
            "upgraded the sessions table to schema version {SCHEMA_VERSION}"
        );
    }

    conn.execute(DROP_ONE_CHAT_PER_PROJECT, ())
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;
    conn.execute(CREATE_SESSION_PROJECT_INDEX, ())
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;
    Ok(())
}

/// Adds what a project's fact carries to `memories`, and the index over
/// `project`, in a database created before schema version 7.
///
/// Each column is added only when it is missing. The index is created
/// whenever it is: a fresh database gets the columns from the table
/// definition and still needs the index.
async fn ensure_memory_fact_columns(conn: &Connection) -> Result<(), PersistenceError> {
    let columns = table_columns(conn, "memories").await?;
    for (column, kind) in MEMORY_FACT_COLUMNS {
        if has_column(&columns, column) {
            continue;
        }
        conn.execute(
            &format!("ALTER TABLE memories ADD COLUMN {column} {kind}"),
            (),
        )
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

        tracing::info!(
            column,
            "upgraded the memories table to schema version {SCHEMA_VERSION}"
        );
    }

    conn.execute(CREATE_MEMORY_PROJECT_INDEX, ())
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;
    Ok(())
}

/// The column names of `table`, in declaration order.
async fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>, PersistenceError> {
    let mut rows = conn
        .query(&format!("PRAGMA table_info({table})"), ())
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?;

    let mut columns = Vec::new();
    while let Some(row) = rows
        .next()
        .await
        .map_err(|e| PersistenceError::schema_init(e.to_string()))?
    {
        // `PRAGMA table_info` columns: cid, name, type, notnull, dflt_value, pk.
        let name: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        columns.push(name);
    }
    Ok(columns)
}

/// Whether `columns` (as reported by `PRAGMA table_info`) contains `wanted`.
fn has_column(columns: &[String], wanted: &str) -> bool {
    columns.iter().any(|column| column == wanted)
}

/// Creates a new conversation record.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent owning the conversation
///
/// # Returns
///
/// The ID of the newly created conversation.
///
/// # Errors
///
/// Returns an error if the insert fails.
pub async fn create_conversation(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<ConversationId, PersistenceError> {
    let conv_id = ConversationId::new();
    insert_conversation(conn, &conv_id, agent_id).await?;
    Ok(conv_id)
}

async fn insert_conversation(
    conn: &Connection,
    conversation: &ConversationId,
    agent_id: &AgentId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "INSERT INTO conversations (id, agent_id) VALUES (?1, ?2)",
        [conversation.to_string(), agent_id.to_string()],
    )
    .await
    .map_err(failed("create_conversation"))?;
    Ok(())
}

/// Saves a message to a conversation.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `conversation_id` - The conversation to add the message to
/// * `message` - The message to save
///
/// # Returns
///
/// The ID of the newly saved message.
///
/// # Errors
///
/// Returns an error if the insert fails or serialization fails.
pub async fn save_message(
    conn: &Connection,
    conversation_id: &ConversationId,
    message: &Message,
) -> Result<MessageId, PersistenceError> {
    insert_message(conn, conversation_id, message, None).await
}

/// Saves the summary a compaction left, after the messages it was made
/// from, with the number of them it took the place of.
///
/// Save a turn in the order it happened: the user's message, then each of
/// the turn's [`CompactionRecord`](crate::memory::CompactionRecord)s with
/// this, then the answer. [`load_conversation_history`] then returns what
/// the conversation held, with each summary standing in for what it covers.
/// The earlier rows stay in the table, and
/// [`load_conversation_messages`] still returns all of them.
///
/// Pass records as a [`Conversation`](crate::conversation::Conversation)
/// handed them back: it counts what each summary replaced in its own
/// history, which is the history being saved.
///
/// # Errors
///
/// Returns an error if the insert fails or serialization fails.
pub async fn save_compaction(
    conn: &Connection,
    conversation_id: &ConversationId,
    record: &crate::memory::CompactionRecord,
) -> Result<MessageId, PersistenceError> {
    insert_message(
        conn,
        conversation_id,
        &record.as_message(),
        Some(record.elided_prefix_len),
    )
    .await
}

/// What one turn of a session leaves to save, in the order it happened.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SessionTurn {
    /// The session the turn belongs to. Its last-active time moves with the
    /// turn.
    pub session: String,
    /// The conversation behind the session.
    pub conversation_id: ConversationId,
    /// What was sent: the user's message.
    pub asked: Vec<Message>,
    /// The summaries the turn made, as the
    /// [`Conversation`](crate::conversation::Conversation) handed them back.
    pub compactions: Vec<crate::memory::CompactionRecord>,
    /// What came back. Empty for a turn that was stopped or failed before
    /// it answered.
    pub answered: Vec<Message>,
    /// What the application wants kept about the turn, saved with it or
    /// not at all. `None` for an application that keeps nothing.
    ///
    /// A turn that added no message, because it was stopped or failed, can
    /// still carry one.
    pub note: Option<TurnNote>,
    /// How many messages the conversation holds before this turn, for a
    /// turn that must not be saved anywhere else. See
    /// [`starting_at`](Self::starting_at).
    pub position: Option<usize>,
    /// Whether the note takes the place of one that the turn has already.
    /// See [`replacing_the_note`](Self::replacing_the_note).
    pub replaces_note: bool,
}

impl SessionTurn {
    /// A turn of this session's conversation: what was asked and what was
    /// answered, with no compaction and no note.
    #[must_use]
    pub fn new(
        session: impl Into<String>,
        conversation_id: ConversationId,
        asked: Vec<Message>,
        answered: Vec<Message>,
    ) -> Self {
        Self {
            session: session.into(),
            conversation_id,
            asked,
            compactions: Vec::new(),
            answered,
            note: None,
            position: None,
            replaces_note: false,
        }
    }

    /// Sets the compactions the turn made.
    #[must_use]
    pub fn with_compactions(mut self, compactions: Vec<crate::memory::CompactionRecord>) -> Self {
        self.compactions = compactions;
        self
    }

    /// Gives the turn a note of the application's own.
    #[must_use]
    pub fn with_note(mut self, note: TurnNote) -> Self {
        self.note = Some(note);
        self
    }

    /// Saves the turn only where the conversation holds `position` messages.
    ///
    /// A caller that stops waiting for a save does not know whether it was
    /// written, and it may still be written later. Sent again without a
    /// position, the turn could then be stored twice. With one, the store
    /// refuses the copy that comes second
    /// ([`PersistenceErrorKind::TurnOutOfPlace`]) and says how many
    /// messages it holds, which tells the caller what it has to send.
    ///
    /// The first position is the
    /// [`message_count`](SessionInfo::message_count) of the session as it
    /// was opened. Each saved turn moves it on by the [`rows`](Self::rows)
    /// the turn added.
    ///
    /// A turn that adds no message leaves the position where it is, so this
    /// cannot tell a second copy of it. The store keeps one note for a turn
    /// ID, and refuses the second copy for that, unless it
    /// [replaces the note](Self::replacing_the_note).
    ///
    /// [`PersistenceErrorKind::TurnOutOfPlace`]: crate::memory::PersistenceErrorKind::TurnOutOfPlace
    #[must_use]
    pub const fn starting_at(mut self, position: usize) -> Self {
        self.position = Some(position);
        self
    }

    /// Has the note take the place of one the store holds for the same
    /// turn, which it refuses otherwise.
    ///
    /// This is for an application that saves a turn in more than one step:
    /// the question when the turn begins, with a note that says so, and the
    /// rest when it is over.
    #[must_use]
    pub const fn replacing_the_note(mut self) -> Self {
        self.replaces_note = true;
        self
    }

    /// How many message rows saving the turn adds. The note is not counted.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.asked.len() + self.compactions.len() + self.answered.len()
    }
}

/// An application's own record of one turn: what the person saw of it, say
/// (tool rows, approvals, a receipt, text that was cut short).
///
/// The store keeps the text as it is given and hands it back with
/// [`load_turn_notes`]. Nothing in the library reads it, and it is never
/// part of what a model is sent. JSON is the convention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnNote {
    /// The turn the note is about. One note per turn of a conversation.
    pub turn_id: TurnId,
    /// The note, at most [`MAX_TURN_NOTE_BYTES`] long.
    pub text: String,
}

impl TurnNote {
    /// A note about a turn.
    #[must_use]
    pub fn new(turn_id: TurnId, text: impl Into<String>) -> Self {
        Self {
            turn_id,
            text: text.into(),
        }
    }
}

/// Saves one turn of a session, whole or not at all, and marks the session
/// active at `now`.
///
/// The rows go in as [`save_message`] and [`save_compaction`] would write
/// them one by one: what was sent, then each summary with the number of
/// earlier messages it replaced, then the answer. That order, and those
/// counts, are what make [`load_conversation_history`] return the session
/// as it was left. Here they are one transaction, so a turn cut short by a
/// crash or a full disk leaves no question without its summary or answer,
/// and another process reading the session never sees half a turn.
///
/// Returns the number of rows added.
///
/// # Errors
///
/// A busy error when another process holds the database for longer than
/// [`BUSY_WAIT`]. An error with both numbers when the turn names a position
/// and the conversation is somewhere else. Otherwise the failure of the
/// first row that could not be written. Nothing of the turn is kept in any
/// of these cases.
pub async fn save_session_turn(
    conn: &Connection,
    turn: &SessionTurn,
    now: EventTime,
) -> Result<usize, PersistenceError> {
    const OPERATION: &str = "save_session_turn";
    let failed = |e: libsql::Error| {
        if is_busy(&e) {
            PersistenceError::busy("save the turn", BUSY_WAIT.as_secs())
        } else {
            PersistenceError::transaction_failed(format!("{OPERATION}: {e}"))
        }
    };

    // Refused before anything is written, so the messages of a turn whose
    // note is too long are not saved without it.
    if let Some(note) = &turn.note {
        if note.text.len() > MAX_TURN_NOTE_BYTES {
            return Err(PersistenceError::too_large(
                "the turn's note",
                note.text.len(),
                MAX_TURN_NOTE_BYTES,
            ));
        }
    }

    // The write lock is taken before the first row, so the wait for another
    // process happens once, here, and not part-way through the turn.
    let work = conn
        .transaction_with_behavior(libsql::TransactionBehavior::Immediate)
        .await
        .map_err(failed)?;

    // Read under the write lock, so nothing is added between the count and
    // the rows that follow.
    if let Some(expected) = turn.position {
        let found = count_messages(&work, &turn.conversation_id).await?;
        if found != expected {
            return Err(PersistenceError::turn_out_of_place(expected, found));
        }
    }

    for message in &turn.asked {
        insert_message(&work, &turn.conversation_id, message, None).await?;
    }
    for record in &turn.compactions {
        insert_message(
            &work,
            &turn.conversation_id,
            &record.as_message(),
            Some(record.elided_prefix_len),
        )
        .await?;
    }
    for message in &turn.answered {
        insert_message(&work, &turn.conversation_id, message, None).await?;
    }
    if let Some(note) = &turn.note {
        let insert = if turn.replaces_note {
            "INSERT INTO turn_notes (conversation_id, turn_id, note) VALUES (?1, ?2, ?3)
             ON CONFLICT (conversation_id, turn_id) DO UPDATE SET note = excluded.note"
        } else {
            "INSERT INTO turn_notes (conversation_id, turn_id, note) VALUES (?1, ?2, ?3)"
        };
        work.execute(
            insert,
            libsql::params![
                turn.conversation_id.to_string(),
                note.turn_id.to_string(),
                note.text.clone(),
            ],
        )
        .await
        .map_err(failed)?;
    }
    touch_session(&work, &turn.session, now).await?;

    work.commit().await.map_err(failed)?;
    Ok(turn.rows())
}

/// How many messages a conversation holds, summaries included.
async fn count_messages(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<usize, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ?1",
            [conversation_id.to_string()],
        )
        .await
        .map_err(failed("count_messages"))?;
    let count = match rows.next().await.map_err(failed("count_messages"))? {
        Some(row) => row
            .get::<i64>(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        None => 0,
    };
    Ok(usize::try_from(count).unwrap_or_default())
}

/// The notes of a conversation's turns, in the order the turns were saved.
///
/// # Errors
///
/// Returns an error if the query fails or a stored turn ID cannot be read.
pub async fn load_turn_notes(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<Vec<TurnNote>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT turn_id, note FROM turn_notes WHERE conversation_id = ?1 ORDER BY seq",
            [conversation_id.to_string()],
        )
        .await
        .map_err(failed("load_turn_notes"))?;

    let mut notes = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("load_turn_notes"))? {
        let turn_id: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let text: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let turn_id = TurnId::parse(&turn_id)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        notes.push(TurnNote { turn_id, text });
    }
    Ok(notes)
}

async fn insert_message(
    conn: &Connection,
    conversation_id: &ConversationId,
    message: &Message,
    elided_prefix: Option<usize>,
) -> Result<MessageId, PersistenceError> {
    let msg_id = MessageId::new();

    let tool_calls = message
        .tool_calls
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;

    // `content` always holds the message's text, so anything that reads the
    // table as text (an older version, a SQL query) keeps working. The
    // ordered parts are written beside it only when there is an image to
    // keep; a text-only row is the same row it always was.
    let content_parts = message
        .content
        .has_images()
        .then(|| serde_json::to_string(&message.content))
        .transpose()
        .map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;

    conn.execute(
        "INSERT INTO messages (id, conversation_id, role, content, tool_calls, tool_call_id, content_parts, elided_prefix)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        libsql::params![
            msg_id.to_string(),
            conversation_id.to_string(),
            message.role.to_string(),
            message.content.to_text().into_owned(),
            tool_calls,
            message.tool_call_id.clone(),
            content_parts,
            elided_prefix.map(|count| i64::try_from(count).unwrap_or(i64::MAX)),
        ],
    )
    .await
    .map_err(failed("save_message"))?;

    Ok(msg_id)
}

/// Loads all messages for a conversation.
///
/// This is the record of everything that was said, including what a later
/// compaction summarized. To continue the conversation, load what it held
/// with [`load_conversation_history`].
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `conversation_id` - The conversation to load
///
/// # Returns
///
/// A vector of messages in insertion order.
///
/// `created_at` has whole-second granularity, so it cannot order two messages
/// saved in the same second — for a chat turn, that is the common case. SQLite's
/// monotonic `rowid` breaks the tie, restoring true insertion order.
///
/// # Errors
///
/// Returns an error if the query fails or deserialization fails.
pub async fn load_conversation_messages(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<Vec<Message>, PersistenceError> {
    Ok(load_message_rows(conn, conversation_id)
        .await?
        .into_iter()
        .map(|(message, _)| message)
        .collect())
}

/// Loads a conversation as it stood when it was last saved, to continue it.
///
/// A summary saved with [`save_compaction`] takes the place of the messages
/// it covers, as it did in the conversation that was running. Without this
/// a resumed session starts from everything ever said, crosses the
/// compaction threshold on its first turn and pays for the summary again.
/// A conversation that was never compacted loads as
/// [`load_conversation_messages`] loads it.
///
/// # Errors
///
/// Returns an error if the query fails or deserialization fails.
pub async fn load_conversation_history(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<Vec<Message>, PersistenceError> {
    let rows = load_message_rows(conn, conversation_id).await?;
    Ok(rows
        .into_iter()
        .fold(Vec::new(), |mut history, (message, elided)| match elided {
            Some(elided) => crate::memory::adopt_summary(&history, message, elided),
            None => {
                history.push(message);
                history
            }
        }))
}

/// Every message of a conversation in insertion order, each with the count
/// a compaction summary was saved with.
async fn load_message_rows(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<Vec<(Message, Option<usize>)>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT role, content, tool_calls, tool_call_id, content_parts, elided_prefix
             FROM messages
             WHERE conversation_id = ?1 ORDER BY created_at ASC, rowid ASC",
            [conversation_id.to_string()],
        )
        .await
        .map_err(failed("load_conversation_messages"))?;

    let mut messages = Vec::new();

    while let Some(row) = rows
        .next()
        .await
        .map_err(failed("load_conversation_messages"))?
    {
        let role_str: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let tool_calls_json: Option<String> = row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let tool_call_id: Option<String> = row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let content_parts: Option<String> = row
            .get(4)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let role = parse_message_role(&role_str)?;
        let tool_calls = tool_calls_json
            .map(|json| serde_json::from_str(&json))
            .transpose()
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content = match content_parts {
            Some(json) => serde_json::from_str::<Content>(&json)
                .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
            None => Content::from(content),
        };

        let elided: Option<i64> = row
            .get(5)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let mut message = Message::new(role, content);
        message.tool_calls = tool_calls;
        message.tool_call_id = tool_call_id;
        messages.push((
            message,
            elided.map(|count| usize::try_from(count).unwrap_or(0)),
        ));
    }

    Ok(messages)
}

/// Gets the most recent conversation for an agent.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to query
///
/// # Returns
///
/// The conversation ID if one exists, None otherwise.
///
/// # Errors
///
/// Returns an error if the query fails.
pub async fn get_latest_conversation(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<Option<ConversationId>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT id FROM conversations WHERE agent_id = ?1 ORDER BY created_at DESC, rowid DESC LIMIT 1",
            [agent_id.to_string()],
        )
        .await
        .map_err(failed("get_latest_conversation"))?;

    if let Some(row) = rows
        .next()
        .await
        .map_err(failed("get_latest_conversation"))?
    {
        let id_str: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let conv_id = ConversationId::parse(&id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        Ok(Some(conv_id))
    } else {
        Ok(None)
    }
}

/// Saves agent state snapshot.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `snapshot` - The agent state snapshot to save
/// * `now` - The time recorded as `updated_at`
///
/// # Errors
///
/// Returns an error if the insert fails or serialization fails.
pub async fn save_agent_state(
    conn: &Connection,
    snapshot: &AgentStateSnapshot,
    now: EventTime,
) -> Result<(), PersistenceError> {
    let state_json = serde_json::to_string(snapshot)
        .map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;

    conn.execute(
        "INSERT OR REPLACE INTO agent_state (agent_id, state, updated_at)
         VALUES (?1, ?2, ?3)",
        [snapshot.agent_id.to_string(), state_json, now.to_sql()],
    )
    .await
    .map_err(failed("save_agent_state"))?;

    Ok(())
}

/// Loads agent state snapshot.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to load state for
///
/// # Returns
///
/// The agent state snapshot if one exists, None otherwise.
///
/// # Errors
///
/// Returns an error if the query fails or deserialization fails.
pub async fn load_agent_state(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<Option<AgentStateSnapshot>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT state FROM agent_state WHERE agent_id = ?1",
            [agent_id.to_string()],
        )
        .await
        .map_err(failed("load_agent_state"))?;

    if let Some(row) = rows.next().await.map_err(failed("load_agent_state"))? {
        let state_json: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let snapshot: AgentStateSnapshot = serde_json::from_str(&state_json)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        Ok(Some(snapshot))
    } else {
        Ok(None)
    }
}

/// Deletes a conversation and all its messages.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `conversation_id` - The conversation to delete
///
/// # Errors
///
/// Returns an error if the delete fails.
pub async fn delete_conversation(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<(), PersistenceError> {
    // The notes go by name, and not only by the cascade the messages rely
    // on: a note left behind would be read as part of a later conversation
    // that came to hold the same ID.
    conn.execute(
        "DELETE FROM turn_notes WHERE conversation_id = ?1",
        [conversation_id.to_string()],
    )
    .await
    .map_err(failed("delete_conversation"))?;

    // Messages will be deleted via CASCADE
    conn.execute(
        "DELETE FROM conversations WHERE id = ?1",
        [conversation_id.to_string()],
    )
    .await
    .map_err(failed("delete_conversation"))?;

    Ok(())
}

/// Deletes agent state.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent whose state to delete
///
/// # Errors
///
/// Returns an error if the delete fails.
pub async fn delete_agent_state(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "DELETE FROM agent_state WHERE agent_id = ?1",
        [agent_id.to_string()],
    )
    .await
    .map_err(failed("delete_agent_state"))?;

    Ok(())
}

/// Lists all conversations for an agent.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to query
///
/// # Returns
///
/// A vector of conversation IDs in reverse chronological order.
///
/// # Errors
///
/// Returns an error if the query fails.
pub async fn list_conversations(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<Vec<ConversationId>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT id FROM conversations WHERE agent_id = ?1 ORDER BY created_at DESC, rowid DESC",
            [agent_id.to_string()],
        )
        .await
        .map_err(failed("list_conversations"))?;

    let mut conversations = Vec::new();

    while let Some(row) = rows.next().await.map_err(failed("list_conversations"))? {
        let id_str: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let conv_id = ConversationId::parse(&id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        conversations.push(conv_id);
    }

    Ok(conversations)
}

/// Helper function to parse MessageRole from string.
fn parse_message_role(s: &str) -> Result<MessageRole, PersistenceError> {
    match s {
        "system" => Ok(MessageRole::System),
        "user" => Ok(MessageRole::User),
        "assistant" => Ok(MessageRole::Assistant),
        "tool" => Ok(MessageRole::Tool),
        _ => Err(PersistenceError::deserialization_failed(format!(
            "unknown message role: {}",
            s
        ))),
    }
}

// =============================================================================
// Memory Functions
// =============================================================================

/// Saves a memory with optional embedding.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `memory` - The memory to save
///
/// # Returns
///
/// The ID of the saved memory.
///
/// # Errors
///
/// Returns an error if the insert fails.
pub async fn save_memory(conn: &Connection, memory: &Memory) -> Result<MemoryId, PersistenceError> {
    let embedding_bytes = memory.embedding.as_ref().map(Embedding::to_bytes);

    conn.execute(
        "INSERT INTO memories (id, agent_id, content, embedding, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        libsql::params![
            memory.id.to_string(),
            memory.agent_id.to_string(),
            memory.content.clone(),
            embedding_bytes,
            memory.created_at.clone(),
        ],
    )
    .await
    .map_err(failed("save_memory"))?;

    Ok(memory.id.clone())
}

/// Searches memories by embedding similarity.
///
/// Uses in-application cosine similarity calculation since libSQL
/// vector extension requires specific setup. Loads all memories with
/// embeddings for the agent and computes similarity in Rust.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to search within
/// * `query_embedding` - The query embedding
/// * `limit` - Maximum results to return
/// * `min_similarity` - Optional minimum similarity threshold
///
/// # Returns
///
/// Memories ranked by similarity score (highest first).
///
/// # Errors
///
/// Returns an error if the query fails.
pub async fn search_memories_by_embedding(
    conn: &Connection,
    agent_id: &AgentId,
    query_embedding: &Embedding,
    limit: usize,
    min_similarity: Option<f32>,
) -> Result<Vec<ScoredMemory>, PersistenceError> {
    // Load all memories with embeddings for this agent
    let mut rows = conn
        .query(
            "SELECT id, content, embedding, created_at FROM memories
             WHERE agent_id = ?1 AND embedding IS NOT NULL
             ORDER BY created_at DESC",
            [agent_id.to_string()],
        )
        .await
        .map_err(failed("search_memories"))?;

    let mut scored: Vec<ScoredMemory> = Vec::new();
    let threshold = min_similarity.unwrap_or(-1.0); // Default to include all

    while let Some(row) = rows.next().await.map_err(failed("search_memories"))? {
        let id_str: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let embedding_bytes: Vec<u8> = row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let created_at: String = row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let memory_id = MemoryId::parse(&id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let embedding = Embedding::from_bytes(&embedding_bytes)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let similarity = query_embedding
            .cosine_similarity(&embedding)
            .map_err(|e| PersistenceError::vector_search_failed(e.to_string()))?;

        if similarity >= threshold {
            scored.push(ScoredMemory {
                memory: Memory {
                    id: memory_id,
                    agent_id: agent_id.clone(),
                    content,
                    embedding: Some(embedding),
                    created_at,
                },
                score: similarity,
            });
        }
    }

    // Sort by score descending
    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Limit results
    scored.truncate(limit);

    Ok(scored)
}

/// Loads all memories for an agent.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to load memories for
/// * `limit` - Optional limit on results
///
/// # Returns
///
/// List of memories in reverse chronological order.
///
/// # Errors
///
/// Returns an error if the query fails.
pub async fn load_memories_for_agent(
    conn: &Connection,
    agent_id: &AgentId,
    limit: Option<usize>,
) -> Result<Vec<Memory>, PersistenceError> {
    let query = match limit {
        Some(l) => format!(
            "SELECT id, content, embedding, created_at FROM memories
             WHERE agent_id = ?1 ORDER BY created_at DESC LIMIT {}",
            l
        ),
        None => "SELECT id, content, embedding, created_at FROM memories
             WHERE agent_id = ?1 ORDER BY created_at DESC"
            .to_string(),
    };

    let mut rows = conn
        .query(&query, [agent_id.to_string()])
        .await
        .map_err(failed("load_memories"))?;

    let mut memories = Vec::new();

    while let Some(row) = rows.next().await.map_err(failed("load_memories"))? {
        let id_str: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let embedding_bytes: Option<Vec<u8>> = row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let created_at: String = row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let memory_id = MemoryId::parse(&id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let embedding = match embedding_bytes {
            Some(bytes) if !bytes.is_empty() => Some(
                Embedding::from_bytes(&bytes)
                    .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
            ),
            _ => None,
        };

        memories.push(Memory {
            id: memory_id,
            agent_id: agent_id.clone(),
            content,
            embedding,
            created_at,
        });
    }

    Ok(memories)
}

/// Deletes a memory by ID.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `memory_id` - The memory to delete
///
/// # Errors
///
/// Returns an error if the delete fails.
pub async fn delete_memory(
    conn: &Connection,
    memory_id: &MemoryId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "DELETE FROM memories WHERE id = ?1",
        [memory_id.to_string()],
    )
    .await
    .map_err(failed("delete_memory"))?;

    Ok(())
}

/// Deletes all memories for an agent.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent whose memories to delete
///
/// # Errors
///
/// Returns an error if the delete fails.
pub async fn delete_memories_for_agent(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "DELETE FROM memories WHERE agent_id = ?1",
        [agent_id.to_string()],
    )
    .await
    .map_err(failed("delete_memories_for_agent"))?;

    Ok(())
}

/// Counts memories for an agent.
///
/// # Arguments
///
/// * `conn` - The database connection
/// * `agent_id` - The agent to count memories for
///
/// # Returns
///
/// The number of memories for this agent.
///
/// # Errors
///
/// Returns an error if the query fails.
pub async fn count_memories_for_agent(
    conn: &Connection,
    agent_id: &AgentId,
) -> Result<usize, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT COUNT(*) FROM memories WHERE agent_id = ?1",
            [agent_id.to_string()],
        )
        .await
        .map_err(failed("count_memories"))?;

    if let Some(row) = rows.next().await.map_err(failed("count_memories"))? {
        let count: i64 = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        Ok(count as usize)
    } else {
        Ok(0)
    }
}

// =============================================================================
// Session management
// =============================================================================

/// Information about a named session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionInfo {
    /// Human-friendly session name.
    pub name: String,
    /// The underlying conversation ID.
    pub conversation_id: ConversationId,
    /// The agent ID that owns this session.
    pub agent_id: AgentId,
    /// Optional system prompt for this session.
    pub system_prompt: Option<String>,
    /// When the session was created.
    pub created_at: String,
    /// When the session was last active.
    pub last_active: String,
    /// Number of messages in the conversation.
    pub message_count: usize,
    /// The embedder's own state for this session, stored verbatim.
    ///
    /// The store never reads it; JSON is the convention. `None` for a
    /// session created without any, including every session written before
    /// schema version 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<String>,
    /// The root directory of the project this session is the chat of.
    ///
    /// `None` for a session that was named by whoever created it, including
    /// every session written before schema version 6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// What the person calls the session, when they have named it. The
    /// session's `name` is its identity and never changes; this is for
    /// showing. `None` for every session written before schema version 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Set for a chat that another one took the place of, when the person
    /// went back to an earlier message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set_aside: Option<SetAside>,
}

/// The longest title a session takes, in bytes of UTF-8.
pub const MAX_SESSION_TITLE_BYTES: usize = 512;

/// Sets what the person calls a session, or clears it with `None`.
///
/// The title is trimmed, and one that is then empty clears it. The
/// session's `last_active` is left alone: a rename is not a use, and must
/// not move the session to the top of a list sorted by it.
///
/// # Errors
///
/// A not-found error when no session has that name, and
/// [`PersistenceErrorKind::TooLarge`](super::error::PersistenceErrorKind::TooLarge)
/// for a title over [`MAX_SESSION_TITLE_BYTES`]; nothing is written then.
pub async fn set_session_title(
    conn: &Connection,
    name: &str,
    title: Option<&str>,
) -> Result<(), PersistenceError> {
    let title = title.map(str::trim).filter(|title| !title.is_empty());
    if let Some(title) = title {
        if title.len() > MAX_SESSION_TITLE_BYTES {
            return Err(PersistenceError::too_large(
                "session title",
                title.len(),
                MAX_SESSION_TITLE_BYTES,
            ));
        }
    }
    let changed = conn
        .execute(
            "UPDATE sessions SET title = ?1 WHERE name = ?2",
            libsql::params![title.map(str::to_string), name.to_string()],
        )
        .await
        .map_err(failed("set_session_title"))?;

    if changed == 0 {
        return Err(PersistenceError::not_found("session", name));
    }
    Ok(())
}

/// Creates a new session, including its backing conversation.
///
/// `metadata` is stored verbatim and handed back on
/// [`SessionInfo::metadata`]; pass `None` when the caller keeps no state of
/// its own.
pub async fn create_session(
    conn: &Connection,
    name: &str,
    agent_id: &AgentId,
    system_prompt: Option<&str>,
    metadata: Option<&str>,
) -> Result<ConversationId, PersistenceError> {
    create_session_in(conn, name, agent_id, system_prompt, metadata, None).await
}

/// Creates a new session as a chat of `project`, or of no project.
///
/// `project` is stored as given, the way [`open_project_session`] stores
/// it, so a caller that passes both the same value for a folder finds this
/// session among the project's chats. It is for a second chat in a project
/// under a name of the caller's choosing: [`open_project_session`] answers
/// with a chat the project already has when one is free.
///
/// The conversation and the session are written in one transaction that
/// takes the write lock first, so `conn` must not have one open.
///
/// # Errors
///
/// When a session of that name exists, the database is busy for longer
/// than [`BUSY_WAIT`], or a query fails.
pub async fn create_session_in(
    conn: &Connection,
    name: &str,
    agent_id: &AgentId,
    system_prompt: Option<&str>,
    metadata: Option<&str>,
    project: Option<&str>,
) -> Result<ConversationId, PersistenceError> {
    let conversation = ConversationId::new();
    create_session_for(
        conn,
        &conversation,
        name,
        agent_id,
        system_prompt,
        metadata,
        project,
    )
    .await?;
    Ok(conversation)
}

/// Creates a new session, as [`create_session_in`] does, behind a
/// conversation whose ID the caller already has.
///
/// A conversation can run before anything of it is stored. Its session can
/// then be created under the ID it has run with.
///
/// # Errors
///
/// [`PersistenceErrorKind::ConversationExists`](super::error::PersistenceErrorKind::ConversationExists) when the database holds a
/// conversation with that ID, and whatever [`create_session_in`] fails
/// with. Nothing is written then.
pub async fn create_session_for(
    conn: &Connection,
    conversation: &ConversationId,
    name: &str,
    agent_id: &AgentId,
    system_prompt: Option<&str>,
    metadata: Option<&str>,
    project: Option<&str>,
) -> Result<(), PersistenceError> {
    let failed = failed("create_session");
    // The conversation and its session are written together or not at all:
    // a conversation left behind by a refused session would keep its ID
    // from being used when the caller tries again.
    let work = conn
        .transaction_with_behavior(libsql::TransactionBehavior::Immediate)
        .await
        .map_err(&failed)?;
    let mut same = work
        .query(
            "SELECT 1 FROM conversations WHERE id = ?1",
            [conversation.to_string()],
        )
        .await
        .map_err(&failed)?;
    if same.next().await.map_err(&failed)?.is_some() {
        return Err(PersistenceError::conversation_exists(conversation));
    }
    drop(same);
    if project.is_some() {
        // A build from before schema version 8 puts its rule of one chat for
        // a project back when it opens the database. It goes before a
        // project's second chat is made.
        allow_several_chats(&work).await?;
    }
    insert_conversation(&work, conversation, agent_id).await?;
    work.execute(
        "INSERT INTO sessions (name, conversation_id, agent_id, system_prompt, metadata, project)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        libsql::params![
            name.to_string(),
            conversation.to_string(),
            agent_id.to_string(),
            system_prompt.map(str::to_string),
            metadata.map(str::to_string),
            project.map(str::to_string),
        ],
    )
    .await
    .map_err(&failed)?;
    work.commit().await.map_err(&failed)
}

/// Drops the rule of one chat for a project that a build from before schema
/// version 8 puts back.
pub(super) async fn allow_several_chats(conn: &Connection) -> Result<(), PersistenceError> {
    conn.execute(DROP_ONE_CHAT_PER_PROJECT, ())
        .await
        .map_err(failed("allow_several_chats"))?;
    Ok(())
}

/// Replaces the metadata stored on a session.
///
/// `None` clears it. The session's `last_active` is left alone: metadata
/// changes are bookkeeping, and only [`touch_session`] says a session was
/// used.
///
/// # Errors
///
/// Returns a not-found error when no session has that name, so a caller
/// updating a session it believes exists learns otherwise instead of
/// silently writing nothing.
pub async fn update_session_metadata(
    conn: &Connection,
    name: &str,
    metadata: Option<&str>,
) -> Result<(), PersistenceError> {
    let changed = conn
        .execute(
            "UPDATE sessions SET metadata = ?1 WHERE name = ?2",
            libsql::params![metadata.map(|s| s.to_string()), name.to_string()],
        )
        .await
        .map_err(failed("update_session_metadata"))?;

    if changed == 0 {
        return Err(PersistenceError::not_found("session", name));
    }
    Ok(())
}

/// What a session remembers of its settings, as the chat wrote it. `None`
/// when it remembers none, or when no session has that name.
pub async fn session_settings(
    conn: &Connection,
    name: &str,
) -> Result<Option<String>, PersistenceError> {
    const OPERATION: &str = "session_settings";
    let mut rows = conn
        .query(
            "SELECT settings FROM sessions WHERE name = ?1",
            [name.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;
    match rows.next().await.map_err(failed(OPERATION))? {
        Some(row) => Ok(branch::split(stored(&row)?).0),
        None => Ok(None),
    }
}

/// Replaces what a session remembers of its settings. `None` forgets it.
///
/// # Errors
///
/// A not-found failure when no session has that name.
pub async fn update_session_settings(
    conn: &Connection,
    name: &str,
    settings: Option<&str>,
) -> Result<(), PersistenceError> {
    const OPERATION: &str = "update_session_settings";
    let mut rows = conn
        .query(
            "SELECT settings FROM sessions WHERE name = ?1",
            [name.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;
    let before = match rows.next().await.map_err(failed(OPERATION))? {
        Some(row) => stored(&row)?,
        None => None,
    };
    drop(rows);
    let settings = branch::keeping_the_mark(before.as_deref(), settings);
    let changed = conn
        .execute(
            "UPDATE sessions SET settings = ?1 WHERE name = ?2",
            libsql::params![settings, name.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;

    if changed == 0 {
        return Err(PersistenceError::not_found("session", name));
    }
    Ok(())
}

/// The settings column of a row that has only that.
fn stored(row: &libsql::Row) -> Result<Option<String>, PersistenceError> {
    row.get(0)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))
}

/// Resolves a session by name.
pub async fn resolve_session(
    conn: &Connection,
    name: &str,
) -> Result<Option<SessionInfo>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT s.name, s.conversation_id, s.agent_id, s.system_prompt,
                    s.created_at, s.last_active,
                    (SELECT COUNT(*) FROM messages WHERE conversation_id = s.conversation_id) as msg_count,
                    s.metadata, s.project, s.title, s.settings
             FROM sessions s WHERE s.name = ?1",
            [name.to_string()],
        )
        .await
        .map_err(failed("resolve_session"))?;

    let Some(row) = rows.next().await.map_err(failed("resolve_session"))? else {
        return Ok(None);
    };
    let mut session = parse_session_row(&row)?;
    settle(conn, std::slice::from_mut(&mut session)).await?;
    Ok(Some(session))
}

/// A chat of a project, and whether this call made it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectSession {
    /// The session.
    pub session: SessionInfo,
    /// Whether the session was created by this call. `false` when the
    /// project already had a chat the caller could have.
    pub created: bool,
    /// The names of the project's other chats, the one used last first.
    /// Chats that another one took the place of are left out.
    #[serde(default)]
    pub others: Vec<String>,
}

/// What a project's chat is to be created with, the first time it is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewProjectSession {
    /// The project's root directory, as the caller identifies it. Compared
    /// byte for byte, so the caller resolves symlinks and relative parts
    /// before it asks.
    pub project: String,
    /// The name the session should get when nothing else holds it, usually
    /// the project directory's own name.
    pub preferred_name: String,
    /// The agent owning the session's conversation.
    pub agent_id: AgentId,
    /// The system prompt the session runs under, if it has one.
    pub system_prompt: Option<String>,
    /// Sessions the caller cannot have, because something else has them
    /// open. None of them is answered with, and when every chat of the
    /// project is among them a new one is made.
    pub open_elsewhere: Vec<String>,
}

/// The first name of `preferred`, `preferred-2`, `preferred-3`, ... that
/// `is_taken` does not hold.
///
/// Two projects can share a directory name, and a person can have named a
/// session after one. Each keeps its own chat, so the later one takes a
/// numbered name instead of the other's conversation.
#[must_use]
pub fn free_session_name(preferred: &str, is_taken: impl Fn(&str) -> bool) -> String {
    if !is_taken(preferred) {
        return preferred.to_string();
    }
    (2u32..)
        .map(|number| format!("{preferred}-{number}"))
        .find(|candidate| !is_taken(candidate))
        .unwrap_or_else(|| preferred.to_string())
}

/// Sorts the sessions `s` with the one used last first.
///
/// `last_active` is in whole seconds, which two sessions can share when a
/// program uses them. The one with the newest message was used last then,
/// and of two without any the one that was made last.
const USED_LAST_FIRST: &str = "s.last_active DESC,
    (SELECT MAX(m.rowid) FROM messages m WHERE m.conversation_id = s.conversation_id) DESC,
    s.created_at DESC, s.rowid DESC";

/// A project's chats, the one used last first.
pub async fn project_sessions(
    conn: &Connection,
    project: &str,
) -> Result<Vec<SessionInfo>, PersistenceError> {
    const OPERATION: &str = "project_sessions";
    let mut rows = conn
        .query(
            &format!(
                "SELECT s.name, s.conversation_id, s.agent_id, s.system_prompt,
                    s.created_at, s.last_active,
                    (SELECT COUNT(*) FROM messages WHERE conversation_id = s.conversation_id) as msg_count,
                    s.metadata, s.project, s.title, s.settings
                 FROM sessions s WHERE s.project = ?1
                 ORDER BY {USED_LAST_FIRST}"
            ),
            [project.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;

    let mut sessions = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed(OPERATION))? {
        sessions.push(parse_session_row(&row)?);
    }
    settle(conn, &mut sessions).await?;
    Ok(sessions)
}

/// The chat of `project` used last. A chat that another one took the place
/// of is passed over.
pub async fn resolve_project_session(
    conn: &Connection,
    project: &str,
) -> Result<Option<SessionInfo>, PersistenceError> {
    let chats = project_sessions(conn, project).await?;
    Ok(chats.into_iter().find(|chat| !is_folded(chat)))
}

/// Whether another chat took this one's place and nobody has used it since.
fn is_folded(chat: &SessionInfo) -> bool {
    chat.set_aside.as_ref().is_some_and(|mark| mark.folded)
}

/// The chat of a project the caller can have: the one used last that is
/// not open elsewhere, with the names of the others. A chat that another
/// one took the place of is neither: a person who starts a second chat
/// while the first is open would find themselves in its past.
fn chat_to_have(
    mut chats: Vec<SessionInfo>,
    open_elsewhere: &[String],
) -> Option<(SessionInfo, Vec<String>)> {
    chats.retain(|chat| !is_folded(chat));
    let at = chats
        .iter()
        .position(|chat| !open_elsewhere.contains(&chat.name))?;
    let chat = chats.remove(at);
    Some((chat, chats.into_iter().map(|other| other.name).collect()))
}

/// Opens a chat of a project, creating one when the project has none the
/// caller can have.
///
/// A project's chat that nothing else has open is answered with, the one
/// used last first. The caller says which are open elsewhere, because that
/// is known by a lock on the machine and not in the database. When all of
/// them are, or the project has none, a chat is created under the first
/// free name of `preferred_name`, `preferred_name-2`, and so on.
///
/// The look and the creation are one transaction that takes the write lock
/// first, so two processes starting together in a project with no chat are
/// answered with one chat, not two. Which of them then has it is settled
/// by the lock: the other asks again with the name among those open
/// elsewhere.
///
/// # Errors
///
/// When the database is busy for longer than [`BUSY_WAIT`], or a query
/// fails.
pub async fn open_project_session(
    conn: &Connection,
    request: &NewProjectSession,
) -> Result<ProjectSession, PersistenceError> {
    const OPERATION: &str = "open_project_session";
    let failed = |e: libsql::Error| {
        if is_busy(&e) {
            PersistenceError::busy("open the project's chat", BUSY_WAIT.as_secs())
        } else {
            PersistenceError::query_failed(OPERATION, e.to_string())
        }
    };

    // A read first, with no lock: every start that finds a chat to have
    // holds nobody up.
    let chats = project_sessions(conn, &request.project).await?;
    if let Some((session, others)) = chat_to_have(chats, &request.open_elsewhere) {
        return Ok(ProjectSession {
            session,
            created: false,
            others,
        });
    }

    let work = conn
        .transaction_with_behavior(libsql::TransactionBehavior::Immediate)
        .await
        .map_err(failed)?;

    // Looked at again under the lock: another process may have created one
    // between the read above and the lock.
    let chats = project_sessions(&work, &request.project).await?;
    let others: Vec<String> = chats
        .iter()
        .filter(|chat| !is_folded(chat))
        .map(|chat| chat.name.clone())
        .collect();
    if let Some((session, others)) = chat_to_have(chats, &request.open_elsewhere) {
        work.commit().await.map_err(failed)?;
        return Ok(ProjectSession {
            session,
            created: false,
            others,
        });
    }

    let taken: std::collections::HashSet<String> = list_sessions(&work)
        .await?
        .into_iter()
        .map(|session| session.name)
        .collect();
    let name = free_session_name(&request.preferred_name, |name| taken.contains(name));

    // A build from before schema version 8 puts its rule of one chat for a
    // project back when it opens the database. It goes before a second
    // chat is made.
    allow_several_chats(&work).await?;
    let conversation_id = create_conversation(&work, &request.agent_id).await?;
    work.execute(
        "INSERT INTO sessions (name, conversation_id, agent_id, system_prompt, project)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        libsql::params![
            name.clone(),
            conversation_id.to_string(),
            request.agent_id.to_string(),
            request.system_prompt.clone(),
            request.project.clone(),
        ],
    )
    .await
    .map_err(failed)?;

    let session = resolve_session(&work, &name)
        .await?
        .ok_or_else(|| PersistenceError::not_found("session", &name))?;
    work.commit().await.map_err(failed)?;

    Ok(ProjectSession {
        session,
        created: true,
        others,
    })
}

/// Lists all sessions, the one used last first.
pub async fn list_sessions(conn: &Connection) -> Result<Vec<SessionInfo>, PersistenceError> {
    let mut rows = conn
        .query(
            &format!(
                "SELECT s.name, s.conversation_id, s.agent_id, s.system_prompt,
                    s.created_at, s.last_active,
                    (SELECT COUNT(*) FROM messages WHERE conversation_id = s.conversation_id) as msg_count,
                    s.metadata, s.project, s.title, s.settings
                 FROM sessions s ORDER BY {USED_LAST_FIRST}"
            ),
            (),
        )
        .await
        .map_err(failed("list_sessions"))?;

    let mut sessions = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("list_sessions"))? {
        sessions.push(parse_session_row(&row)?);
    }
    settle(conn, &mut sessions).await?;
    Ok(sessions)
}

/// How much of a session's first message a [`SessionSummary`] carries.
pub const SESSION_OPENING_CHARS: usize = 200;

/// A session as a list shows it: enough to name it and sort it, and none
/// of what an application stored with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionSummary {
    /// Human-friendly session name.
    pub name: String,
    /// The underlying conversation ID.
    pub conversation_id: ConversationId,
    /// The root directory of the project this session is the chat of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// When the session was created.
    pub created_at: String,
    /// When the session was last active.
    pub last_active: String,
    /// Number of messages in the conversation.
    pub message_count: usize,
    /// The start of the first thing the person asked, at most
    /// [`SESSION_OPENING_CHARS`] characters. Notes are passed over. In a
    /// session with no question it is the first command the person ran, as
    /// they entered it: `!cargo test`. `None` for a session with neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening: Option<String>,
    /// The start of the last thing the person asked, cut like
    /// [`opening`](Self::opening), with notes passed over. The same text as
    /// `opening` in a session with one question, and `None` in one with
    /// none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest: Option<String>,
    /// What the person calls the session, when they have named it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Set for a chat that another one took the place of, when the person
    /// went back to an earlier message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set_aside: Option<SetAside>,
}

/// Lists all sessions, most recently active first, without their metadata,
/// settings or system prompts.
///
/// [`list_sessions`] returns every session's metadata, which an application
/// may have made large. This is the list for a sidebar.
///
/// # Errors
///
/// Returns an error if the query fails or a row cannot be read.
pub async fn list_session_summaries(
    conn: &Connection,
) -> Result<Vec<SessionSummary>, PersistenceError> {
    const OPERATION: &str = "list_session_summaries";
    let read = |e: libsql::Error| PersistenceError::deserialization_failed(e.to_string());

    // A note is a user message too, and is not what was asked.
    let asked = |first_or_last: &str| {
        format!(
            "(SELECT substr(m.content, 1, {SESSION_OPENING_CHARS}) FROM messages m
               WHERE m.conversation_id = s.conversation_id AND m.role = 'user' AND NOT {}
               ORDER BY m.rowid {first_or_last} LIMIT 1)",
            note::is_a_note_in_sql("m.content")
        )
    };
    let mut rows = conn
        .query(
            &format!(
                "SELECT s.name, s.conversation_id, s.project, s.created_at, s.last_active,
                        (SELECT COUNT(*) FROM messages WHERE conversation_id = s.conversation_id),
                        {}, s.title, s.settings, {}
                 FROM sessions s ORDER BY {USED_LAST_FIRST}",
                asked("ASC"),
                asked("DESC"),
            ),
            (),
        )
        .await
        .map_err(failed(OPERATION))?;

    let mut sessions = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed(OPERATION))? {
        let conversation_id: String = row.get(1).map_err(read)?;
        let count: i64 = row.get(5).map_err(read)?;
        sessions.push(SessionSummary {
            name: row.get(0).map_err(read)?,
            conversation_id: ConversationId::parse(&conversation_id)
                .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
            project: row.get(2).map_err(read)?,
            created_at: row.get(3).map_err(read)?,
            last_active: row.get(4).map_err(read)?,
            message_count: usize::try_from(count).unwrap_or_default(),
            opening: row.get(6).map_err(read)?,
            latest: row.get(9).map_err(read)?,
            title: row.get(7).map_err(read)?,
            set_aside: branch::split(row.get(8).map_err(read)?).1,
        });
    }
    let marks = sessions
        .iter_mut()
        .map(|session| (session.set_aside.as_mut(), session.last_active.as_str()));
    branch::settle(conn, marks).await?;
    // Few sessions hold messages and no question.
    for session in &mut sessions {
        if session.opening.is_none() && session.message_count > 0 {
            session.opening = first_command(conn, &session.conversation_id).await?;
        }
    }
    Ok(sessions)
}

/// The first command the person ran in a conversation, as they entered it,
/// cut to [`SESSION_OPENING_CHARS`].
async fn first_command(
    conn: &Connection,
    conversation_id: &ConversationId,
) -> Result<Option<String>, PersistenceError> {
    const OPERATION: &str = "list_session_summaries";
    let mut rows = conn
        .query(
            "SELECT content FROM messages
             WHERE conversation_id = ?1 AND role = 'user' ORDER BY rowid",
            [conversation_id.to_string()],
        )
        .await
        .map_err(failed(OPERATION))?;
    while let Some(row) = rows.next().await.map_err(failed(OPERATION))? {
        let content: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let notes = note::read(&Message::user(content)).map_or_else(Vec::new, |said| said.notes);
        let ran = notes.into_iter().find_map(|noted| match noted {
            Noted::Command(ran) => Some(ran.command),
            _ => None,
        });
        if let Some(command) = ran {
            let entered = std::iter::once(crate::shell::MARK).chain(command.chars());
            return Ok(Some(entered.take(SESSION_OPENING_CHARS).collect()));
        }
    }
    Ok(None)
}

/// Deletes a session and its backing conversation.
pub async fn delete_session(conn: &Connection, name: &str) -> Result<(), PersistenceError> {
    // Get conversation_id first for cascade
    let session = resolve_session(conn, name).await?;
    if let Some(session) = session {
        // Delete session (heartbeat entries cascade)
        conn.execute("DELETE FROM sessions WHERE name = ?1", [name.to_string()])
            .await
            .map_err(failed("delete_session"))?;

        // Delete conversation and its messages
        delete_conversation(conn, &session.conversation_id).await?;
    }
    Ok(())
}

/// Sets a session's `last_active` to `now`.
pub async fn touch_session(
    conn: &Connection,
    name: &str,
    now: EventTime,
) -> Result<(), PersistenceError> {
    conn.execute(
        "UPDATE sessions SET last_active = ?2 WHERE name = ?1",
        [name.to_string(), now.to_sql()],
    )
    .await
    .map_err(failed("touch_session"))?;
    Ok(())
}

/// Parses a session row from a query result.
fn parse_session_row(row: &libsql::Row) -> Result<SessionInfo, PersistenceError> {
    let name: String = row
        .get(0)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let conv_id_str: String = row
        .get(1)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let agent_id_str: String = row
        .get(2)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let system_prompt: Option<String> = row
        .get(3)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let created_at: String = row
        .get(4)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let last_active: String = row
        .get(5)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let msg_count: i64 = row
        .get(6)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let metadata: Option<String> = row
        .get(7)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let project: Option<String> = row
        .get(8)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let title: Option<String> = row
        .get(9)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
    let settings: Option<String> = row
        .get(10)
        .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

    Ok(SessionInfo {
        name,
        conversation_id: ConversationId::parse(&conv_id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        agent_id: AgentId::parse(&agent_id_str)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        system_prompt,
        created_at,
        last_active,
        message_count: msg_count as usize,
        metadata,
        project,
        title,
        set_aside: branch::split(settings).1,
    })
}

/// Says of each chat that was set aside whether it still is.
async fn settle(conn: &Connection, sessions: &mut [SessionInfo]) -> Result<(), PersistenceError> {
    let marks = sessions
        .iter_mut()
        .map(|session| (session.set_aside.as_mut(), session.last_active.as_str()));
    branch::settle(conn, marks).await
}

// =============================================================================
// Heartbeat entries
// =============================================================================

/// A persistent heartbeat entry — a task/reminder for the autonomous wake-up cycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatEntry {
    /// Unique entry ID.
    pub id: String,
    /// The session this entry references for context.
    pub session_name: String,
    /// Summary of what to do, in the agent's own words.
    pub summary: String,
    /// Schedule hint (e.g., "once", "every 30m", "daily", "hourly").
    pub schedule: Option<String>,
    /// JSON array of tool names needed.
    pub tools: Option<String>,
    /// Last execution timestamp.
    pub last_run: Option<String>,
    /// When this entry is next due.
    pub next_due: Option<String>,
    /// Status: "active", "paused", "completed".
    pub status: String,
    /// When the entry was created.
    pub created_at: String,
}

/// Creates a new heartbeat entry.
pub async fn create_heartbeat_entry(
    conn: &Connection,
    session_name: &str,
    summary: &str,
    schedule: Option<&str>,
    tools: Option<&str>,
    now: EventTime,
) -> Result<String, PersistenceError> {
    let id = format!("hb_{}", MemoryId::new());

    // `created_at` is bound rather than defaulted because it orders the due
    // list, and the order entries run in is part of what a replay reproduces.
    conn.execute(
        "INSERT INTO heartbeat_entries (id, session_name, summary, schedule, tools, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        libsql::params![
            id.clone(),
            session_name.to_string(),
            summary.to_string(),
            schedule.map(|s| s.to_string()),
            tools.map(|s| s.to_string()),
            now.to_sql(),
        ],
    )
    .await
    .map_err(failed("create_heartbeat_entry"))?;

    Ok(id)
}

/// Lists the heartbeat entries due at `now`: active, with a `next_due` at or
/// before `now` or none at all.
///
/// `now` is an argument rather than SQLite's `datetime('now')` so that what
/// counts as due is decided by the runtime's timeline — a replayed tick asks
/// "what was due then", not "what is due today".
pub async fn list_due_entries(
    conn: &Connection,
    now: EventTime,
) -> Result<Vec<HeartbeatEntry>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT id, session_name, summary, schedule, tools, last_run, next_due, status, created_at
             FROM heartbeat_entries
             WHERE status = 'active' AND (next_due IS NULL OR next_due <= ?1)
             ORDER BY created_at ASC",
            [now.to_sql()],
        )
        .await
        .map_err(failed("list_due_entries"))?;

    let mut entries = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("list_due_entries"))? {
        entries.push(parse_heartbeat_row(&row)?);
    }
    Ok(entries)
}

/// Lists the heartbeat entries of one session that are due at `now`.
///
/// See [`list_due_entries`] for why `now` is an argument.
pub async fn list_entries_for_session(
    conn: &Connection,
    session_name: &str,
    now: EventTime,
) -> Result<Vec<HeartbeatEntry>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT id, session_name, summary, schedule, tools, last_run, next_due, status, created_at
             FROM heartbeat_entries
             WHERE session_name = ?1 AND status = 'active'
             AND (next_due IS NULL OR next_due <= ?2)
             ORDER BY created_at ASC",
            [session_name.to_string(), now.to_sql()],
        )
        .await
        .map_err(failed("list_entries_for_session"))?;

    let mut entries = Vec::new();
    while let Some(row) = rows
        .next()
        .await
        .map_err(failed("list_entries_for_session"))?
    {
        entries.push(parse_heartbeat_row(&row)?);
    }
    Ok(entries)
}

/// Records that a heartbeat entry ran at `ran_at`, and when it is next due.
pub async fn update_entry_after_run(
    conn: &Connection,
    id: &str,
    next_due: Option<&str>,
    ran_at: EventTime,
) -> Result<(), PersistenceError> {
    conn.execute(
        "UPDATE heartbeat_entries SET last_run = ?3, next_due = ?2 WHERE id = ?1",
        libsql::params![
            id.to_string(),
            next_due.map(|s| s.to_string()),
            ran_at.to_sql()
        ],
    )
    .await
    .map_err(failed("update_entry_after_run"))?;
    Ok(())
}

/// Marks a heartbeat entry as completed.
pub async fn complete_entry(conn: &Connection, id: &str) -> Result<(), PersistenceError> {
    conn.execute(
        "UPDATE heartbeat_entries SET status = 'completed' WHERE id = ?1",
        [id.to_string()],
    )
    .await
    .map_err(failed("complete_entry"))?;
    Ok(())
}

/// Parses a heartbeat entry row from a query result.
fn parse_heartbeat_row(row: &libsql::Row) -> Result<HeartbeatEntry, PersistenceError> {
    Ok(HeartbeatEntry {
        id: row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        session_name: row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        summary: row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        schedule: row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        tools: row
            .get(4)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        last_run: row
            .get(5)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        next_due: row
            .get(6)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        status: row
            .get(7)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
        created_at: row
            .get(8)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?,
    })
}

// =============================================================================
// Memory graph — relations and tags
// =============================================================================

/// A relation between two memories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRelation {
    /// Unique relation ID.
    pub id: String,
    /// Source memory ID.
    pub source_id: String,
    /// Target memory ID.
    pub target_id: String,
    /// Relation type (e.g., "related_to", "derived_from", "contradicts").
    pub relation_type: String,
    /// Relation weight (default 1.0).
    pub weight: f64,
    /// When the relation was created.
    pub created_at: String,
}

/// Creates a relation between two memories.
pub async fn create_memory_relation(
    conn: &Connection,
    source_id: &str,
    target_id: &str,
    relation_type: &str,
    weight: f64,
) -> Result<String, PersistenceError> {
    let id = format!("rel_{}", MemoryId::new());

    conn.execute(
        "INSERT INTO memory_relations (id, source_id, target_id, relation_type, weight)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        libsql::params![
            id.clone(),
            source_id.to_string(),
            target_id.to_string(),
            relation_type.to_string(),
            weight,
        ],
    )
    .await
    .map_err(failed("create_memory_relation"))?;

    Ok(id)
}

/// Gets memories related to a given memory via direct relations.
pub async fn get_related_memories(
    conn: &Connection,
    memory_id: &str,
    relation_type: Option<&str>,
) -> Result<Vec<Memory>, PersistenceError> {
    let query = if let Some(rel_type) = relation_type {
        format!(
            "SELECT m.id, m.agent_id, m.content, m.embedding, m.created_at
             FROM memories m
             INNER JOIN memory_relations r ON m.id = r.target_id
             WHERE r.source_id = '{memory_id}' AND r.relation_type = '{rel_type}'
             ORDER BY r.weight DESC"
        )
    } else {
        format!(
            "SELECT m.id, m.agent_id, m.content, m.embedding, m.created_at
             FROM memories m
             INNER JOIN memory_relations r ON m.id = r.target_id
             WHERE r.source_id = '{memory_id}'
             ORDER BY r.weight DESC"
        )
    };

    let mut rows = conn
        .query(&query, ())
        .await
        .map_err(failed("get_related_memories"))?;

    let mut memories = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("get_related_memories"))? {
        let id: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let agent_id: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content: String = row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let embedding_blob: Option<Vec<u8>> = row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let created_at: String = row
            .get(4)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let embedding = embedding_blob
            .map(|blob| Embedding::from_bytes(&blob))
            .transpose()
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        memories.push(Memory {
            id: MemoryId::parse(&id).unwrap_or_else(|_| MemoryId::new()),
            agent_id: AgentId::parse(&agent_id).unwrap_or_else(|_| AgentId::new()),
            content,
            embedding,
            created_at,
        });
    }

    Ok(memories)
}

/// Adds tags to a memory.
pub async fn tag_memory(
    conn: &Connection,
    memory_id: &str,
    tags: &[&str],
) -> Result<(), PersistenceError> {
    for tag in tags {
        conn.execute(
            "INSERT OR IGNORE INTO memory_tags (memory_id, tag) VALUES (?1, ?2)",
            libsql::params![memory_id.to_string(), tag.to_string()],
        )
        .await
        .map_err(failed("tag_memory"))?;
    }
    Ok(())
}

/// Finds memories that have a given tag.
pub async fn find_memories_by_tag(
    conn: &Connection,
    tag: &str,
) -> Result<Vec<Memory>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT m.id, m.agent_id, m.content, m.embedding, m.created_at
             FROM memories m
             INNER JOIN memory_tags t ON m.id = t.memory_id
             WHERE t.tag = ?1
             ORDER BY m.created_at DESC",
            [tag.to_string()],
        )
        .await
        .map_err(failed("find_memories_by_tag"))?;

    let mut memories = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("find_memories_by_tag"))? {
        let id: String = row
            .get(0)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let agent_id: String = row
            .get(1)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let content: String = row
            .get(2)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let embedding_blob: Option<Vec<u8>> = row
            .get(3)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        let created_at: String = row
            .get(4)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        let embedding = embedding_blob
            .map(|blob| Embedding::from_bytes(&blob))
            .transpose()
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;

        memories.push(Memory {
            id: MemoryId::parse(&id).unwrap_or_else(|_| MemoryId::new()),
            agent_id: AgentId::parse(&agent_id).unwrap_or_else(|_| AgentId::new()),
            content,
            embedding,
            created_at,
        });
    }

    Ok(memories)
}

// =============================================================================
// Turn checkpoints
// =============================================================================

/// Every column of `turn_checkpoints`, in the order the queries below select
/// them. Named once so the SELECT list and the row parser cannot drift apart.
const CHECKPOINT_COLUMNS: &str = "id, conversation_id, fingerprint, format_version, status, \
                                  rounds_completed, token_count, usage, messages, tool_calls, \
                                  final_text, stop_reason, structured_output, pending_round, \
                                  resume_attempts";

/// Saves a checkpoint, replacing any earlier record under the same ID.
///
/// An upsert rather than an insert: a turn writes its checkpoint after every
/// round, and the point of the record is the latest progress, not a history of
/// it. `created_at` survives the update so the row still says when the turn
/// first started. `now` is written as `updated_at`, and as `created_at` on the
/// first save.
///
/// # Errors
///
/// Returns an error if the record cannot be encoded or the write fails.
pub async fn save_checkpoint(
    conn: &Connection,
    record: &CheckpointRecord,
    now: EventTime,
) -> Result<(), PersistenceError> {
    let columns =
        encode_record(record).map_err(|e| PersistenceError::serialization_failed(e.to_string()))?;

    conn.execute(
        "INSERT INTO turn_checkpoints
             (id, conversation_id, fingerprint, format_version, status, rounds_completed,
              token_count, usage, messages, tool_calls, final_text, stop_reason,
              structured_output, pending_round, resume_attempts, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?16)
         ON CONFLICT(id) DO UPDATE SET
             conversation_id = excluded.conversation_id,
             fingerprint = excluded.fingerprint,
             format_version = excluded.format_version,
             status = excluded.status,
             rounds_completed = excluded.rounds_completed,
             token_count = excluded.token_count,
             usage = excluded.usage,
             messages = excluded.messages,
             tool_calls = excluded.tool_calls,
             final_text = excluded.final_text,
             stop_reason = excluded.stop_reason,
             structured_output = excluded.structured_output,
             pending_round = excluded.pending_round,
             resume_attempts = excluded.resume_attempts,
             updated_at = excluded.updated_at",
        libsql::params![
            columns.id,
            columns.conversation_id,
            columns.fingerprint,
            columns.format_version,
            columns.status,
            columns.rounds_completed,
            columns.token_count,
            columns.usage,
            columns.messages,
            columns.tool_calls,
            columns.final_text,
            columns.stop_reason,
            columns.structured_output,
            columns.pending_round,
            columns.resume_attempts,
            now.to_sql(),
        ],
    )
    .await
    .map_err(failed("save_checkpoint"))?;

    Ok(())
}

/// Loads a checkpoint by ID.
///
/// `Ok(None)` means no such checkpoint, which is the ordinary answer on a
/// turn's first run and never an error.
///
/// # Errors
///
/// Returns an error if the query fails or a stored column will not decode.
pub async fn load_checkpoint(
    conn: &Connection,
    id: &CheckpointId,
) -> Result<Option<CheckpointRecord>, PersistenceError> {
    let sql = format!("SELECT {CHECKPOINT_COLUMNS} FROM turn_checkpoints WHERE id = ?1");
    let mut rows = conn
        .query(&sql, [id.to_string()])
        .await
        .map_err(failed("load_checkpoint"))?;

    let Some(row) = rows.next().await.map_err(failed("load_checkpoint"))? else {
        return Ok(None);
    };

    parse_checkpoint_row(&row).map(Some)
}

/// Lists checkpoints, newest first, optionally narrowed to one status.
///
/// # Errors
///
/// Returns an error if the query fails or a stored column will not decode.
pub async fn list_checkpoints(
    conn: &Connection,
    status: Option<CheckpointStatus>,
) -> Result<Vec<CheckpointRecord>, PersistenceError> {
    let mut rows = match status {
        Some(status) => {
            let sql = format!(
                "SELECT {CHECKPOINT_COLUMNS} FROM turn_checkpoints
                 WHERE status = ?1 ORDER BY updated_at DESC, id DESC"
            );
            conn.query(&sql, [status.as_str().to_string()]).await
        }
        None => {
            let sql = format!(
                "SELECT {CHECKPOINT_COLUMNS} FROM turn_checkpoints
                 ORDER BY updated_at DESC, id DESC"
            );
            conn.query(&sql, ()).await
        }
    }
    .map_err(failed("list_checkpoints"))?;

    let mut records = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("list_checkpoints"))? {
        records.push(parse_checkpoint_row(&row)?);
    }

    Ok(records)
}

/// Deletes a checkpoint. Deleting one that is not there is not an error.
///
/// # Errors
///
/// Returns an error if the delete fails.
pub async fn delete_checkpoint(
    conn: &Connection,
    id: &CheckpointId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "DELETE FROM turn_checkpoints WHERE id = ?1",
        [id.to_string()],
    )
    .await
    .map_err(failed("delete_checkpoint"))?;

    Ok(())
}

/// Turns one `turn_checkpoints` row into a record.
///
/// Reading the columns is all this does; interpreting them is
/// [`decode_row`]'s job, which is pure and tested without a database.
fn parse_checkpoint_row(row: &libsql::Row) -> Result<CheckpointRecord, PersistenceError> {
    let text = |index: i32| -> Result<String, PersistenceError> {
        row.get::<String>(index)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))
    };
    let maybe_text = |index: i32| -> Result<Option<String>, PersistenceError> {
        row.get::<Option<String>>(index)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))
    };
    let count = |index: i32| -> Result<u32, PersistenceError> {
        let raw = row
            .get::<i64>(index)
            .map_err(|e| PersistenceError::deserialization_failed(e.to_string()))?;
        u32::try_from(raw).map_err(|_| {
            PersistenceError::deserialization_failed(format!(
                "checkpoint column {index} holds {raw}, which is not a count"
            ))
        })
    };

    let columns = CheckpointColumns {
        id: text(0)?,
        conversation_id: maybe_text(1)?,
        fingerprint: text(2)?,
        format_version: count(3)?,
        status: text(4)?,
        rounds_completed: count(5)?,
        token_count: count(6)?,
        usage: text(7)?,
        messages: text(8)?,
        tool_calls: text(9)?,
        final_text: maybe_text(10)?,
        stop_reason: maybe_text(11)?,
        structured_output: maybe_text(12)?,
        pending_round: maybe_text(13)?,
        resume_attempts: count(14)?,
    };

    decode_row(&columns).map_err(|e| PersistenceError::deserialization_failed(e.to_string()))
}

/// The turn a session is in, counted from 1: that of the last question, for
/// as long as nothing is kept behind it, and the next one after that.
///
/// `None` when there is no such session.
///
/// A chat may keep a question when its turn begins, or all of the turn when
/// it ends. A turn that runs is counted right either way, unless the one
/// before it kept nothing behind its question and this one is not kept yet.
/// A summary of earlier messages is not a question, and nor is a note.
///
/// # Errors
///
/// When the query fails.
pub async fn session_turn(
    conn: &Connection,
    session: &str,
) -> Result<Option<u32>, PersistenceError> {
    let is_question = format!(
        "m.role = 'user' AND m.elided_prefix IS NULL AND NOT {}",
        note::is_a_note_in_sql("m.content")
    );
    let query = format!(
        "SELECT (SELECT COUNT(*) FROM messages m
                  WHERE m.conversation_id = s.conversation_id AND {is_question}),
                (SELECT {is_question} FROM messages m
                  WHERE m.conversation_id = s.conversation_id ORDER BY m.rowid DESC LIMIT 1)
         FROM sessions s WHERE s.name = ?1"
    );
    let mut rows = conn
        .query(&query, [session.to_string()])
        .await
        .map_err(failed("session_turn"))?;
    let Some(row) = rows.next().await.map_err(failed("session_turn"))? else {
        return Ok(None);
    };
    let read = |e: libsql::Error| PersistenceError::deserialization_failed(e.to_string());
    let asked: i64 = row.get(0).map_err(read)?;
    let is_open: Option<i64> = row.get(1).map_err(read)?;
    let turn = if is_open == Some(1) { asked } else { asked + 1 };
    Ok(u32::try_from(turn).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistence_config_new() {
        let config = PersistenceConfig::new("test.db");
        assert_eq!(config.db_path, "test.db");
        assert!(!config.is_in_memory());
    }

    #[test]
    fn persistence_config_in_memory() {
        let config = PersistenceConfig::in_memory();
        assert_eq!(config.db_path, ":memory:");
        assert!(config.is_in_memory());
    }

    #[test]
    fn persistence_config_for_agent() {
        let agent_id = AgentId::new();
        let config = PersistenceConfig::for_agent(&agent_id, Path::new("/data"));
        assert!(config.db_path.contains(&agent_id.to_string()));
        assert!(config.db_path.ends_with(".db"));
    }

    #[test]
    fn persistence_config_default() {
        let config = PersistenceConfig::default();
        assert_eq!(config.db_path, "acton-ai.db");
    }

    #[test]
    fn parse_message_role_valid() {
        assert_eq!(parse_message_role("system").unwrap(), MessageRole::System);
        assert_eq!(parse_message_role("user").unwrap(), MessageRole::User);
        assert_eq!(
            parse_message_role("assistant").unwrap(),
            MessageRole::Assistant
        );
        assert_eq!(parse_message_role("tool").unwrap(), MessageRole::Tool);
    }

    #[test]
    fn parse_message_role_invalid() {
        let result = parse_message_role("unknown");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("unknown"));
    }

    #[test]
    fn any_query_that_meets_a_locked_database_says_so_in_plain_words() {
        // 5 is SQLITE_BUSY, 517 is SQLITE_BUSY_SNAPSHOT, 6 is SQLITE_LOCKED.
        for code in [5, 517, 6] {
            let refused = libsql::Error::SqliteFailure(code, "database is locked".to_string());
            let error = failed("load_conversation_messages")(refused);

            assert!(error.is_busy(), "code {code}: {error}");
            assert!(
                error
                    .to_string()
                    .starts_with("could not load conversation messages: another process"),
                "{error}"
            );
        }

        let broken = libsql::Error::SqliteFailure(11, "database disk image is malformed".into());
        let error = failed("load_conversation_messages")(broken);
        assert!(!error.is_busy());
        assert!(error.to_string().contains("malformed"), "{error}");
    }

    #[test]
    fn a_locked_database_is_reported_as_busy_and_not_as_damaged() {
        // 5 is SQLITE_BUSY, 517 is SQLITE_BUSY_SNAPSHOT, 6 is SQLITE_LOCKED.
        for code in [5, 517, 6] {
            let refused = libsql::Error::SqliteFailure(code, "database is locked".to_string());
            let error = schema_error(&refused);

            assert!(error.is_busy(), "code {code}: {error}");
            let said = error.to_string();
            assert!(!said.contains("corrupt"), "{said}");
            assert!(said.contains("run the command again"), "{said}");
        }
    }

    #[test]
    fn any_other_schema_failure_keeps_its_own_words() {
        let refused = libsql::Error::SqliteFailure(1, "near \"TABEL\": syntax error".to_string());
        let error = schema_error(&refused);

        assert!(!error.is_busy());
        assert!(error.to_string().contains("syntax error"), "{error}");
    }

    #[tokio::test]
    async fn a_database_this_build_set_up_is_recognised_without_writing_to_it() {
        let conn = fresh_connection().await;
        assert!(schema_is_current(&conn).await);

        // Setting it up again is a read and nothing else.
        let before = conn.total_changes();
        initialize_schema(&conn).await.expect("nothing to do");
        assert_eq!(conn.total_changes(), before);
    }

    #[tokio::test]
    async fn a_new_database_is_not_taken_for_one_that_is_set_up() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");

        assert!(!schema_is_current(&conn).await);
    }

    /// A connection over a fresh in-memory database with the current schema.
    async fn fresh_connection() -> Connection {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        initialize_schema(&conn).await.expect("the schema applies");
        conn
    }

    /// The `sessions` table exactly as schema version 2 created it, plus the
    /// version row a v2 process would have left behind.
    const V2_SESSIONS: &str = r"
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY);
INSERT OR REPLACE INTO schema_version (version) VALUES (2);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT,
    tool_call_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS sessions (
    name TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    system_prompt TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_active TEXT NOT NULL DEFAULT (datetime('now'))
);
";

    async fn schema_version(conn: &Connection) -> u32 {
        let mut rows = conn
            // `version` is the primary key, so an upgrade adds a row rather
            // than replacing the old one; the newest is the one in force.
            .query("SELECT MAX(version) FROM schema_version", ())
            .await
            .expect("the version row reads");
        let row = rows
            .next()
            .await
            .expect("the version row reads")
            .expect("a version row exists");
        let version: i64 = row.get(0).expect("the version is an integer");
        u32::try_from(version).expect("the version is small")
    }

    fn at(text: &str) -> EventTime {
        EventTime::parse_rfc3339(text).expect("a valid timestamp")
    }

    #[tokio::test]
    async fn a_session_is_listed_by_its_first_question_and_else_by_its_first_command() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        initialize_schema(&conn).await.expect("the schema applies");
        let ran = |command: &str| {
            let opening = crate::shell::NOTE_OPENING;
            Message::user(note::wrap(&format!(
                "{opening}\n$ {command}\nsome output\n[exit code 0]"
            )))
        };
        let noted = || Message::user(note::wrap("It rains outside."));
        let long = "x".repeat(SESSION_OPENING_CHARS * 2);
        // Only a whole note is passed over, not what merely starts like one.
        let quoted = "[note note_01h455vb4pex5vsknk084sn02q] what does this line mean?";
        let cut_question = &long[..SESSION_OPENING_CHARS];
        let cut_command = format!("!{}", &long[1..SESSION_OPENING_CHARS]);
        let sessions: [(&str, Vec<Message>, Option<&str>); 7] = [
            (
                "asked-later",
                vec![ran("ls"), noted(), Message::user("What is this?")],
                Some("What is this?"),
            ),
            (
                "only-commands",
                vec![noted(), ran("git status"), ran("ls")],
                Some("!git status"),
            ),
            ("only-a-note", vec![noted()], None),
            ("quoted", vec![Message::user(quoted)], Some(quoted)),
            (
                "long",
                vec![Message::user(long.as_str())],
                Some(cut_question),
            ),
            ("long-command", vec![ran(&long)], Some(&cut_command)),
            ("empty", Vec::new(), None),
        ];
        for (name, messages, _) in &sessions {
            let conversation = create_session(&conn, name, &AgentId::new(), None, None)
                .await
                .expect("a session");
            for message in messages {
                save_message(&conn, &conversation, message)
                    .await
                    .expect("saving succeeds");
            }
        }

        let listed = list_session_summaries(&conn).await.expect("a list");
        for (name, _, opening) in &sessions {
            let session = listed.iter().find(|s| s.name == *name).expect("listed");
            assert_eq!(session.opening.as_deref(), *opening, "{name}");
            // One question at most, and a command is none.
            let asked = opening.filter(|text| !text.starts_with('!'));
            assert_eq!(session.latest.as_deref(), asked, "{name}");
        }
    }

    #[tokio::test]
    async fn the_latest_question_of_a_chat_is_listed_beside_its_first() {
        let conn = fresh_connection().await;
        let conversation = create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .expect("a session");
        for message in [
            Message::user("one"),
            Message::assistant("First."),
            Message::user("two"),
            Message::assistant("Second."),
        ] {
            save_message(&conn, &conversation, &message)
                .await
                .expect("saving succeeds");
        }
        let listed = list_session_summaries(&conn).await.expect("a list");
        assert_eq!(listed[0].opening.as_deref(), Some("one"));
        assert_eq!(listed[0].latest.as_deref(), Some("two"));
    }

    #[tokio::test]
    async fn what_is_due_is_decided_by_the_time_passed_in() {
        let conn = fresh_connection().await;
        create_session(&conn, "main", &AgentId::new(), None, None)
            .await
            .expect("creating succeeds");
        let id = create_heartbeat_entry(
            &conn,
            "main",
            "check the disk",
            None,
            None,
            at("2026-01-01T00:00:00Z"),
        )
        .await
        .expect("creating succeeds");

        // Ran on the 1st, next due on the 3rd.
        update_entry_after_run(
            &conn,
            &id,
            Some("2026-01-03 00:00:00"),
            at("2026-01-01T09:30:00Z"),
        )
        .await
        .expect("updating succeeds");

        // Dates chosen far from today, so a comparison against SQLite's own
        // clock would give the opposite answer to both of these.
        let on_the_2nd = list_due_entries(&conn, at("2026-01-02T00:00:00Z"))
            .await
            .expect("listing succeeds");
        assert!(on_the_2nd.is_empty(), "not due yet on the 2nd");

        let on_the_3rd = list_due_entries(&conn, at("2026-01-03T00:00:00Z"))
            .await
            .expect("listing succeeds");
        assert_eq!(on_the_3rd.len(), 1, "due exactly at next_due");
        assert_eq!(
            on_the_3rd[0].last_run.as_deref(),
            Some("2026-01-01 09:30:00")
        );
        assert_eq!(on_the_3rd[0].created_at, "2026-01-01 00:00:00");

        let for_session = list_entries_for_session(&conn, "main", at("2026-01-02T00:00:00Z"))
            .await
            .expect("listing succeeds");
        assert!(for_session.is_empty(), "the per-session query agrees");
    }

    #[tokio::test]
    async fn touching_a_session_records_the_time_passed_in() {
        let conn = fresh_connection().await;
        create_session(&conn, "main", &AgentId::new(), None, None)
            .await
            .expect("creating succeeds");
        touch_session(&conn, "main", at("2030-06-01T12:00:00Z"))
            .await
            .expect("touching succeeds");

        let session = list_sessions(&conn)
            .await
            .expect("listing succeeds")
            .into_iter()
            .find(|s| s.name == "main")
            .expect("the session exists");
        assert_eq!(session.last_active, "2030-06-01 12:00:00");
    }

    #[tokio::test]
    async fn a_session_keeps_its_metadata_through_the_database() {
        let conn = fresh_connection().await;
        let agent = AgentId::new();

        let with = create_session(&conn, "with", &agent, Some("sys"), Some(r#"{"a":1}"#))
            .await
            .expect("creating succeeds");
        let without = create_session(&conn, "without", &agent, None, None)
            .await
            .expect("creating succeeds");
        assert_ne!(with, without);

        let with = resolve_session(&conn, "with")
            .await
            .expect("resolving succeeds")
            .expect("the session exists");
        assert_eq!(with.metadata.as_deref(), Some(r#"{"a":1}"#));
        assert_eq!(with.system_prompt.as_deref(), Some("sys"));

        let without = resolve_session(&conn, "without")
            .await
            .expect("resolving succeeds")
            .expect("the session exists");
        assert_eq!(without.metadata, None);

        // Metadata rides through the listing too, and is absent from the
        // serialized form when there is none.
        let listed = list_sessions(&conn).await.expect("listing succeeds");
        assert_eq!(listed.len(), 2);
        let json = serde_json::to_string(&without).expect("serializes");
        assert!(!json.contains("metadata"), "{json}");
    }

    #[tokio::test]
    async fn metadata_is_updated_in_place_and_refused_for_a_missing_session() {
        let conn = fresh_connection().await;
        create_session(&conn, "s", &AgentId::new(), None, Some("v1"))
            .await
            .expect("creating succeeds");

        update_session_metadata(&conn, "s", Some("v2"))
            .await
            .expect("updating succeeds");
        assert_eq!(
            resolve_session(&conn, "s").await.unwrap().unwrap().metadata,
            Some("v2".to_string())
        );

        update_session_metadata(&conn, "s", None)
            .await
            .expect("clearing succeeds");
        assert_eq!(
            resolve_session(&conn, "s").await.unwrap().unwrap().metadata,
            None
        );

        let error = update_session_metadata(&conn, "missing", Some("v1"))
            .await
            .expect_err("a missing session cannot be updated");
        assert!(error.is_not_found(), "{error}");
    }

    #[tokio::test]
    async fn a_version_2_database_gains_the_metadata_column_once() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        conn.execute_batch(V2_SESSIONS)
            .await
            .expect("the v2 schema applies");
        // A session a v2 process wrote, with no metadata column to write to.
        conn.execute(
            "INSERT INTO sessions (name, conversation_id, agent_id) VALUES ('old', 'c', 'a')",
            (),
        )
        .await
        .expect("a v2 row inserts");
        assert!(!has_column(
            &table_columns(&conn, "sessions").await.unwrap(),
            SESSION_METADATA_COLUMN
        ));
        assert_eq!(schema_version(&conn).await, 2);

        initialize_schema(&conn).await.expect("the upgrade applies");

        let columns = table_columns(&conn, "sessions").await.unwrap();
        assert!(has_column(&columns, SESSION_METADATA_COLUMN), "{columns:?}");
        assert_eq!(schema_version(&conn).await, SCHEMA_VERSION);

        // The old row survives, reads back with no metadata, and is
        // updatable now that the column exists.
        let mut rows = conn
            .query("SELECT metadata FROM sessions WHERE name = 'old'", ())
            .await
            .expect("the old row reads");
        let row = rows.next().await.unwrap().expect("the old row is there");
        let metadata: Option<String> = row.get(0).expect("the new column reads");
        assert_eq!(metadata, None);
        update_session_metadata(&conn, "old", Some("migrated"))
            .await
            .expect("the upgraded row updates");

        // Running the initializer again is a no-op, not a second ALTER.
        initialize_schema(&conn)
            .await
            .expect("re-initializing an upgraded database succeeds");
        let again = table_columns(&conn, "sessions").await.unwrap();
        assert_eq!(again, columns);
    }

    fn project_chat(project: &str, preferred_name: &str) -> NewProjectSession {
        NewProjectSession {
            project: project.to_string(),
            preferred_name: preferred_name.to_string(),
            agent_id: AgentId::new(),
            system_prompt: Some("Be brief.".to_string()),
            open_elsewhere: Vec::new(),
        }
    }

    #[test]
    fn a_taken_session_name_gives_way_to_the_next_numbered_one() {
        let taken = ["api", "api-2", "web"];
        let is_taken = |name: &str| taken.contains(&name);

        assert_eq!(free_session_name("docs", is_taken), "docs");
        assert_eq!(free_session_name("web", is_taken), "web-2");
        assert_eq!(free_session_name("api", is_taken), "api-3");
    }

    #[tokio::test]
    async fn a_project_gets_one_chat_and_finds_it_again() {
        let conn = fresh_connection().await;

        let first = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .expect("the first open creates the chat");
        assert!(first.created);
        assert_eq!(first.session.name, "api");
        assert_eq!(first.session.project.as_deref(), Some("/work/api"));
        assert_eq!(first.session.system_prompt.as_deref(), Some("Be brief."));

        // A later open asks for a different prompt and agent, and gets the
        // chat that is there, as it was made.
        let again = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .expect("the second open finds it");
        assert!(!again.created);
        assert_eq!(again.session, first.session);
        assert_eq!(list_sessions(&conn).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn two_projects_with_one_directory_name_keep_separate_chats() {
        let conn = fresh_connection().await;
        // A session somebody named by hand is not a project's chat, and is
        // never handed out as one.
        create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .expect("a named session is created");

        let work = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        let play = open_project_session(&conn, &project_chat("/play/api", "api"))
            .await
            .unwrap();

        assert_eq!(work.session.name, "api-2");
        assert_eq!(play.session.name, "api-3");
        assert_ne!(work.session.conversation_id, play.session.conversation_id);

        let named = resolve_session(&conn, "api").await.unwrap().unwrap();
        assert_eq!(named.project, None);
        assert_eq!(
            resolve_project_session(&conn, "/play/api")
                .await
                .unwrap()
                .map(|session| session.name),
            Some("api-3".to_string())
        );
    }

    /// The project's chat is open in another terminal: the caller says so
    /// and gets a chat of its own, tied to the same project.
    #[tokio::test]
    async fn a_project_whose_chat_is_open_elsewhere_gets_another() {
        let conn = fresh_connection().await;
        open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();

        let mut second = project_chat("/work/api", "api");
        second.open_elsewhere = vec!["api".to_string()];
        let other = open_project_session(&conn, &second).await.unwrap();

        assert!(other.created);
        assert_eq!(other.session.name, "api-2");
        assert_eq!(other.session.project.as_deref(), Some("/work/api"));
        assert_eq!(other.others, ["api"]);

        // With both open elsewhere a third is made, and with only the
        // first open the second is found again.
        let again = open_project_session(&conn, &second).await.unwrap();
        assert!(!again.created);
        assert_eq!(again.session.name, "api-2");
        second.open_elsewhere.push("api-2".to_string());
        let third = open_project_session(&conn, &second).await.unwrap();
        assert!(third.created);
        assert_eq!(third.session.name, "api-3");
    }

    /// `last_active` is in whole seconds, so two chats that a script uses
    /// one after the other can have the same.
    #[tokio::test]
    async fn of_two_chats_used_in_the_same_second_the_one_written_to_last_goes_first() {
        let conn = fresh_connection().await;
        let mut second = project_chat("/work/api", "api");
        let first = open_project_session(&conn, &second).await.unwrap().session;
        second.open_elsewhere = vec!["api".to_string()];
        let second = open_project_session(&conn, &second).await.unwrap().session;
        let now = at("2026-12-25T10:00:00Z");
        let chats = [&first, &second];
        for chat in chats {
            touch_session(&conn, &chat.name, now).await.unwrap();
        }
        // Without a message in either, the one made last was used last.
        for used in [None, Some(&first), Some(&second), Some(&first)] {
            if let Some(chat) = used {
                let asked = Message::user("hello");
                let saved = save_message(&conn, &chat.conversation_id, &asked);
                saved.await.unwrap();
            }
            let last = &used.unwrap_or(&second).name;
            let of_project = project_sessions(&conn, "/work/api").await.unwrap();
            let all = list_sessions(&conn).await.unwrap();
            let summaries = list_session_summaries(&conn).await.unwrap();
            assert_eq!(&of_project[0].name, last);
            assert_eq!(&all[0].name, last);
            assert_eq!(&summaries[0].name, last);
        }
    }

    /// With several chats and none open, the one used last is the one a
    /// plain start continues.
    #[tokio::test]
    async fn the_chat_used_last_is_the_one_opened() {
        let conn = fresh_connection().await;
        open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        let mut second = project_chat("/work/api", "api");
        second.open_elsewhere = vec!["api".to_string()];
        open_project_session(&conn, &second).await.unwrap();
        for (name, at) in [
            ("api", "2026-01-02 00:00:00"),
            ("api-2", "2026-01-01 00:00:00"),
        ] {
            conn.execute(
                "UPDATE sessions SET last_active = ?1 WHERE name = ?2",
                libsql::params![at, name],
            )
            .await
            .unwrap();
        }

        let opened = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        assert_eq!(opened.session.name, "api");
        assert_eq!(opened.others, ["api-2"]);

        conn.execute(
            "UPDATE sessions SET last_active = '2026-01-03 00:00:00' WHERE name = 'api-2'",
            (),
        )
        .await
        .unwrap();
        let opened = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        assert_eq!(opened.session.name, "api-2");
        assert_eq!(opened.others, ["api"]);
    }

    /// A build from before schema version 8 opened the database and put
    /// back its rule of one chat for a project. A second chat is still
    /// made.
    #[tokio::test]
    async fn an_older_builds_rule_of_one_chat_does_not_stop_a_second() {
        let conn = fresh_connection().await;
        open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project) \
             WHERE project IS NOT NULL",
            (),
        )
        .await
        .expect("the older build's index goes back");

        let mut second = project_chat("/work/api", "api");
        second.open_elsewhere = vec!["api".to_string()];
        let other = open_project_session(&conn, &second)
            .await
            .expect("a second chat is made");
        assert_eq!(other.session.name, "api-2");
    }

    /// A build looks only for its own version and skips its setup when it
    /// finds it. So the setup leaves no older version behind, and takes
    /// out again what an older build put back.
    #[tokio::test]
    async fn the_setup_leaves_no_older_version_for_an_older_build_to_find() {
        let conn = fresh_connection().await;
        // As a build at version 7 leaves it after running its own setup.
        conn.execute(
            "INSERT OR REPLACE INTO schema_version (version) VALUES (7)",
            (),
        )
        .await
        .unwrap();
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project) \
             WHERE project IS NOT NULL",
            (),
        )
        .await
        .unwrap();
        assert!(!schema_is_current(&conn).await);

        initialize_schema(&conn)
            .await
            .expect("the setup runs again");

        let mut rows = conn
            .query("SELECT version FROM schema_version ORDER BY version", ())
            .await
            .unwrap();
        let mut versions = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            versions.push(row.get::<u32>(0).unwrap());
        }
        assert_eq!(versions, [SCHEMA_VERSION]);
        let mut rows = conn
            .query(
                "SELECT COUNT(*) FROM sqlite_master WHERE name = 'idx_sessions_project'",
                (),
            )
            .await
            .unwrap();
        let left: i64 = rows.next().await.unwrap().unwrap().get(0).unwrap();
        assert_eq!(left, 0, "the older build's rule is gone again");
        assert!(schema_is_current(&conn).await);
    }

    /// What a build from before schema version 8 meets in a database where
    /// a project has two chats: the index it creates when it sets the
    /// schema up is refused, so it stops before it reads or writes a chat.
    #[tokio::test]
    async fn an_older_build_is_refused_at_setup_once_a_project_has_two_chats() {
        let conn = fresh_connection().await;
        open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        let mut second = project_chat("/work/api", "api");
        second.open_elsewhere = vec!["api".to_string()];
        open_project_session(&conn, &second).await.unwrap();

        let refused = conn
            .execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project) \
                 WHERE project IS NOT NULL",
                (),
            )
            .await
            .expect_err("two chats of one project do not fit the older rule");
        assert!(
            refused.to_string().contains("sessions.project"),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn deleting_a_projects_chat_lets_the_project_start_a_new_one() {
        let conn = fresh_connection().await;
        let first = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();
        delete_session(&conn, "api").await.unwrap();

        let second = open_project_session(&conn, &project_chat("/work/api", "api"))
            .await
            .unwrap();

        assert!(second.created);
        assert_eq!(second.session.name, "api");
        assert_ne!(
            second.session.conversation_id,
            first.session.conversation_id
        );
    }

    #[tokio::test]
    async fn an_older_database_gains_the_project_column_and_keeps_its_sessions() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        // The sessions table as versions 3 to 5 had it.
        conn.execute_batch(V2_SESSIONS)
            .await
            .expect("the older schema applies");
        conn.execute("ALTER TABLE sessions ADD COLUMN metadata TEXT", ())
            .await
            .expect("the version 3 column applies");
        conn.execute(
            "INSERT INTO sessions (name, conversation_id, agent_id) VALUES ('main', ?1, ?2)",
            [
                ConversationId::new().to_string(),
                AgentId::new().to_string(),
            ],
        )
        .await
        .expect("an older row inserts");

        initialize_schema(&conn).await.expect("the upgrade applies");

        let columns = table_columns(&conn, "sessions").await.unwrap();
        assert!(has_column(&columns, SESSION_PROJECT_COLUMN), "{columns:?}");
        assert_eq!(schema_version(&conn).await, SCHEMA_VERSION);

        // The old session is still found by its name and belongs to no
        // project, so no project is handed its conversation.
        let listed = list_sessions(&conn).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "main");
        assert_eq!(listed[0].project, None);
        // Nor has it a title, and it takes one.
        assert!(has_column(&columns, SESSION_TITLE_COLUMN), "{columns:?}");
        assert_eq!(listed[0].title, None);
        set_session_title(&conn, "main", Some("Main work"))
            .await
            .expect("an upgraded session takes a title");
        let opened = open_project_session(&conn, &project_chat("/work/main", "main"))
            .await
            .expect("a project opens its chat in the upgraded database");
        assert_eq!(opened.session.name, "main-2");

        // Running the initializer again changes nothing.
        initialize_schema(&conn)
            .await
            .expect("re-initializing an upgraded database succeeds");
        assert_eq!(table_columns(&conn, "sessions").await.unwrap(), columns);
    }

    #[tokio::test]
    async fn an_older_database_gains_the_fact_columns_and_keeps_its_memories() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        // The memories table as versions 1 to 6 had it.
        conn.execute_batch(
            "CREATE TABLE memories (
                 id TEXT PRIMARY KEY,
                 agent_id TEXT NOT NULL,
                 content TEXT NOT NULL,
                 embedding BLOB,
                 created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );",
        )
        .await
        .expect("the older schema applies");
        let agent = AgentId::new();
        let id = MemoryId::new();
        conn.execute(
            "INSERT INTO memories (id, agent_id, content) VALUES (?1, ?2, 'kept from before')",
            [id.to_string(), agent.to_string()],
        )
        .await
        .expect("an older row inserts");

        initialize_schema(&conn).await.expect("the upgrade applies");

        let columns = table_columns(&conn, "memories").await.unwrap();
        for (column, _) in MEMORY_FACT_COLUMNS {
            assert!(has_column(&columns, column), "{column} in {columns:?}");
        }
        assert_eq!(schema_version(&conn).await, SCHEMA_VERSION);

        // The old memory reads back for its agent, and is no project's fact.
        let kept = load_memories_for_agent(&conn, &agent, None).await.unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].id, id);
        assert_eq!(kept[0].content, "kept from before");
        let mut rows = conn
            .query(
                "SELECT project, origin, revision FROM memories WHERE id = ?1",
                [id.to_string()],
            )
            .await
            .unwrap();
        let row = rows.next().await.unwrap().expect("the row is there");
        assert_eq!(row.get::<Option<String>>(0).unwrap(), None);
        assert_eq!(row.get::<Option<String>>(1).unwrap(), None);
        assert_eq!(row.get::<i64>(2).unwrap(), 1);

        // Running the initializer again changes nothing.
        initialize_schema(&conn)
            .await
            .expect("re-initializing an upgraded database succeeds");
        assert_eq!(table_columns(&conn, "memories").await.unwrap(), columns);
    }

    /// A turn of the session `name`: a question, the summaries it made and
    /// an answer.
    fn turn(
        name: &str,
        conversation_id: &ConversationId,
        asked: &str,
        summaries: &[(&str, usize)],
        answered: Option<&str>,
    ) -> SessionTurn {
        SessionTurn {
            session: name.to_string(),
            conversation_id: conversation_id.clone(),
            asked: vec![Message::user(asked)],
            compactions: summaries
                .iter()
                .map(|(summary, elided)| crate::memory::CompactionRecord {
                    summary: (*summary).to_string(),
                    outcome: crate::memory::CompactionOutcome {
                        messages_before: elided + 1,
                        messages_after: 1,
                        tokens_before: 100,
                        tokens_after: 10,
                        messages_elided: *elided,
                    },
                    elided_prefix_len: *elided,
                })
                .collect(),
            answered: answered.map(Message::assistant).into_iter().collect(),
            note: None,
            replaces_note: false,
            position: None,
        }
    }

    async fn texts(conn: &Connection, conversation_id: &ConversationId) -> Vec<String> {
        load_conversation_messages(conn, conversation_id)
            .await
            .expect("the messages load")
            .iter()
            .map(|message| message.text().to_string())
            .collect()
    }

    #[tokio::test]
    async fn a_turn_is_saved_in_the_order_it_happened_and_marks_the_session_active() {
        let conn = fresh_connection().await;
        let conversation = create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .unwrap();

        let first = turn("api", &conversation, "one?", &[], Some("one."));
        let rows = save_session_turn(&conn, &first, at("2026-12-25T10:00:00Z"))
            .await
            .expect("the turn is saved");
        assert_eq!(rows, 2);
        // The second turn summarized everything before its own question.
        let second = turn(
            "api",
            &conversation,
            "two?",
            &[("what came before", 3)],
            Some("two."),
        );
        let rows = save_session_turn(&conn, &second, at("2026-12-25T11:30:00Z"))
            .await
            .expect("the turn is saved");
        assert_eq!(rows, 3);

        // Every row is there, the summary between the question and its
        // answer, which is where it happened.
        let saved = texts(&conn, &conversation).await;
        assert_eq!(saved.len(), 5);
        assert_eq!(saved[..3], ["one?", "one.", "two?"]);
        assert!(saved[3].contains("what came before"), "{}", saved[3]);
        assert_eq!(saved[4], "two.");
        // Read back to continue, the summary stands in for the three
        // messages it covers.
        let resumed = load_conversation_history(&conn, &conversation)
            .await
            .unwrap();
        assert_eq!(resumed.len(), 2);
        assert!(resumed[0].text().contains("what came before"));
        assert_eq!(resumed[1].text(), "two.");

        let session = resolve_session(&conn, "api").await.unwrap().unwrap();
        assert_eq!(session.last_active, "2026-12-25 11:30:00");
        assert_eq!(session.message_count, 5);
    }

    #[tokio::test]
    async fn a_turn_stopped_before_its_answer_saves_what_was_sent() {
        let conn = fresh_connection().await;
        let conversation = create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .unwrap();

        let stopped = turn("api", &conversation, "one?", &[], None);
        let rows = save_session_turn(&conn, &stopped, at("2026-12-25T10:00:00Z"))
            .await
            .expect("the turn is saved");

        assert_eq!(rows, 1);
        assert_eq!(texts(&conn, &conversation).await, ["one?"]);
    }

    #[tokio::test]
    async fn the_turn_of_now_is_the_same_whether_its_question_is_kept_yet() {
        let conn = fresh_connection().await;
        let conversation = create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .unwrap();
        let now = || async { session_turn(&conn, "api").await.unwrap() };
        assert_eq!(session_turn(&conn, "none").await.unwrap(), None);
        assert_eq!(now().await, Some(1));

        let mut asked = turn("api", &conversation, "one?", &[], None);
        let at = at("2026-12-25T10:00:00Z");
        save_session_turn(&conn, &asked, at).await.unwrap();
        assert_eq!(now().await, Some(1));
        let mut answer = turn("api", &conversation, "", &[], Some("one."));
        answer.asked.clear();
        save_session_turn(&conn, &answer, at).await.unwrap();
        assert_eq!(now().await, Some(2));

        // What goes ahead of a question is not one.
        let told = Message::user(note::wrap("The person stopped it."));
        asked.asked.insert(0, told);
        save_session_turn(&conn, &asked, at).await.unwrap();
        assert_eq!(now().await, Some(2));
    }

    #[tokio::test]
    async fn a_turn_that_cannot_be_saved_whole_is_not_saved_at_all() {
        let conn = fresh_connection().await;
        let conversation = create_session(&conn, "api", &AgentId::new(), None, None)
            .await
            .unwrap();
        save_session_turn(
            &conn,
            &turn("api", &conversation, "one?", &[], Some("one.")),
            at("2026-12-25T10:00:00Z"),
        )
        .await
        .unwrap();
        // The database refuses the answer of the next turn, after it has
        // taken the question and the summary.
        conn.execute_batch(
            "CREATE TRIGGER refuse_answers BEFORE INSERT ON messages
             WHEN NEW.role = 'assistant'
             BEGIN SELECT RAISE(ABORT, 'no room for an answer'); END;",
        )
        .await
        .unwrap();

        let refused = save_session_turn(
            &conn,
            &turn(
                "api",
                &conversation,
                "two?",
                &[("what came before", 3)],
                Some("two."),
            ),
            at("2026-12-25T11:30:00Z"),
        )
        .await
        .expect_err("the turn cannot be saved");
        assert!(
            refused.to_string().contains("no room for an answer"),
            "{refused}"
        );

        // Not the question, not the summary, and the session was not
        // touched: it reads back as the first turn left it.
        assert_eq!(texts(&conn, &conversation).await, ["one?", "one."]);
        let session = resolve_session(&conn, "api").await.unwrap().unwrap();
        assert_eq!(session.last_active, "2026-12-25 10:00:00");

        // The connection is not left inside the failed transaction: once
        // the database takes answers again, the same turn saves.
        conn.execute("DROP TRIGGER refuse_answers", ())
            .await
            .unwrap();
        save_session_turn(
            &conn,
            &turn("api", &conversation, "two?", &[], Some("two.")),
            at("2026-12-25T11:31:00Z"),
        )
        .await
        .expect("the turn saves once the database takes it");
        assert_eq!(
            texts(&conn, &conversation).await,
            ["one?", "one.", "two?", "two."]
        );
    }

    #[test]
    fn has_column_matches_exact_names_only() {
        let columns = vec!["name".to_string(), "metadata".to_string()];
        assert!(has_column(&columns, "metadata"));
        assert!(!has_column(&columns, "meta"));
        assert!(!has_column(&[], "metadata"));
    }

    #[test]
    fn agent_state_snapshot_serialization() {
        let snapshot = AgentStateSnapshot {
            agent_id: AgentId::new(),
            conversation_id: Some(ConversationId::new()),
            conversation: vec![Message::user("Hello")],
            system_prompt: "You are helpful".to_string(),
        };

        let json = serde_json::to_string(&snapshot).unwrap();
        let deserialized: AgentStateSnapshot = serde_json::from_str(&json).unwrap();

        assert_eq!(snapshot.agent_id, deserialized.agent_id);
        assert_eq!(snapshot.system_prompt, deserialized.system_prompt);
        assert_eq!(snapshot.conversation.len(), deserialized.conversation.len());
    }

    fn png() -> crate::messages::Image {
        crate::messages::Image::from_bytes(
            "image/png",
            &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        )
    }

    /// The `content_parts` column of every message row, oldest first.
    async fn stored_parts(conn: &Connection) -> Vec<(String, Option<String>)> {
        let mut rows = conn
            .query(
                "SELECT content, content_parts FROM messages ORDER BY rowid ASC",
                (),
            )
            .await
            .expect("the rows read");
        let mut out = Vec::new();
        while let Some(row) = rows.next().await.expect("the rows read") {
            out.push((
                row.get(0).expect("content is text"),
                row.get(1).expect("content_parts is text or null"),
            ));
        }
        out
    }

    #[tokio::test]
    async fn a_message_with_an_image_comes_back_with_its_parts_in_order() {
        let conn = fresh_connection().await;
        let conversation = create_conversation(&conn, &AgentId::new())
            .await
            .expect("creating succeeds");

        let plain = Message::user("just text");
        let pictured = Message::user(Content::from("before").image(png()).text("after").image(
            crate::messages::Image::from_url("https://example.com/a.png"),
        ));
        let answer = Message::assistant("a square");
        for message in [&plain, &pictured, &answer] {
            save_message(&conn, &conversation, message)
                .await
                .expect("saving succeeds");
        }

        let loaded = load_conversation_messages(&conn, &conversation)
            .await
            .expect("loading succeeds");
        assert_eq!(loaded, vec![plain, pictured, answer]);

        // A text-only message is the row it always was: its text in
        // `content` and nothing beside it. Only the message with images
        // fills the new column, and its `content` still holds the text for
        // anything that reads the table as text.
        let rows = stored_parts(&conn).await;
        assert_eq!(rows[0], ("just text".to_string(), None));
        assert_eq!(rows[1].0, "before\nafter");
        assert!(rows[1]
            .1
            .as_deref()
            .is_some_and(|json| json.contains("image/png")));
        assert_eq!(rows[2], ("a square".to_string(), None));
    }

    #[tokio::test]
    async fn a_session_written_before_images_existed_opens_and_takes_images() {
        let db = open_database(&PersistenceConfig::in_memory())
            .await
            .expect("an in-memory database opens");
        let conn = db.connect().expect("a connection opens");
        // The messages table here is the one every version up to 0.42
        // created: no `content_parts` column.
        conn.execute_batch(V2_SESSIONS)
            .await
            .expect("the old schema applies");
        let conversation = ConversationId::new();
        conn.execute_batch(&format!(
            "INSERT INTO conversations (id, agent_id) VALUES ('{conversation}', 'a');
             INSERT INTO messages (id, conversation_id, role, content)
                 VALUES ('m1', '{conversation}', 'user', 'an old question');
             INSERT INTO messages (id, conversation_id, role, content, tool_calls)
                 VALUES ('m2', '{conversation}', 'assistant', 'an old answer', NULL);"
        ))
        .await
        .expect("old rows insert");
        assert!(!has_column(
            &table_columns(&conn, "messages").await.unwrap(),
            MESSAGE_PARTS_COLUMN
        ));

        initialize_schema(&conn).await.expect("the upgrade applies");
        // Applying it again changes nothing.
        initialize_schema(&conn)
            .await
            .expect("the upgrade is idempotent");
        assert_eq!(schema_version(&conn).await, SCHEMA_VERSION);

        let old = load_conversation_messages(&conn, &conversation)
            .await
            .expect("old rows load");
        assert_eq!(
            old,
            vec![
                Message::user("an old question"),
                Message::assistant("an old answer")
            ]
        );

        let pictured = Message::user(Content::from("and this picture?").image(png()));
        save_message(&conn, &conversation, &pictured)
            .await
            .expect("the upgraded table takes an image");
        let all = load_conversation_messages(&conn, &conversation)
            .await
            .expect("everything loads");
        assert_eq!(all.len(), 3);
        assert_eq!(all[2], pictured);
    }

    /// The modes of the database's files that exist, by suffix.
    #[cfg(unix)]
    fn modes(db: &Path) -> Vec<(&'static str, u32)> {
        use std::os::unix::fs::PermissionsExt as _;
        ["", "-wal", "-shm"]
            .into_iter()
            .filter_map(|suffix| {
                let mut name = db.as_os_str().to_os_string();
                name.push(suffix);
                let metadata = std::fs::metadata(PathBuf::from(name)).ok()?;
                Some((suffix, metadata.permissions().mode() & 0o777))
            })
            .collect()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_new_database_and_its_companions_are_the_owners_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());

        let (_db, conn) = connect(&config).await.unwrap();
        let seen = modes(&path);
        assert!(seen.iter().any(|(suffix, _)| suffix.is_empty()), "{seen:?}");
        assert!(seen.iter().all(|(_, mode)| *mode == 0o600), "{seen:?}");
        drop(conn);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_database_an_earlier_version_left_readable_is_taken_back() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        {
            let (_db, _conn) = connect(&config).await.unwrap();
        }
        let readable = std::fs::Permissions::from_mode(0o644);
        for (suffix, _) in modes(&path) {
            let mut name = path.as_os_str().to_os_string();
            name.push(suffix);
            std::fs::set_permissions(PathBuf::from(name), readable.clone()).unwrap();
        }
        // A companion left behind by a process that was killed.
        let wal = dir.path().join("chats.db-wal");
        if !wal.exists() {
            std::fs::write(&wal, "").unwrap();
            std::fs::set_permissions(&wal, readable).unwrap();
        }

        let (_db, _conn) = connect(&config).await.unwrap();
        let seen = modes(&path);
        assert!(seen.len() >= 2, "{seen:?}");
        assert!(seen.iter().all(|(_, mode)| *mode == 0o600), "{seen:?}");
    }

    /// Set for the copy of this test binary that looks at a database's
    /// locks from outside the process that holds them.
    #[cfg(unix)]
    const LOCK_PROBE: &str = "ACTON_AI_TEST_LOCK_PROBE";

    /// Whether another process holds any lock on the file. A process never
    /// conflicts with its own locks, so this has to be asked from outside.
    #[cfg(unix)]
    fn another_process_holds_a_lock(path: &Path) -> bool {
        use nix::fcntl::{fcntl, FcntlArg};
        use nix::libc;

        let file = std::fs::OpenOptions::new().read(true).open(path).unwrap();
        let mut probe = libc::flock {
            l_type: libc::F_WRLCK as libc::c_short,
            l_whence: libc::SEEK_SET as libc::c_short,
            l_start: 0,
            l_len: 0,
            l_pid: 0,
        };
        fcntl(&file, FcntlArg::F_GETLK(&mut probe)).unwrap();
        probe.l_type != libc::F_UNLCK as libc::c_short
    }

    /// The other half of the test below: run by it, in a second process.
    #[cfg(unix)]
    #[test]
    fn lock_probe_run_by_the_test_of_a_second_open() {
        let Some(path) = std::env::var_os(LOCK_PROBE) else {
            return;
        };
        assert!(
            another_process_holds_a_lock(Path::new(&path)),
            "the database's locks are gone"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn opening_a_database_again_leaves_the_first_connections_locks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());

        // A connection in the middle of a write holds locks on the file.
        let (_db, conn) = connect(&config).await.unwrap();
        conn.execute("BEGIN IMMEDIATE", ()).await.unwrap();

        let held = || {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "memory::persistence::tests::lock_probe_run_by_the_test_of_a_second_open",
                ])
                .env(LOCK_PROBE, &path)
                .output()
                .unwrap()
                .status
                .success()
        };
        assert!(held(), "the write should hold a lock to begin with");

        // What a second chat in this process does.
        let _second = open_database(&config).await.unwrap();
        assert!(held(), "opening the database again dropped the locks");

        conn.execute("ROLLBACK", ()).await.unwrap();
    }

    async fn versions(conn: &Connection) -> Vec<i64> {
        let mut rows = conn
            .query("SELECT version FROM schema_version ORDER BY version", ())
            .await
            .unwrap();
        let mut found = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            found.push(row.get::<i64>(0).unwrap());
        }
        found
    }

    #[tokio::test]
    async fn a_database_a_newer_build_wrote_is_refused_and_left_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let newer = i64::from(SCHEMA_VERSION) + 1;
        {
            let (_db, conn) = connect(&config).await.unwrap();
            // What a newer build leaves: its own version and no other, and
            // a table this build has never heard of.
            conn.execute("DELETE FROM schema_version", ())
                .await
                .unwrap();
            conn.execute("INSERT INTO schema_version (version) VALUES (?1)", [newer])
                .await
                .unwrap();
            conn.execute("CREATE TABLE of_the_future (id TEXT)", ())
                .await
                .unwrap();
        }
        assert_eq!(
            schema_state(&config).await.unwrap(),
            SchemaState::Ahead {
                found: SCHEMA_VERSION + 1
            }
        );

        let refused = connect(&config).await.expect_err("refused");
        assert!(
            matches!(
                refused.kind(),
                crate::memory::PersistenceErrorKind::NewerSchema { found, known, .. }
                    if *found == SCHEMA_VERSION + 1 && *known == SCHEMA_VERSION
            ),
            "{refused}"
        );
        // It names the file and says what to do.
        let said = refused.to_string();
        assert!(said.contains(&*path.to_string_lossy()), "{said}");
        assert!(said.contains("Open it with the newer version"), "{said}");
        assert!(said.contains("nothing in it was changed"), "{said}");

        // Nothing was changed: the version is the newer build's alone.
        let db = open_database(&config).await.unwrap();
        let conn = db.connect().unwrap();
        assert_eq!(versions(&conn).await, [newer]);
    }

    #[tokio::test]
    async fn a_database_that_cannot_be_read_is_not_taken_for_an_empty_one() {
        let dir = tempfile::tempdir().unwrap();

        // A file nothing has set up: there is nothing in it to copy.
        let empty = dir.path().join("empty.db");
        std::fs::write(&empty, b"").unwrap();
        let config = PersistenceConfig::new(empty.to_string_lossy());
        assert_eq!(schema_state(&config).await.unwrap(), SchemaState::Absent);

        // A file that is not a database. "Absent" would tell an app there
        // is nothing to copy before the store is opened on it.
        let damaged = dir.path().join("damaged.db");
        std::fs::write(&damaged, vec![0x5a_u8; 8192]).unwrap();
        let config = PersistenceConfig::new(damaged.to_string_lossy());
        let refused = schema_state(&config).await;
        assert!(refused.is_err(), "{refused:?}");

        // The setup does not go on to it either, and leaves it as it was.
        let db = libsql::Builder::new_local(&damaged).build().await.unwrap();
        let conn = db.connect().unwrap();
        assert!(initialize_schema(&conn).await.is_err());
        assert_eq!(std::fs::read(&damaged).unwrap(), vec![0x5a_u8; 8192]);
    }

    #[tokio::test]
    async fn an_app_can_tell_that_opening_a_database_will_upgrade_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());

        // Nothing there, and asking does not create it.
        assert_eq!(schema_state(&config).await.unwrap(), SchemaState::Absent);
        assert!(!path.exists());
        assert_eq!(
            schema_state(&PersistenceConfig::in_memory()).await.unwrap(),
            SchemaState::Absent
        );

        {
            let (_db, _conn) = connect(&config).await.unwrap();
        }
        assert_eq!(schema_state(&config).await.unwrap(), SchemaState::Current);

        // As the build before this one left it.
        let older = i64::from(SCHEMA_VERSION) - 1;
        {
            let db = open_database(&config).await.unwrap();
            let conn = db.connect().unwrap();
            conn.execute("UPDATE schema_version SET version = ?1", [older])
                .await
                .unwrap();
            conn.execute("DROP TABLE turn_notes", ()).await.unwrap();
        }
        assert_eq!(
            schema_state(&config).await.unwrap(),
            SchemaState::Behind {
                found: SCHEMA_VERSION - 1
            }
        );
        // Asking changed nothing; opening upgrades it.
        {
            let db = open_database(&config).await.unwrap();
            let conn = db.connect().unwrap();
            assert_eq!(versions(&conn).await, [older]);
        }
        let (_db, conn) = connect(&config).await.unwrap();
        assert_eq!(versions(&conn).await, [i64::from(SCHEMA_VERSION)]);
        assert!(!table_columns(&conn, "turn_notes").await.unwrap().is_empty());
        assert_eq!(schema_state(&config).await.unwrap(), SchemaState::Current);
    }

    /// The whole use: an app finds a database an older build left, copies
    /// it, and only then opens the store, which upgrades the original.
    #[tokio::test]
    async fn an_older_database_is_copied_as_it_was_before_it_is_upgraded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        let older = i64::from(SCHEMA_VERSION) - 1;
        // A connection that stays open, as another run's would, so what it
        // wrote may still be in the journal beside the file.
        let db = open_database(&config).await.unwrap();
        let held = db.connect().unwrap();
        {
            let (_db, _conn) = connect(&config).await.unwrap();
        }
        held.execute("UPDATE schema_version SET version = ?1", [older])
            .await
            .unwrap();
        held.execute("DROP TABLE turn_notes", ()).await.unwrap();
        held.execute("CREATE TABLE kept (word TEXT)", ())
            .await
            .unwrap();
        held.execute("INSERT INTO kept (word) VALUES ('still here')", ())
            .await
            .unwrap();

        let copy = dir.path().join("chats.before-upgrade.db");
        backup_database(&config, &copy).await.expect("copied");

        // The source was only read.
        assert_eq!(
            schema_state(&config).await.unwrap(),
            SchemaState::Behind {
                found: SCHEMA_VERSION - 1
            }
        );
        // The copy is one whole file with the older schema and the data.
        let copied = PersistenceConfig::new(copy.to_string_lossy());
        assert_eq!(
            schema_state(&copied).await.unwrap(),
            SchemaState::Behind {
                found: SCHEMA_VERSION - 1
            }
        );
        {
            let db = libsql::Builder::new_local(&copy).build().await.unwrap();
            let conn = db.connect().unwrap();
            assert_eq!(versions(&conn).await, [older]);
            let mut rows = conn.query("SELECT word FROM kept", ()).await.unwrap();
            let row = rows.next().await.unwrap().expect("the row came along");
            assert_eq!(row.get::<String>(0).unwrap(), "still here");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&copy).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "the copy holds whole chats");
        }

        // Opening the store upgrades the original and leaves the copy.
        drop(held);
        drop(db);
        let (_db, conn) = connect(&config).await.unwrap();
        assert_eq!(versions(&conn).await, [i64::from(SCHEMA_VERSION)]);
        assert_eq!(
            schema_state(&copied).await.unwrap(),
            SchemaState::Behind {
                found: SCHEMA_VERSION - 1
            }
        );
    }

    #[tokio::test]
    async fn a_backup_writes_over_nothing_and_leaves_nothing_behind_when_it_fails() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chats.db");
        let config = PersistenceConfig::new(path.to_string_lossy());
        {
            let (_db, _conn) = connect(&config).await.unwrap();
        }

        // A file that is there stays as it is, also an empty one.
        for already in [&b"somebody's notes"[..], &b""[..]] {
            let taken = dir.path().join("taken.db");
            std::fs::write(&taken, already).unwrap();
            let refused = backup_database(&config, &taken).await.expect_err("refused");
            assert!(
                refused.to_string().contains("already a file there"),
                "{refused}"
            );
            assert_eq!(std::fs::read(&taken).unwrap(), already);
            std::fs::remove_file(&taken).unwrap();
        }

        // Nothing to copy: no file is made for it.
        let copy = dir.path().join("copy.db");
        for nothing in [
            PersistenceConfig::in_memory(),
            PersistenceConfig::new(dir.path().join("absent.db").to_string_lossy()),
        ] {
            assert!(backup_database(&nothing, &copy).await.is_err());
            assert!(!copy.exists());
        }
        assert!(!dir.path().join("absent.db").exists());

        // A source that is not a database: the copy it started is removed.
        let damaged = dir.path().join("damaged.db");
        std::fs::write(&damaged, vec![0x5a_u8; 8192]).unwrap();
        let config = PersistenceConfig::new(damaged.to_string_lossy());
        assert!(backup_database(&config, &copy).await.is_err());
        assert!(!copy.exists());

        // A folder that is not there.
        let nowhere = dir.path().join("no-such-folder").join("copy.db");
        assert!(backup_database(&config, &nowhere).await.is_err());
    }
}
