//! The database that holds project facts, and nothing else.
//!
//! Several applications on one machine share it, and they are not updated on
//! the same day. So it is apart from every application's own chats, whose
//! tables change more often, and it states two versions: its own, and the
//! oldest that may still write to it. A change that only adds something
//! raises the first, and an older application carries on.
//!
//! Up to 0.43 facts were kept in the session database. They are copied from
//! there when the file is opened, and the rows there stay as they are, for an
//! older `acton-ai` that still uses them. What such a program writes there
//! later is brought over the next time the file is opened.

use crate::config::ActonAIConfig;
use crate::memory::error::PersistenceError;
use crate::memory::facts::{
    self, Fact, FactAction, FactError, FactEvent, FactSource, EVENT_COLUMNS,
};
use crate::memory::persistence::{self, failed, PersistenceConfig};
use crate::types::MemoryId;
use libsql::{Connection, TransactionBehavior};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The version of the tables this build sets up.
const VERSION: u32 = 1;

/// The oldest version that may write to what this build sets up. Raise it
/// only for a change that an older build would damage: it shuts every
/// application out that has not been updated.
const WRITABLE_FROM: u32 = 1;

/// What the file is called, beside the session database.
const FILE_NAME: &str = "project-memory.db";

/// How long to wait for a session database that another program has locked.
/// Short, because a person is waiting for a chat to open.
const OLDER_WAIT: Duration = Duration::from_secs(5);

const CREATE: &str = "
CREATE TABLE IF NOT EXISTS fact_store (
    only_row INTEGER PRIMARY KEY CHECK (only_row = 1),
    version INTEGER NOT NULL,
    writable_from INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    project TEXT NOT NULL,
    content TEXT NOT NULL,
    origin TEXT NOT NULL,
    app TEXT,
    session TEXT,
    turn INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT,
    updated_by TEXT,
    revision INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_project ON facts(project);

CREATE TABLE IF NOT EXISTS fact_tags (
    fact_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    PRIMARY KEY (fact_id, tag)
);

-- `seq` counts the lines in the order they were committed. The IDs sort by
-- the clock of whichever process made them.
CREATE TABLE IF NOT EXISTS fact_changes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    fact_id TEXT NOT NULL,
    project TEXT NOT NULL,
    action TEXT NOT NULL,
    content TEXT,
    tags TEXT,
    origin TEXT NOT NULL,
    app TEXT,
    session TEXT,
    turn INTEGER,
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    imported INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_fact_changes_project ON fact_changes(project, seq);
CREATE INDEX IF NOT EXISTS idx_fact_changes_fact ON fact_changes(fact_id);

-- The session databases facts were copied from, with how many lines of
-- history each had when it was last read.
CREATE TABLE IF NOT EXISTS fact_origins (
    path TEXT PRIMARY KEY,
    lines INTEGER NOT NULL
);

-- Erased here, and not yet where the fact was copied from.
CREATE TABLE IF NOT EXISTS unfinished_erases (
    fact_id TEXT NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (fact_id, path)
);
";

/// Where project facts are kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactStoreConfig {
    /// `None` keeps them in memory only.
    file: Option<PathBuf>,
    /// Session databases that may hold facts from before.
    older: Vec<PathBuf>,
}

impl FactStoreConfig {
    /// The memory that every application of this person shares.
    ///
    /// `config` is the person's own configuration, and `named_file` the file
    /// it was read from when that was chosen by name, as with `--config`.
    /// Every front end asks here and none works the place out from where its
    /// own chats are, or the applications would not share.
    ///
    /// It is `[persistence] memory_path` where that is set. Otherwise it is
    /// beside the `acton-ai` command's session database: `[persistence]
    /// db_path`, or beside the file chosen by name, or in the person's data
    /// folder. Facts that command kept in its session database are copied
    /// from there.
    ///
    /// Use it for a person's own work. A trial, a test or a scripted run
    /// takes [`at`](Self::at) or [`in_memory`](Self::in_memory).
    #[must_use]
    pub fn shared(config: &ActonAIConfig, named_file: Option<&Path>) -> Self {
        let sessions = crate::config::session_database(config, named_file);
        let sessions_file = file_of(&sessions);
        let named = config
            .persistence
            .as_ref()
            .and_then(|held| held.memory_path.as_deref());
        let file = match named {
            Some(named) => file_of(named),
            None => sessions_file
                .as_ref()
                .map(|file| file.with_file_name(FILE_NAME)),
        };
        Self {
            // With no file to keep them in there is nothing to copy to.
            older: file.as_ref().and(sessions_file).into_iter().collect(),
            file,
        }
    }

    /// Facts kept in `file`, which need not be there yet.
    #[must_use]
    pub fn at(file: impl Into<PathBuf>) -> Self {
        Self {
            file: Some(file.into()),
            older: Vec::new(),
        }
    }

    /// Facts that are gone when the store stops, for a run that should leave
    /// nothing behind.
    #[must_use]
    pub const fn in_memory() -> Self {
        Self {
            file: None,
            older: Vec::new(),
        }
    }

    /// Copies the facts in `session_database` too, if it is there and has
    /// any.
    #[must_use]
    pub fn with_facts_from(mut self, session_database: impl Into<PathBuf>) -> Self {
        self.older.push(session_database.into());
        self
    }

    /// The file the facts are kept in. `None` when they are kept in memory
    /// only.
    #[must_use]
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }
}

/// The file a database name stands for: a path, or an address such as
/// `file:/path/chat.db?mode=ro`. `None` for one that is only in memory.
fn file_of(database: &str) -> Option<PathBuf> {
    if database.contains(":memory:") || database.contains("mode=memory") {
        return None;
    }
    let path = database.strip_prefix("file:").map_or(database, |address| {
        address.split(['?', '#']).next().unwrap_or(address)
    });
    Some(PathBuf::from(path))
}

/// Opens the store's file, sets it up when it is new, and brings over what
/// the older session databases hold.
pub(super) async fn open(config: &FactStoreConfig) -> Result<Connection, FactError> {
    let place = match &config.file {
        None => PersistenceConfig::in_memory(),
        Some(file) => {
            if let Some(folder) = file
                .parent()
                .filter(|folder| !folder.as_os_str().is_empty())
            {
                crate::owner_only::create_dir_all(folder).map_err(|error| {
                    PersistenceError::database_open(file.to_string_lossy(), error.to_string())
                })?;
            }
            PersistenceConfig::new(file.to_string_lossy())
        }
    };
    let database = persistence::open_database(&place).await?;
    let conn = database
        .connect()
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    conn.busy_timeout(persistence::BUSY_WAIT)
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    set_up(&conn)
        .await
        .map_err(|error| error.in_database(&place.db_path))?;
    // Before anything is copied: what an older program forgot and then
    // erased is deleted here first and named as erased after.
    facts::overwrite_what_is_removed(&conn).await?;

    for older in &config.older {
        bring_over(&conn, older).await?;
    }
    finish_erases(&conn).await?;
    Ok(conn)
}

/// The file's version, and the oldest that may write to it. `None` for a
/// file that is not set up.
async fn versions(conn: &Connection) -> Result<Option<(u32, u32)>, PersistenceError> {
    if !has_table(conn, "fact_store").await? {
        return Ok(None);
    }
    let mut rows = conn
        .query("SELECT version, writable_from FROM fact_store", ())
        .await
        .map_err(failed("read_the_version"))?;
    let Some(row) = rows.next().await.map_err(failed("read_the_version"))? else {
        return Ok(None);
    };
    Ok(Some((
        row.get(0).map_err(facts::unreadable)?,
        row.get(1).map_err(facts::unreadable)?,
    )))
}

async fn has_table(conn: &Connection, name: &str) -> Result<bool, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [name.to_string()],
        )
        .await
        .map_err(failed("look_for_a_table"))?;
    Ok(rows
        .next()
        .await
        .map_err(failed("look_for_a_table"))?
        .is_some())
}

/// Sets the tables up, unless a build of this version or later has.
async fn set_up(conn: &Connection) -> Result<(), PersistenceError> {
    if is_ready(versions(conn).await?)? {
        return Ok(());
    }
    // The write lock first: of two applications started together, one does
    // the work and the other finds it done.
    let work = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .await
        .map_err(failed("set_up_project_memory"))?;
    if is_ready(versions(&work).await?)? {
        return Ok(());
    }
    work.execute_batch(CREATE)
        .await
        .map_err(failed("set_up_project_memory"))?;
    work.execute(
        "INSERT OR REPLACE INTO fact_store (only_row, version, writable_from) VALUES (1, ?1, ?2)",
        [VERSION, WRITABLE_FROM],
    )
    .await
    .map_err(failed("set_up_project_memory"))?;
    work.commit().await.map_err(failed("set_up_project_memory"))
}

/// Whether a file with these versions can be used as it is.
fn is_ready(versions: Option<(u32, u32)>) -> Result<bool, PersistenceError> {
    match versions {
        Some((found, writable_from)) if writable_from > VERSION => {
            Err(PersistenceError::newer_schema(found, VERSION))
        }
        Some((found, _)) => Ok(found >= VERSION),
        None => Ok(false),
    }
}

// =============================================================================
// Facts from a session database
// =============================================================================

/// Opens a session database that is there, without setting anything up in
/// it: an older program may be using it. `None` when it is not there or has
/// never held a fact.
async fn open_older(path: &Path) -> Result<Option<Connection>, PersistenceError> {
    if !path.is_file() {
        return Ok(None);
    }
    let database = libsql::Builder::new_local(path)
        .flags(libsql::OpenFlags::SQLITE_OPEN_READ_WRITE)
        .build()
        .await
        .map_err(|e| PersistenceError::database_open(path.to_string_lossy(), e.to_string()))?;
    let conn = database
        .connect()
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    conn.busy_timeout(OLDER_WAIT)
        .map_err(|e| PersistenceError::connection_error(e.to_string()))?;
    Ok(has_table(&conn, "memory_changes").await?.then_some(conn))
}

/// Brings over what `older` holds that is not here yet.
///
/// A first copy that fails is an error: a chat that opened without it would
/// look as if everything saved was lost. Later ones only add what an older
/// program wrote meanwhile, so a failure there is logged, and the next start
/// tries again.
async fn bring_over(conn: &Connection, older: &Path) -> Result<(), PersistenceError> {
    let name = older.to_string_lossy().into_owned();
    let known = lines_known(conn, &name).await?;
    match copy_from(conn, older, &name, known).await {
        Err(error) if known.is_some() => {
            tracing::warn!(
                database = %name,
                %error,
                "project facts an older acton-ai may have saved were not looked for",
            );
            Ok(())
        }
        Err(error) if !error.is_busy() => Err(PersistenceError::query_failed(
            format!("copy project facts from {name}"),
            error.to_string(),
        )),
        result => result,
    }
}

/// How many lines of history `older` had when it was last read. `None` when
/// it never was.
async fn lines_known(conn: &Connection, older: &str) -> Result<Option<i64>, PersistenceError> {
    let mut rows = conn
        .query(
            "SELECT lines FROM fact_origins WHERE path = ?1",
            [older.to_string()],
        )
        .await
        .map_err(failed("find_older_facts"))?;
    let row = rows.next().await.map_err(failed("find_older_facts"))?;
    row.map(|row| row.get(0).map_err(facts::unreadable))
        .transpose()
}

async fn copy_from(
    conn: &Connection,
    older: &Path,
    name: &str,
    known: Option<i64>,
) -> Result<(), PersistenceError> {
    let Some(from) = open_older(older).await? else {
        return Ok(());
    };
    // One view of the session database throughout: its facts and their
    // history belong together.
    let from = from
        .transaction_with_behavior(TransactionBehavior::Deferred)
        .await
        .map_err(failed("read_older_facts"))?;
    let lines = count_lines(&from).await?;
    // Lines are only ever added, so the same number is the same history.
    if known == Some(lines) {
        return Ok(());
    }

    let work = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .await
        .map_err(failed("copy_older_facts"))?;
    // Another application may have done this while we waited.
    let known = lines_known(&work, name).await?;
    if known == Some(lines) {
        return Ok(());
    }
    if known.is_none() {
        for fact in older_facts(&from).await? {
            facts::insert_fact(&work, &fact).await?;
        }
    }
    for event in older_events(&from).await? {
        if knows_line(&work, &event).await? {
            continue;
        }
        if known.is_some() {
            follow(&work, &event).await?;
        }
        facts::insert_event(&work, &event, true).await?;
    }
    work.execute(
        "INSERT OR REPLACE INTO fact_origins (path, lines) VALUES (?1, ?2)",
        libsql::params![name.to_string(), lines],
    )
    .await
    .map_err(failed("copy_older_facts"))?;
    work.commit().await.map_err(failed("copy_older_facts"))?;
    tracing::info!(database = %name, lines, "project facts were copied from the session database");
    Ok(())
}

async fn count_lines(from: &Connection) -> Result<i64, PersistenceError> {
    let mut rows = from
        .query("SELECT COUNT(*) FROM memory_changes", ())
        .await
        .map_err(failed("read_older_facts"))?;
    match rows.next().await.map_err(failed("read_older_facts"))? {
        Some(row) => row.get(0).map_err(facts::unreadable),
        None => Ok(0),
    }
}

async fn older_facts(from: &Connection) -> Result<Vec<Fact>, PersistenceError> {
    let mut rows = from
        .query(
            // An agent's own memories are in the same table and have no
            // project. They stay where they are.
            "SELECT id, project, content, origin, session, turn, created_at, updated_at,
                    updated_by, revision, NULL
             FROM memories WHERE project IS NOT NULL ORDER BY rowid",
            (),
        )
        .await
        .map_err(failed("read_older_facts"))?;
    let mut found = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("read_older_facts"))? {
        let id: String = row.get(0).map_err(facts::unreadable)?;
        let mut tag_rows = from
            .query(
                "SELECT tag FROM memory_tags WHERE memory_id = ?1 ORDER BY tag",
                [id],
            )
            .await
            .map_err(failed("read_older_facts"))?;
        let mut tags = Vec::new();
        while let Some(tag) = tag_rows.next().await.map_err(failed("read_older_facts"))? {
            tags.push(tag.get(0).map_err(facts::unreadable)?);
        }
        found.push(facts::parse_fact(&row, tags)?);
    }
    Ok(found)
}

async fn older_events(from: &Connection) -> Result<Vec<FactEvent>, PersistenceError> {
    let mut rows = from
        .query(
            &format!(
                "SELECT id, memory_id, {EVENT_COLUMNS}, NULL FROM memory_changes ORDER BY rowid"
            ),
            (),
        )
        .await
        .map_err(failed("read_older_facts"))?;
    let mut events = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("read_older_facts"))? {
        events.push(facts::parse_event(&row)?);
    }
    Ok(events)
}

async fn knows_line(conn: &Connection, event: &FactEvent) -> Result<bool, PersistenceError> {
    exists(
        conn,
        "SELECT 1 FROM fact_changes WHERE id = ?1",
        &event.id.to_string(),
    )
    .await
}

async fn exists(conn: &Connection, query: &str, id: &str) -> Result<bool, PersistenceError> {
    let mut rows = conn
        .query(query, [id.to_string()])
        .await
        .map_err(failed("copy_older_facts"))?;
    Ok(rows
        .next()
        .await
        .map_err(failed("copy_older_facts"))?
        .is_some())
}

/// Does here what an older program did in the session database since the
/// facts were copied.
///
/// A fact that was changed or forgotten here in the meantime keeps what it
/// says here. The line is kept in the history all the same, so nothing that
/// was written there is lost from view. An erase is always followed: what it
/// removes was not to be kept anywhere.
async fn follow(conn: &Connection, event: &FactEvent) -> Result<(), PersistenceError> {
    let id = event.fact.to_string();
    if event.action == FactAction::Erased {
        facts::delete_fact(conn, &id).await?;
        conn.execute(
            "UPDATE fact_changes SET content = NULL, tags = NULL WHERE fact_id = ?1",
            [id],
        )
        .await
        .map_err(failed("copy_older_facts"))?;
        // Another session database may have a copy too.
        return note_unfinished_erase(conn, &event.fact).await;
    }
    let changed_here = "SELECT 1 FROM fact_changes WHERE fact_id = ?1 AND imported = 0";
    if exists(conn, changed_here, &id).await? {
        return Ok(());
    }
    // A line whose text was erased since has nothing to bring.
    let content = event.content.as_ref();
    match (event.action, content) {
        (FactAction::Saved, Some(content)) => {
            let held = facts::list_facts(conn, &event.project).await?;
            if held
                .iter()
                .any(|fact| facts::same_text(&fact.content, content))
            {
                return Ok(());
            }
            let fact = Fact {
                id: event.fact.clone(),
                project: event.project.clone(),
                content: content.clone(),
                tags: event.tags.clone(),
                source: FactSource {
                    origin: event.by,
                    app: None,
                    session: event.session.clone(),
                    turn: event.turn,
                },
                created_at: event.at.clone(),
                updated_at: None,
                updated_by: None,
                revision: event.revision,
            };
            facts::insert_fact(conn, &fact).await
        }
        (FactAction::Updated, Some(content)) => {
            let held = facts::list_facts(conn, &event.project).await?;
            let Some(fact) = held.into_iter().find(|fact| fact.id == event.fact) else {
                return Ok(());
            };
            let fact = Fact {
                content: content.clone(),
                tags: event.tags.clone(),
                updated_at: Some(event.at.clone()),
                updated_by: Some(event.by),
                revision: event.revision,
                ..fact
            };
            facts::overwrite_fact(conn, &fact).await
        }
        (FactAction::Forgotten, _) => facts::delete_fact(conn, &id).await,
        _ => Ok(()),
    }
}

// =============================================================================
// Erasing where a fact was copied from
// =============================================================================

/// Notes that the text of a fact is still to be erased from every session
/// database facts were copied from.
pub(super) async fn note_unfinished_erase(
    conn: &Connection,
    fact: &MemoryId,
) -> Result<(), PersistenceError> {
    conn.execute(
        "INSERT OR IGNORE INTO unfinished_erases (fact_id, path)
         SELECT ?1, path FROM fact_origins",
        [fact.to_string()],
    )
    .await
    .map_err(failed("erase_fact_history"))?;
    Ok(())
}

/// Erases what is still to be erased from session databases, and gives those
/// that could not be reached. They are tried again when the file is next
/// opened.
pub(super) async fn finish_erases(conn: &Connection) -> Result<Vec<PathBuf>, PersistenceError> {
    let mut rows = conn
        .query("SELECT fact_id, path FROM unfinished_erases", ())
        .await
        .map_err(failed("finish_an_erase"))?;
    let mut due: Vec<(String, String)> = Vec::new();
    while let Some(row) = rows.next().await.map_err(failed("finish_an_erase"))? {
        due.push((
            row.get(0).map_err(facts::unreadable)?,
            row.get(1).map_err(facts::unreadable)?,
        ));
    }

    let mut left = Vec::new();
    for (fact, path) in due {
        let Some(erased) = erased_line(conn, &fact).await? else {
            continue;
        };
        match erase_from(Path::new(&path), &fact, &erased).await {
            Ok(()) => {
                conn.execute(
                    "DELETE FROM unfinished_erases WHERE fact_id = ?1 AND path = ?2",
                    [fact, path],
                )
                .await
                .map_err(failed("finish_an_erase"))?;
            }
            Err(error) => {
                tracing::warn!(database = %path, %error, "an erased fact is still in a copy");
                let path = PathBuf::from(path);
                if !left.contains(&path) {
                    left.push(path);
                }
            }
        }
    }
    Ok(left)
}

/// The line of history that says a fact was erased.
async fn erased_line(conn: &Connection, fact: &str) -> Result<Option<FactEvent>, PersistenceError> {
    let mut rows = conn
        .query(
            &format!(
                "SELECT id, fact_id, {EVENT_COLUMNS}, app FROM fact_changes
                 WHERE fact_id = ?1 AND action = ?2 ORDER BY seq DESC LIMIT 1"
            ),
            [fact.to_string(), FactAction::Erased.as_str().to_string()],
        )
        .await
        .map_err(failed("finish_an_erase"))?;
    let row = rows.next().await.map_err(failed("finish_an_erase"))?;
    row.map(|row| facts::parse_event(&row)).transpose()
}

/// Takes a fact's text out of a session database, as that database's own
/// `forget --erase` would: the fact goes, its lines of history lose their
/// text, and one more says that they did. That line is the one `erased`
/// has here, so it is known when the database is next read.
async fn erase_from(path: &Path, fact: &str, erased: &FactEvent) -> Result<(), PersistenceError> {
    // One that is gone holds nothing to erase.
    let Some(older) = open_older(path).await? else {
        return Ok(());
    };
    facts::overwrite_what_is_removed(&older).await?;
    let work = older
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .await
        .map_err(failed("finish_an_erase"))?;
    for statement in [
        "DELETE FROM memory_tags WHERE memory_id = ?1",
        "DELETE FROM memories WHERE id = ?1",
        "UPDATE memory_changes SET content = NULL, tags = NULL WHERE memory_id = ?1",
    ] {
        work.execute(statement, [fact.to_string()])
            .await
            .map_err(failed("finish_an_erase"))?;
    }
    // Only where the fact had lines: one saved after the copy has none.
    work.execute(
        "INSERT OR IGNORE INTO memory_changes
             (id, memory_id, project, action, origin, revision, created_at)
         SELECT ?2, ?1, ?3, ?4, ?5, ?6, ?7
         WHERE EXISTS (SELECT 1 FROM memory_changes WHERE memory_id = ?1)",
        libsql::params![
            fact.to_string(),
            erased.id.to_string(),
            erased.project.clone(),
            erased.action.as_str(),
            erased.by.as_str(),
            i64::from(erased.revision),
            erased.at.clone(),
        ],
    )
    .await
    .map_err(failed("finish_an_erase"))?;
    work.commit().await.map_err(failed("finish_an_erase"))?;
    facts::empty_the_log(&older).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::facts::{FactAuthor, FactChange, FactOrigin, NewFact};
    use crate::prelude::EventTime;
    use crate::types::MemoryChangeId;

    const PROJECT: &str = "/work/api";

    /// A session database with facts in it, written to as 0.43 does.
    struct Older {
        path: PathBuf,
        conn: Connection,
    }

    impl Older {
        async fn in_folder(folder: &Path) -> Self {
            let path = folder.join("acton-ai.db");
            let place = PersistenceConfig::new(path.to_string_lossy());
            let (_, conn) = persistence::connect(&place).await.unwrap();
            facts::overwrite_what_is_removed(&conn).await.unwrap();
            Self { path, conn }
        }

        async fn run(&self, statement: &str, values: &[&str]) {
            let values = libsql::params_from_iter(values.iter().map(ToString::to_string));
            self.conn.execute(statement, values).await.unwrap();
        }

        async fn line(&self, id: &MemoryId, action: &str, content: Option<&str>, revision: &str) {
            self.run(
                "INSERT INTO memory_changes (id, memory_id, project, action, content, tags,
                     origin, session, turn, revision, created_at)
                 VALUES (?1, ?2, '/work/api', ?3, NULLIF(?4, ''), '[\"old\"]',
                     'model', 'api', 2, ?5, '2026-12-25 21:00:00')",
                &[
                    &MemoryChangeId::new().to_string(),
                    &id.to_string(),
                    action,
                    content.unwrap_or_default(),
                    revision,
                ],
            )
            .await;
        }

        async fn save(&self, content: &str) -> MemoryId {
            let id = MemoryId::new();
            self.run(
                "INSERT INTO memories (id, agent_id, content, project, origin, session, turn,
                     created_at, revision)
                 VALUES (?1, '', ?2, '/work/api', 'model', 'api', 2, '2026-12-25 21:00:00', 1)",
                &[&id.to_string(), content],
            )
            .await;
            self.run(
                "INSERT INTO memory_tags (memory_id, tag) VALUES (?1, 'old')",
                &[&id.to_string()],
            )
            .await;
            self.line(&id, "saved", Some(content), "1").await;
            id
        }

        async fn update(&self, id: &MemoryId, content: &str) {
            self.run(
                "UPDATE memories SET content = ?2, revision = 2 WHERE id = ?1",
                &[&id.to_string(), content],
            )
            .await;
            self.line(id, "updated", Some(content), "2").await;
        }

        async fn forget(&self, id: &MemoryId, said: &str) {
            self.run("DELETE FROM memories WHERE id = ?1", &[&id.to_string()])
                .await;
            self.line(id, "forgotten", Some(said), "1").await;
        }

        async fn erase(&self, id: &MemoryId) {
            self.run(
                "UPDATE memory_changes SET content = NULL, tags = NULL WHERE memory_id = ?1",
                &[&id.to_string()],
            )
            .await;
            self.line(id, "erased", None, "1").await;
        }

        fn store(&self) -> FactStoreConfig {
            FactStoreConfig::at(self.path.with_file_name(FILE_NAME)).with_facts_from(&self.path)
        }
    }

    fn now() -> EventTime {
        EventTime::parse_rfc3339("2026-12-26T18:00:00Z").unwrap()
    }

    fn by_person() -> FactAuthor {
        FactAuthor::person().in_app("notes")
    }

    async fn save_here(conn: &Connection, content: &str) -> Fact {
        let new = NewFact {
            project: PROJECT.to_string(),
            content: content.to_string(),
            tags: Vec::new(),
            author: by_person(),
        };
        facts::save_fact(conn, &new, false, now())
            .await
            .unwrap()
            .fact
    }

    async fn texts(conn: &Connection) -> Vec<String> {
        let held = facts::list_facts(conn, PROJECT).await.unwrap();
        held.into_iter().map(|fact| fact.content).collect()
    }

    async fn actions(conn: &Connection) -> Vec<FactAction> {
        let events = facts::list_fact_events(conn, PROJECT).await.unwrap();
        events.into_iter().map(|event| event.action).collect()
    }

    /// Whether `text` can be read anywhere in the file or beside it.
    fn holds(file: &Path, text: &str) -> bool {
        ["", "-wal", "-journal"].iter().any(|end| {
            let mut name = file.as_os_str().to_os_string();
            name.push(end);
            let bytes = std::fs::read(name).unwrap_or_default();
            bytes.windows(text.len()).any(|at| at == text.as_bytes())
        })
    }

    #[tokio::test]
    async fn facts_in_a_session_database_come_over_with_their_history() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        let tests = older.save("Tests need cargo test").await;
        older.update(&tests, "Tests need nextest").await;
        let gone = older.save("Deploys go out on Fridays").await;
        older.forget(&gone, "Deploys go out on Fridays").await;
        // What an agent of someone's own keeps there has no project.
        older
            .run(
                "INSERT INTO memories (id, agent_id, content) VALUES (?1, 'a', 'my own')",
                &[&MemoryId::new().to_string()],
            )
            .await;

        let conn = open(&older.store()).await.expect("the store opens");

        let held = facts::list_facts(&conn, PROJECT).await.unwrap();
        assert_eq!(held.len(), 1, "{held:?}");
        assert_eq!(held[0].id, tests);
        assert_eq!(held[0].content, "Tests need nextest");
        assert_eq!(held[0].tags, ["old"]);
        assert_eq!(held[0].revision, 2);
        assert_eq!(held[0].source.origin, FactOrigin::Model);
        assert_eq!(held[0].source.session.as_deref(), Some("api"));
        assert_eq!(held[0].source.turn, Some(2));
        assert_eq!(held[0].created_at, "2026-12-25 21:00:00");
        assert_eq!(
            actions(&conn).await,
            [
                FactAction::Saved,
                FactAction::Updated,
                FactAction::Saved,
                FactAction::Forgotten
            ]
        );
        assert_eq!(facts::list_fact_projects(&conn).await.unwrap().len(), 1);
        // The older program still has all of its own.
        assert_eq!(older_facts(&older.conn).await.unwrap().len(), 1);
        assert_eq!(count_lines(&older.conn).await.unwrap(), 4);
        // Opened again, there is nothing more to bring.
        let again = open(&older.store()).await.unwrap();
        assert_eq!(texts(&again).await, ["Tests need nextest"]);
        assert_eq!(actions(&again).await.len(), 4);
    }

    #[tokio::test]
    async fn what_an_older_program_does_after_the_copy_is_followed() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        let one = older.save("One").await;
        let two = older.save("Two").await;
        let three = older.save("Three").await;
        let conn = open(&older.store()).await.unwrap();
        // One of them reads otherwise here by the time it changes there.
        let change = FactChange {
            content: Some("Three, said here".to_string()),
            tags: None,
        };
        let author = by_person();
        facts::update_fact(
            &conn,
            PROJECT,
            &three.to_string(),
            &change,
            None,
            &author,
            now(),
        )
        .await
        .unwrap();
        save_here(&conn, "Four").await;

        older.update(&one, "One, changed").await;
        older.forget(&two, "Two").await;
        older.update(&three, "Three, said there").await;
        older.save("four").await;
        older.save("Five").await;
        let conn = open(&older.store()).await.unwrap();

        assert_eq!(
            texts(&conn).await,
            ["One, changed", "Three, said here", "Four", "Five"]
        );
        // Every line that was written on either side is in the history.
        let events = facts::list_fact_events(&conn, PROJECT).await.unwrap();
        assert_eq!(events.len(), 3 + 2 + 5);
        assert!(events
            .iter()
            .any(|event| event.content.as_deref() == Some("Three, said there")));
    }

    #[tokio::test]
    async fn text_erased_by_an_older_program_is_erased_here() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        let secret = older.save("The token is hunter2").await;
        older.save("Tests need nextest").await;
        let store = older.store();
        let file = store.file().unwrap().to_path_buf();
        drop(open(&store).await.unwrap());
        assert!(holds(&file, "hunter2"), "the test looks at the right file");

        older.forget(&secret, "The token is hunter2").await;
        older.erase(&secret).await;
        let conn = open(&store).await.unwrap();

        assert_eq!(texts(&conn).await, ["Tests need nextest"]);
        drop(conn);
        assert!(!holds(&file, "hunter2"));
    }

    #[tokio::test]
    async fn text_erased_here_is_erased_where_it_was_copied_from() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        let secret = older.save("The token is hunter2").await.to_string();
        older.save("Tests need nextest").await;
        let store = older.store();
        let conn = open(&store).await.unwrap();
        let author = by_person();
        facts::forget_fact(&conn, PROJECT, &secret, None, &author, now())
            .await
            .unwrap();
        // An older program is in the middle of writing, for longer than the
        // store waits.
        let writing = older
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .await
            .unwrap();
        facts::erase_fact_history(&conn, PROJECT, &secret, &author, now())
            .await
            .unwrap();
        assert_eq!(
            finish_erases(&conn).await.unwrap(),
            std::slice::from_ref(&older.path)
        );
        assert!(!holds(store.file().unwrap(), "hunter2"));
        assert!(holds(&older.path, "hunter2"), "the old copy is still there");
        writing.rollback().await.unwrap();
        drop(conn);

        // Finished at the next start, and not brought back by it.
        let conn = open(&store).await.unwrap();
        assert!(!holds(&older.path, "hunter2"));
        assert_eq!(texts(&conn).await, ["Tests need nextest"]);
        assert!(finish_erases(&conn).await.unwrap().is_empty());
        let left = older_facts(&older.conn).await.unwrap();
        assert_eq!(left.len(), 1, "the other fact stays: {left:?}");
        // The older program's own history says that it was erased.
        let there = older_events(&older.conn).await.unwrap();
        assert_eq!(there.last().unwrap().action, FactAction::Erased);
        let lines = actions(&open(&store).await.unwrap()).await;
        assert_eq!(
            lines.iter().filter(|a| **a == FactAction::Erased).count(),
            1,
            "{lines:?}"
        );
    }

    #[tokio::test]
    async fn a_copy_that_fails_part_way_leaves_nothing_and_is_made_again() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        older.save("One").await;
        older.save("Two").await;
        let lines = "UPDATE memory_changes SET action = ?1 WHERE content = 'Two'";
        older.run(lines, &["unheard-of"]).await;

        let error = open(&older.store())
            .await
            .expect_err("a line is unreadable");

        assert!(error.to_string().contains("acton-ai.db"), "{error}");
        let alone = FactStoreConfig::at(older.store().file().unwrap());
        let conn = open(&alone).await.unwrap();
        assert!(texts(&conn).await.is_empty());
        assert!(actions(&conn).await.is_empty());

        older.run(lines, &["saved"]).await;
        let conn = open(&older.store()).await.unwrap();
        assert_eq!(texts(&conn).await, ["One", "Two"]);

        // Once they are here, a session database that cannot be read keeps
        // nobody from the facts.
        older.save("Three").await;
        older
            .run("UPDATE memory_changes SET action = ?1", &["unheard-of"])
            .await;
        let conn = open(&older.store()).await.expect("the store opens");
        assert_eq!(texts(&conn).await, ["One", "Two"]);
    }

    #[tokio::test]
    async fn a_store_opened_twice_at_once_copies_the_facts_once() {
        let dir = tempfile::tempdir().unwrap();
        let older = Older::in_folder(dir.path()).await;
        for n in 0..20 {
            older.save(&format!("Fact {n}")).await;
        }
        let store = older.store();

        let opened = futures::future::join_all((0..6).map(|_| open(&store))).await;

        for conn in opened {
            let conn = conn.expect("every one of them opens");
            assert_eq!(texts(&conn).await.len(), 20);
            assert_eq!(actions(&conn).await.len(), 20);
        }
    }

    #[tokio::test]
    async fn a_newer_version_shuts_this_one_out_only_when_it_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let store = FactStoreConfig::at(dir.path().join("facts/project-memory.db"));
        let conn = open(&store).await.unwrap();
        save_here(&conn, "Tests need nextest").await;

        // A later version that only added something.
        conn.execute_batch(
            "ALTER TABLE facts ADD COLUMN weight REAL;
             UPDATE fact_store SET version = 7;",
        )
        .await
        .unwrap();
        let again = open(&store).await.expect("it carries on");
        save_here(&again, "CI runs on Linux").await;
        assert_eq!(texts(&again).await.len(), 2);
        assert_eq!(versions(&again).await.unwrap(), Some((7, 1)));

        // One whose tables this version would damage.
        conn.execute("UPDATE fact_store SET writable_from = 7", ())
            .await
            .unwrap();
        let refused = open(&store).await.expect_err("it is shut out");
        assert!(refused.to_string().contains('7'), "{refused}");
    }

    #[test]
    fn every_application_finds_the_same_place() {
        let config = |db: Option<&str>, memory: Option<&str>| {
            let held = crate::config::PersistenceFileConfig {
                db_path: db.map(str::to_string),
                memory_path: memory.map(str::to_string),
            };
            ActonAIConfig {
                persistence: Some(held),
                ..ActonAIConfig::default()
            }
        };
        let place = |config: &ActonAIConfig, named: Option<&str>| {
            let store = FactStoreConfig::shared(config, named.map(Path::new));
            (store.file, store.older)
        };
        let at = |path: &str| Some(PathBuf::from(path));

        // Beside the command line's session database, wherever that is.
        assert_eq!(
            place(&config(Some("/d/chat.db"), None), None),
            (at("/d/project-memory.db"), vec!["/d/chat.db".into()])
        );
        assert_eq!(
            place(&config(None, None), Some("/c/acton-ai.toml")),
            (at("/c/project-memory.db"), vec!["/c/acton-ai.db".into()])
        );
        let (file, _) = place(&ActonAIConfig::default(), None);
        assert_eq!(file.unwrap().file_name().unwrap(), FILE_NAME);
        // Where the setting says, with what the session database had.
        assert_eq!(
            place(&config(Some("/d/chat.db"), Some("/m/facts.db")), None),
            (at("/m/facts.db"), vec!["/d/chat.db".into()])
        );
        // An address, and one that leaves nothing behind.
        assert_eq!(
            place(&config(Some("file:/d/chat.db?mode=rwc"), None), None),
            (at("/d/project-memory.db"), vec!["/d/chat.db".into()])
        );
        assert_eq!(
            place(&config(Some(":memory:"), None), None),
            (None, Vec::new())
        );
    }
}
