//! The spend journal: the file a budget's ledger is kept in.
//!
//! # Why an actor
//!
//! The file has one writer. The [`CostAccountant`](super::CostAccountant)
//! decides what was spent and tells this actor; this actor owns the database
//! connection and does the writing.
//!
//! # How the two actors talk
//!
//! The accountant sends a [`WriteBatch`] and this actor answers each one
//! with a [`BatchWritten`], which names the holds now on disk and any write
//! that failed. A failed write is how the accountant learns the file can no
//! longer be trusted.
//!
//! The accountant has at most one batch outstanding. What it decides while
//! that batch is being written waits in its own queue and goes out as the
//! next batch when the answer arrives. So this actor's mailbox never holds
//! more than one message, a send to it never waits for room, and the
//! accountant is never stuck behind the file: the two cannot end up each
//! waiting for space in the other's mailbox, however many requests arrive at
//! once. It also means a burst of requests is written with one disk flush
//! per batch instead of one per request.
//!
//! Batches are handled one at a time with `mutate_on`, so rows reach the
//! file in the order the accountant decided them.
//!
//! # What the file holds
//!
//! One row per model request: its key, provider, model, tokens, and what it
//! cost at the rates in force when it was recorded. Rows are only ever
//! added. The key is unique, so a request written twice is stored once.
//!
//! It also holds one row per open hold: money set aside for a request that
//! has been sent and has not reported back. Storing a request's cost removes
//! its hold in the same transaction. A hold still in the file when it is
//! opened was left by a process that died, and is turned into a cost of its
//! full amount there and then.

use crate::accounting::ledger::{SpendHold, SpendRecord};
use crate::error::ActonAIError;
use acton_reactive::prelude::*;
use libsql::{Connection, Database};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The layout this build writes. Stored in the file as `user_version`.
///
/// Layout 2 added the token columns: `spend.charged_tokens` and
/// `holds.bound_tokens`. A layout 1 file gains them when it is opened.
const SCHEMA_VERSION: i64 = 2;

/// The most writes sent to the journal as one message.
///
/// A batch is one transaction, so this bounds how long a commit takes and
/// how long the requests waiting on its holds wait.
pub(crate) const BATCH_LIMIT: usize = 256;

/// One thing for the journal to do.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JournalWrite {
    /// Store a cost, which also removes its hold.
    Append(SpendRecord),
    /// Store a hold. The request it covers waits until this is on disk.
    Hold(SpendHold),
    /// Remove a hold that cost nothing.
    Drop(String),
}

impl JournalWrite {
    /// The key of the request this write is about.
    pub(crate) fn key(&self) -> &str {
        match self {
            Self::Append(record) => &record.key,
            Self::Hold(hold) => &hold.key,
            Self::Drop(key) => key,
        }
    }
}

/// Asks the journal to carry out some writes, in order, and to answer with
/// one [`BatchWritten`] when it has.
///
/// The accountant sends one of these at a time and sends the next only when
/// the answer to the last has arrived. See the module docs for why.
#[acton_message]
pub(crate) struct WriteBatch {
    /// The writes, oldest first.
    pub(crate) writes: Vec<JournalWrite>,
}

/// The journal's answer to one [`WriteBatch`].
#[acton_message]
pub(crate) struct BatchWritten {
    /// The keys of the holds that are now on disk.
    pub(crate) holds_stored: Vec<String>,
    /// The writes that could not be made, as key and what the database said.
    pub(crate) failed: Vec<(String, String)>,
}

/// An open journal and everything it held when it was opened.
pub(crate) struct OpenJournal {
    /// Held for as long as this process uses the file.
    lock: std::fs::File,
    database: Database,
    connection: Connection,
    path: PathBuf,
    /// Every stored record, oldest first.
    pub(crate) records: Vec<SpendRecord>,
    /// The provider entry that further models belong to, by the model's
    /// provider name: every one this file was ever told of, so that what a
    /// model spent goes on counting once it is out of the configuration.
    pub(crate) services: BTreeMap<String, String>,
}

impl OpenJournal {
    /// Stores which entry each provider of `services` belongs to, over what
    /// the file said of the same name before.
    ///
    /// They are kept in a table of their own, made when there is first
    /// something to put in it. The file's layout stays 2, which an acton-ai
    /// that knows nothing of the table reads and writes as before.
    pub(crate) async fn remember(
        &mut self,
        services: &BTreeMap<String, String>,
    ) -> Result<(), ActonAIError> {
        if services
            .iter()
            .all(|(name, service)| self.services.get(name) == Some(service))
        {
            return Ok(());
        }
        store_services(&self.connection, services)
            .await
            .map_err(|error| {
                ActonAIError::configuration(
                    "budget.ledger",
                    format!(
                        "the spend ledger at {} could not be prepared: {error}",
                        self.path.display()
                    ),
                )
            })?;
        self.services.extend(services.clone());
        Ok(())
    }
}

#[cfg(test)]
impl OpenJournal {
    /// Removes the table, so every later write fails.
    pub(crate) async fn break_for_test(&self) {
        self.connection
            .execute("DROP TABLE spend", ())
            .await
            .expect("the table can be dropped");
        self.connection
            .execute("DROP TABLE holds", ())
            .await
            .expect("the table can be dropped");
    }
}

/// Tells the journal which provider entry a further model belongs to: the
/// model's provider name, and the entry's.
#[acton_message]
pub(crate) struct RememberService(pub(crate) String, pub(crate) String);

/// State owned by the journal actor.
#[acton_actor]
pub(crate) struct SpendJournal {
    /// The claim on the file. Dropping it lets another process open it.
    lock: Option<std::fs::File>,
    /// Kept so the connection outlives nothing it depends on.
    database: Option<Database>,
    connection: Option<Connection>,
    path: PathBuf,
}

impl SpendJournal {
    /// Opens the file at `path`, creating it when absent, and reads back
    /// every record.
    ///
    /// Run during launch, before any actor exists, so a file that cannot be
    /// opened or read fails the launch instead of a later request.
    pub(crate) async fn open(path: &Path) -> Result<OpenJournal, ActonAIError> {
        let failed = |what: &str, error: &dyn std::fmt::Display| {
            ActonAIError::configuration(
                "budget.ledger",
                format!("the spend ledger at {} {what}: {error}", path.display()),
            )
        };

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            crate::owner_only::create_dir_all(parent)
                .map_err(|error| failed("has no directory and one could not be made", &error))?;
        }

        // One process at a time. A second one would not see this one's
        // spending, and would take this one's open holds for abandoned ones.
        let lock = claim(path).map_err(|error| failed("cannot be used", &error))?;

        // The ledger says what was spent and on which model. SQLite would
        // create it with the umask's mode, so a missing one is made empty
        // and private first. One that exists is never opened here: closing
        // a descriptor of it would drop SQLite's own locks on it.
        if let Err(error) = crate::owner_only::file(path) {
            tracing::warn!(
                path = %path.display(),
                %error,
                "could not make the spend ledger readable by its owner only",
            );
        }

        let database = libsql::Builder::new_local(path)
            .build()
            .await
            .map_err(|error| failed("could not be opened", &error))?;
        let connection = database
            .connect()
            .map_err(|error| failed("could not be opened", &error))?;

        let version = read_version(&connection)
            .await
            .map_err(|error| failed("could not be read", &error))?;
        if version > SCHEMA_VERSION {
            return Err(failed(
                "cannot be used",
                &format!(
                    "it was written by a newer version (layout {version}, this build reads \
                     {SCHEMA_VERSION})"
                ),
            ));
        }

        initialize(&connection, version)
            .await
            .map_err(|error| failed("could not be prepared", &error))?;
        let settled = settle_abandoned_holds(&connection)
            .await
            .map_err(|error| failed("could not be prepared", &error))?;
        if settled > 0 {
            tracing::warn!(
                ledger = %path.display(),
                holds = settled,
                "holds left by a process that died were counted at their full amount"
            );
        }
        let records = read_all(&connection)
            .await
            .map_err(|error| failed("could not be read", &error))?;
        let services = read_services(&connection)
            .await
            .map_err(|error| failed("could not be read", &error))?;

        Ok(OpenJournal {
            lock,
            database,
            connection,
            path: path.to_path_buf(),
            records,
            services,
        })
    }

    /// Starts the actor that writes to an open journal.
    pub(crate) async fn spawn(runtime: &mut ActorRuntime, journal: OpenJournal) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<SpendJournal>("spend_journal".to_string());
        builder.model.lock = Some(journal.lock);
        builder.model.database = Some(journal.database);
        builder.model.connection = Some(journal.connection);
        builder.model.path = journal.path;

        // One batch at a time, in arrival order, and exactly one answer per
        // batch: the accountant sends its next batch when it has that answer.
        builder.mutate_on::<WriteBatch>(|actor, envelope| {
            let reply = envelope.reply_envelope();
            let writes = envelope.message().writes.clone();
            let connection = actor.model.connection.clone();
            let path = actor.model.path.clone();
            Reply::pending(async move {
                let failed = match connection {
                    Some(connection) => write_batch(&connection, &writes).await,
                    None => writes
                        .iter()
                        .map(|write| {
                            (
                                write.key().to_owned(),
                                "the journal has no open connection".to_owned(),
                            )
                        })
                        .collect(),
                };
                for (key, reason) in &failed {
                    tracing::error!(
                        ledger = %path.display(),
                        %key,
                        %reason,
                        "a spend record or a hold could not be written"
                    );
                }
                let holds_stored = writes
                    .iter()
                    .filter_map(|write| match write {
                        JournalWrite::Hold(hold) => Some(hold.key.clone()),
                        _ => None,
                    })
                    .filter(|key| !failed.iter().any(|(lost, _)| lost == key))
                    .collect();
                reply
                    .send(BatchWritten {
                        holds_stored,
                        failed,
                    })
                    .await;
            })
        });

        // In order with the batches: it is in the file before the first
        // record of the model it names.
        builder.mutate_on::<RememberService>(|actor, envelope| {
            let RememberService(name, service) = envelope.message().clone();
            let connection = actor.model.connection.clone();
            let path = actor.model.path.clone();
            Reply::pending(async move {
                let Some(connection) = connection else {
                    return;
                };
                let services = BTreeMap::from([(name, service)]);
                if let Err(error) = store_services(&connection, &services).await {
                    tracing::error!(
                        ledger = %path.display(),
                        %error,
                        "the file does not know whose a model is, so a cap on its provider will \
                         not count it once it is out of the configuration"
                    );
                }
            })
        });

        builder.start().await
    }
}

/// Claims the ledger for this process by locking a file beside it.
///
/// The lock is advisory and is released when the returned file is dropped
/// or the process ends, however it ends.
fn claim(path: &Path) -> Result<std::fs::File, String> {
    // The lock belongs to the file, not to the name it was reached by, so a
    // symbolic link to a ledger shares the lock of the ledger itself.
    let mut name = resolved(path).into_os_string();
    name.push(".lock");
    let lock_path = PathBuf::from(name);
    let file = crate::owner_only::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .map_err(|error| {
            format!(
                "its lock file {} could not be opened: {error}",
                lock_path.display()
            )
        })?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => Err(
            "another process is using it. A ledger file belongs to one process at a time; \
             give each process its own file, or stop the other one"
                .to_owned(),
        ),
        Err(std::fs::TryLockError::Error(error)) => Err(format!(
            "its lock file {} could not be locked: {error}",
            lock_path.display()
        )),
    }
}

/// The path with symbolic links followed, as far as that can be told.
///
/// The file may not exist yet, in which case its directory is resolved and
/// the file name kept. A path that cannot be resolved at all is used as
/// given: the open that follows reports what is wrong with it.
fn resolved(path: &Path) -> PathBuf {
    if let Ok(real) = path.canonicalize() {
        return real;
    }
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    match (parent.canonicalize(), path.file_name()) {
        (Ok(parent), Some(name)) => parent.join(name),
        _ => path.to_path_buf(),
    }
}

/// Reads the layout version the file declares. A new file declares `0`.
async fn read_version(connection: &Connection) -> Result<i64, libsql::Error> {
    let mut rows = connection.query("PRAGMA user_version", ()).await?;
    match rows.next().await? {
        Some(row) => row.get::<i64>(0),
        None => Ok(0),
    }
}

/// Creates the table and asks the database to flush every commit to disk.
///
/// `version` is the layout the file declared before this open. A file of
/// layout 1 has its tables already, without the token columns, so they are
/// added. Both columns have a default, so the rows already there read as
/// they did.
async fn initialize(connection: &Connection, version: i64) -> Result<(), libsql::Error> {
    // A commit that returns has reached the disk. This is what lets a
    // process that is killed right after a request still find it on restart.
    let mut rows = connection.query("PRAGMA synchronous = FULL", ()).await?;
    while rows.next().await?.is_some() {}
    // Another program that opens the file, such as a backup tool, can hold
    // its lock for a moment. Wait for it instead of failing the write.
    let mut rows = connection.query("PRAGMA busy_timeout = 5000", ()).await?;
    while rows.next().await?.is_some() {}

    connection
        .execute(
            "CREATE TABLE IF NOT EXISTS spend (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL UNIQUE,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                usage TEXT NOT NULL,
                cost_microusd INTEGER,
                posted_at_ms INTEGER NOT NULL,
                unsettled_hold INTEGER NOT NULL DEFAULT 0,
                charged_tokens INTEGER
            )",
            (),
        )
        .await?;
    connection
        .execute(
            "CREATE TABLE IF NOT EXISTS holds (
                key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                bound_microusd INTEGER NOT NULL,
                placed_at_ms INTEGER NOT NULL,
                bound_tokens INTEGER NOT NULL DEFAULT 0
            )",
            (),
        )
        .await?;
    upgrade(connection, version).await
}

/// Brings a file's tables to this build's layout and says so in the file,
/// as one transaction: a process that dies partway leaves the file exactly
/// as it was, at its old layout, and the next open does it all again.
///
/// A column is also added only when it is missing, so a file that some
/// other tool left half changed still opens.
async fn upgrade(connection: &Connection, version: i64) -> Result<(), libsql::Error> {
    let transaction = connection.transaction().await?;
    if version == 1 {
        for (table, column, definition) in [
            ("spend", "charged_tokens", "INTEGER"),
            ("holds", "bound_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ] {
            if !has_column(&transaction, table, column).await? {
                transaction
                    .execute(
                        &format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"),
                        (),
                    )
                    .await?;
            }
        }
    }
    // The version is part of the database's header and is written with
    // the transaction, so it changes together with the columns or not at
    // all.
    transaction
        .execute(&format!("PRAGMA user_version = {SCHEMA_VERSION}"), ())
        .await?;
    transaction.commit().await
}

/// Whether `table` has a column called `column`.
async fn has_column(
    connection: &Connection,
    table: &str,
    column: &str,
) -> Result<bool, libsql::Error> {
    let mut rows = connection
        .query(
            "SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2",
            libsql::params![table, column],
        )
        .await?;
    Ok(rows.next().await?.is_some())
}

/// Reads which entry each further model belongs to. A file without the
/// table has none.
async fn read_services(connection: &Connection) -> Result<BTreeMap<String, String>, libsql::Error> {
    let mut services = BTreeMap::new();
    if !has_column(connection, "services", "service").await? {
        return Ok(services);
    }
    let mut rows = connection
        .query("SELECT provider, service FROM services", ())
        .await?;
    while let Some(row) = rows.next().await? {
        services.insert(row.get::<String>(0)?, row.get::<String>(1)?);
    }
    Ok(services)
}

/// Writes `services` over what the file holds, as one transaction.
async fn store_services(
    connection: &Connection,
    services: &BTreeMap<String, String>,
) -> Result<(), libsql::Error> {
    let transaction = connection.transaction().await?;
    transaction
        .execute(
            "CREATE TABLE IF NOT EXISTS services (
                provider TEXT PRIMARY KEY,
                service TEXT NOT NULL
            )",
            (),
        )
        .await?;
    for (provider, service) in services {
        transaction
            .execute(
                "INSERT INTO services (provider, service) VALUES (?1, ?2)
                 ON CONFLICT (provider) DO UPDATE SET service = excluded.service",
                libsql::params![provider.as_str(), service.as_str()],
            )
            .await?;
    }
    transaction.commit().await
}

/// Reads every record, oldest first.
async fn read_all(connection: &Connection) -> Result<Vec<SpendRecord>, String> {
    let mut rows = connection
        .query(
            "SELECT key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold,
                    charged_tokens
             FROM spend ORDER BY seq",
            (),
        )
        .await
        .map_err(|error| error.to_string())?;

    let mut records = Vec::new();
    while let Some(row) = rows.next().await.map_err(|error| error.to_string())? {
        let read = |error: libsql::Error| error.to_string();
        let key = row.get::<String>(0).map_err(read)?;
        let usage = row.get::<String>(3).map_err(read)?;
        let cost = row.get::<Option<i64>>(4).map_err(read)?;
        records.push(SpendRecord {
            provider: row.get::<String>(1).map_err(read)?,
            model: row.get::<String>(2).map_err(read)?,
            usage: serde_json::from_str(&usage)
                .map_err(|error| format!("record '{key}' has unreadable token counts: {error}"))?,
            cost_microusd: cost
                .map(|cost| {
                    u64::try_from(cost)
                        .map_err(|_| format!("record '{key}' has a negative cost ({cost})"))
                })
                .transpose()?,
            posted_at_ms: row.get::<i64>(5).map_err(read)?,
            unsettled_hold: row.get::<i64>(6).map_err(read)? != 0,
            charged_tokens: row
                .get::<Option<i64>>(7)
                .map_err(read)?
                .map(|tokens| {
                    u64::try_from(tokens).map_err(|_| {
                        format!("record '{key}' has a negative token count ({tokens})")
                    })
                })
                .transpose()?,
            key,
        });
    }
    Ok(records)
}

/// Turns every hold in the file into a cost of its full amount.
///
/// Run when the file is opened, when no request of this process is in
/// flight, so every hold found belongs to a process that is gone. What its
/// request really cost is unknown and is at most the hold.
async fn settle_abandoned_holds(connection: &Connection) -> Result<u64, String> {
    let usage = serde_json::to_string(&crate::messages::Usage::default())
        .map_err(|error| error.to_string())?;
    let transaction = connection
        .transaction()
        .await
        .map_err(|error| error.to_string())?;
    let settled = transaction
        .execute(
            "INSERT OR IGNORE INTO spend
                (key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold,
                 charged_tokens)
             SELECT key, provider, model, ?1, bound_microusd, placed_at_ms, 1,
                    NULLIF(bound_tokens, 0)
             FROM holds",
            [usage],
        )
        .await
        .map_err(|error| error.to_string())?;
    transaction
        .execute("DELETE FROM holds", ())
        .await
        .map_err(|error| error.to_string())?;
    transaction
        .commit()
        .await
        .map_err(|error| error.to_string())?;
    Ok(settled)
}

/// Carries out a batch and returns the writes that failed.
///
/// The whole batch is one transaction, so it reaches the disk with one
/// flush however many requests it covers. If that fails, each write is tried
/// again by itself, so one bad write does not lose the others.
async fn write_batch(connection: &Connection, writes: &[JournalWrite]) -> Vec<(String, String)> {
    if write_together(connection, writes).await.is_ok() {
        return Vec::new();
    }
    let mut failed = Vec::new();
    for write in writes {
        let outcome = match write {
            JournalWrite::Append(record) => append(connection, record).await,
            JournalWrite::Hold(hold) => place(connection, hold).await,
            JournalWrite::Drop(key) => drop_hold(connection, key).await,
        };
        if let Err(reason) = outcome {
            failed.push((write.key().to_owned(), reason));
        }
    }
    failed
}

/// Carries out every write in one transaction, or none of them.
async fn write_together(connection: &Connection, writes: &[JournalWrite]) -> Result<(), String> {
    let transaction = connection
        .transaction()
        .await
        .map_err(|error| error.to_string())?;
    for write in writes {
        match write {
            JournalWrite::Append(record) => append_rows(&transaction, record).await?,
            JournalWrite::Hold(hold) => place(&transaction, hold).await?,
            JournalWrite::Drop(key) => drop_hold(&transaction, key).await?,
        }
    }
    transaction
        .commit()
        .await
        .map_err(|error| error.to_string())
}

/// Removes a hold that cost nothing.
async fn drop_hold(connection: &Connection, key: &str) -> Result<(), String> {
    connection
        .execute("DELETE FROM holds WHERE key = ?1", [key])
        .await
        .map(|_| ())
        .map_err(|error| error.to_string())
}

/// Stores one hold. A key that is already held is left as it is.
async fn place(connection: &Connection, hold: &SpendHold) -> Result<(), String> {
    let bound = i64::try_from(hold.bound_microusd)
        .map_err(|_| format!("a hold of {} micro-USD does not fit", hold.bound_microusd))?;
    let bound_tokens = i64::try_from(hold.bound_tokens)
        .map_err(|_| format!("a hold of {} tokens does not fit", hold.bound_tokens))?;
    connection
        .execute(
            "INSERT OR IGNORE INTO holds
                (key, provider, model, bound_microusd, placed_at_ms, bound_tokens)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            libsql::params![
                hold.key.as_str(),
                hold.provider.as_str(),
                hold.model.as_str(),
                bound,
                hold.placed_at_ms,
                bound_tokens
            ],
        )
        .await
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// Stores one record and removes the hold it settles, together. A key that
/// is already stored is left as it is.
async fn append(connection: &Connection, record: &SpendRecord) -> Result<(), String> {
    let transaction = connection
        .transaction()
        .await
        .map_err(|error| error.to_string())?;
    append_rows(&transaction, record).await?;
    transaction
        .commit()
        .await
        .map_err(|error| error.to_string())
}

/// The two statements that store a record, inside the caller's transaction.
async fn append_rows(connection: &Connection, record: &SpendRecord) -> Result<(), String> {
    let usage = serde_json::to_string(&record.usage).map_err(|error| error.to_string())?;
    let cost = record
        .cost_microusd
        .map(|cost| {
            i64::try_from(cost).map_err(|_| format!("a cost of {cost} micro-USD does not fit"))
        })
        .transpose()?;
    let charged = record
        .charged_tokens
        .map(|tokens| {
            i64::try_from(tokens).map_err(|_| format!("a charge of {tokens} tokens does not fit"))
        })
        .transpose()?;
    connection
        .execute(
            "INSERT OR IGNORE INTO spend
                (key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold,
                 charged_tokens)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            libsql::params![
                record.key.as_str(),
                record.provider.as_str(),
                record.model.as_str(),
                usage,
                cost,
                record.posted_at_ms,
                i64::from(record.unsettled_hold),
                charged
            ],
        )
        .await
        .map_err(|error| error.to_string())?;
    connection
        .execute("DELETE FROM holds WHERE key = ?1", [record.key.as_str()])
        .await
        .map_err(|error| error.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::Usage;

    fn record(key: &str, cost: Option<u64>) -> SpendRecord {
        SpendRecord {
            key: key.to_owned(),
            provider: "claude".to_owned(),
            model: "m".to_owned(),
            usage: Usage {
                input_tokens: 12,
                output_tokens: 3,
                ..Usage::default()
            },
            cost_microusd: cost,
            posted_at_ms: 1_798_156_800_000,
            unsettled_hold: false,
            charged_tokens: None,
        }
    }

    fn hold(key: &str, bound: u64) -> SpendHold {
        SpendHold {
            key: key.to_owned(),
            provider: "claude".to_owned(),
            model: "m".to_owned(),
            bound_microusd: bound,
            bound_tokens: 0,
            placed_at_ms: 1_798_156_800_000,
        }
    }

    #[tokio::test]
    async fn a_hold_left_in_the_file_comes_back_as_a_cost_of_its_full_amount() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let journal = SpendJournal::open(&path).await.unwrap();
        place(&journal.connection, &hold("gone", 900))
            .await
            .unwrap();
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records, [hold("gone", 900).settled_in_full()]);
        drop(reopened);

        // Settled once: opening again finds a record and no hold.
        let again = SpendJournal::open(&path).await.unwrap();
        assert_eq!(again.records.len(), 1);
    }

    #[tokio::test]
    async fn storing_a_cost_removes_its_hold() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let journal = SpendJournal::open(&path).await.unwrap();
        place(&journal.connection, &hold("a", 900)).await.unwrap();
        append(&journal.connection, &record("a", Some(7)))
            .await
            .unwrap();
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records, [record("a", Some(7))]);
    }

    fn belonging(names: &[(&str, &str)]) -> BTreeMap<String, String> {
        names
            .iter()
            .map(|(name, service)| ((*name).to_owned(), (*service).to_owned()))
            .collect()
    }

    #[tokio::test]
    async fn the_entry_of_a_model_is_remembered_and_the_latest_word_counts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut journal = SpendJournal::open(&path).await.unwrap();
        assert!(journal.services.is_empty());
        journal
            .remember(&belonging(&[("a/b/c", "a"), ("a/d", "a")]))
            .await
            .unwrap();
        journal
            .remember(&belonging(&[("a/b/c", "a/b")]))
            .await
            .unwrap();
        let all = belonging(&[("a/b/c", "a/b"), ("a/d", "a")]);
        assert_eq!(journal.services, all);
        drop(journal);

        assert_eq!(SpendJournal::open(&path).await.unwrap().services, all);
    }

    /// One ledger file can be shared with an acton-ai 0.43, which reads
    /// layout 2 and refuses anything newer. So the table of entries leaves
    /// the layout at 2, is not there until something is put in it, and is
    /// not in the way of what 0.43 runs on the file: the statements below
    /// are its own.
    #[tokio::test]
    async fn an_acton_ai_that_does_not_know_the_table_of_entries_uses_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let mut journal = SpendJournal::open(&path).await.unwrap();
        journal.remember(&BTreeMap::new()).await.unwrap();
        assert!(!has_column(&journal.connection, "services", "service")
            .await
            .unwrap());
        journal
            .remember(&belonging(&[("claude/opus", "claude")]))
            .await
            .unwrap();
        append(&journal.connection, &record("a", Some(7)))
            .await
            .unwrap();
        assert_eq!(read_version(&journal.connection).await.unwrap(), 2);

        for statement in [
            "CREATE TABLE IF NOT EXISTS spend (seq INTEGER PRIMARY KEY AUTOINCREMENT, \
             key TEXT NOT NULL UNIQUE, provider TEXT NOT NULL, model TEXT NOT NULL, \
             usage TEXT NOT NULL, cost_microusd INTEGER, posted_at_ms INTEGER NOT NULL, \
             unsettled_hold INTEGER NOT NULL DEFAULT 0, charged_tokens INTEGER)",
            "PRAGMA user_version = 2",
            "INSERT OR IGNORE INTO spend (key, provider, model, usage, cost_microusd, \
             posted_at_ms, unsettled_hold, charged_tokens) \
             VALUES ('b', 'claude/opus', 'opus', '{\"input_tokens\":1,\"output_tokens\":1,\
             \"cache_read_tokens\":0,\"cache_creation_tokens\":0}', \
             5, 1798156800000, 0, NULL)",
        ] {
            journal.connection.execute(statement, ()).await.unwrap();
        }
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        let keys: Vec<&str> = reopened.records.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["a", "b"]);
        assert_eq!(reopened.services, belonging(&[("claude/opus", "claude")]));
    }

    #[tokio::test]
    async fn a_new_file_is_created_empty_in_a_directory_that_did_not_exist() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("spend.db");

        let journal = SpendJournal::open(&path).await.unwrap();

        assert!(journal.records.is_empty());
        assert!(path.exists());
    }

    #[tokio::test]
    async fn records_come_back_in_the_order_they_were_stored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let stored = [
            record("b", Some(7)),
            record("a", None),
            record("c", Some(0)),
        ];

        let journal = SpendJournal::open(&path).await.unwrap();
        for record in &stored {
            append(&journal.connection, record).await.unwrap();
        }
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records, stored);
    }

    #[tokio::test]
    async fn a_key_stored_twice_keeps_the_first_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");

        let journal = SpendJournal::open(&path).await.unwrap();
        append(&journal.connection, &record("a", Some(7)))
            .await
            .unwrap();
        append(&journal.connection, &record("a", Some(900)))
            .await
            .unwrap();
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(reopened.records, [record("a", Some(7))]);
    }

    #[tokio::test]
    async fn a_file_in_use_is_refused_until_it_is_let_go() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let first = SpendJournal::open(&path).await.unwrap();

        let error = SpendJournal::open(&path).await.err().unwrap().to_string();
        assert!(error.contains("another process is using it"), "{error}");

        drop(first);
        SpendJournal::open(&path).await.expect("free again");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_in_use_is_refused_through_a_symbolic_link_too() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let first = SpendJournal::open(&path).await.unwrap();

        // By a link to the file, and by a link to its directory.
        let link = dir.path().join("link.db");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        let other = tempfile::tempdir().unwrap();
        let through_dir = other.path().join("there");
        std::os::unix::fs::symlink(dir.path(), &through_dir).unwrap();

        for same_file in [link, through_dir.join("spend.db")] {
            let error = SpendJournal::open(&same_file)
                .await
                .err()
                .unwrap()
                .to_string();
            assert!(error.contains("another process is using it"), "{error}");
        }

        drop(first);
        SpendJournal::open(&dir.path().join("link.db"))
            .await
            .expect("free again");
    }

    #[tokio::test]
    async fn a_batch_is_stored_whole_and_one_bad_write_does_not_lose_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let journal = SpendJournal::open(&path).await.unwrap();

        let failed = write_batch(
            &journal.connection,
            &[
                JournalWrite::Hold(hold("a", 900)),
                JournalWrite::Hold(hold("b", 900)),
                JournalWrite::Append(record("a", Some(7))),
                JournalWrite::Drop("b".to_owned()),
                JournalWrite::Hold(hold("c", 900)),
            ],
        )
        .await;
        assert!(failed.is_empty(), "{failed:?}");

        // A cost too large for the file fails; its neighbours are stored.
        let failed = write_batch(
            &journal.connection,
            &[
                JournalWrite::Append(record("d", Some(1))),
                JournalWrite::Append(record("too-big", Some(u64::MAX))),
                JournalWrite::Append(record("e", Some(2))),
            ],
        )
        .await;
        assert_eq!(failed.len(), 1, "{failed:?}");
        assert_eq!(failed[0].0, "too-big");
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(
            reopened.records,
            [
                record("a", Some(7)),
                record("d", Some(1)),
                record("e", Some(2)),
                hold("c", 900).settled_in_full(),
            ]
        );
    }

    #[tokio::test]
    async fn a_second_opener_does_not_touch_the_holds_of_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let first = SpendJournal::open(&path).await.unwrap();
        place(&first.connection, &hold("live", 900)).await.unwrap();

        assert!(SpendJournal::open(&path).await.is_err());

        // The hold is still a hold: nothing turned it into a charge.
        let mut rows = first
            .connection
            .query("SELECT COUNT(*) FROM holds", ())
            .await
            .unwrap();
        assert_eq!(
            rows.next().await.unwrap().unwrap().get::<i64>(0).unwrap(),
            1
        );
        let mut rows = first
            .connection
            .query("SELECT COUNT(*) FROM spend", ())
            .await
            .unwrap();
        assert_eq!(
            rows.next().await.unwrap().unwrap().get::<i64>(0).unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn a_token_hold_left_in_the_file_comes_back_charged_in_full() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let journal = SpendJournal::open(&path).await.unwrap();
        let held = SpendHold {
            bound_tokens: 4_200,
            ..hold("gone", 0)
        };
        place(&journal.connection, &held).await.unwrap();
        drop(journal);

        let reopened = SpendJournal::open(&path).await.unwrap();

        assert_eq!(reopened.records, [held.settled_in_full()]);
        assert_eq!(reopened.records[0].charged_tokens, Some(4_200));
        assert_eq!(reopened.records[0].tokens(), 4_200);
    }

    /// A file exactly as layout 1 made it, with one cost and one hold, and
    /// then whatever `more` does to it.
    async fn layout_one(path: &Path, more: &[&str]) {
        let database = libsql::Builder::new_local(path).build().await.unwrap();
        let old = database.connect().unwrap();
        let made = [
            "CREATE TABLE spend (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL UNIQUE,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                usage TEXT NOT NULL,
                cost_microusd INTEGER,
                posted_at_ms INTEGER NOT NULL,
                unsettled_hold INTEGER NOT NULL DEFAULT 0
            )",
            "CREATE TABLE holds (
                key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                bound_microusd INTEGER NOT NULL,
                placed_at_ms INTEGER NOT NULL
            )",
            "INSERT INTO spend (key, provider, model, usage, cost_microusd, posted_at_ms)
             VALUES ('old', 'claude', 'm',
                     '{\"input_tokens\":12,\"output_tokens\":3,\"cache_read_tokens\":0,\"cache_creation_tokens\":0}',
                     7, 1798156800000)",
            "INSERT INTO holds (key, provider, model, bound_microusd, placed_at_ms)
             VALUES ('left', 'claude', 'm', 900, 1798156800000)",
            "PRAGMA user_version = 1",
        ];
        for statement in made.iter().chain(more) {
            old.execute(statement, ()).await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_file_left_half_upgraded_still_opens_and_keeps_its_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        // One of the two columns is there and the file still says layout 1,
        // as a process that died between two separate statements left it.
        layout_one(
            &path,
            &["ALTER TABLE spend ADD COLUMN charged_tokens INTEGER"],
        )
        .await;

        let opened = SpendJournal::open(&path).await.unwrap();

        assert_eq!(
            opened.records,
            [record("old", Some(7)), hold("left", 900).settled_in_full()]
        );
        assert_eq!(read_version(&opened.connection).await.unwrap(), 2);
        assert!(has_column(&opened.connection, "holds", "bound_tokens")
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn an_upgrade_that_does_not_finish_leaves_the_file_at_its_old_layout() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        layout_one(&path, &[]).await;
        let database = libsql::Builder::new_local(&path).build().await.unwrap();
        let connection = database.connect().unwrap();

        // Everything the upgrade does, in its transaction, which then ends
        // without a commit, as it does when the process dies.
        let transaction = connection.transaction().await.unwrap();
        transaction
            .execute("ALTER TABLE spend ADD COLUMN charged_tokens INTEGER", ())
            .await
            .unwrap();
        transaction
            .execute("PRAGMA user_version = 2", ())
            .await
            .unwrap();
        transaction.rollback().await.unwrap();

        assert_eq!(read_version(&connection).await.unwrap(), 1);
        assert!(!has_column(&connection, "spend", "charged_tokens")
            .await
            .unwrap());
        drop(connection);
        drop(database);
        // And the next open does the whole upgrade.
        let opened = SpendJournal::open(&path).await.unwrap();
        assert_eq!(read_version(&opened.connection).await.unwrap(), 2);
        assert_eq!(opened.records.len(), 2);
    }

    #[tokio::test]
    async fn a_file_of_the_layout_before_token_caps_is_upgraded_and_keeps_its_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        layout_one(&path, &[]).await;

        let opened = SpendJournal::open(&path).await.unwrap();

        assert_eq!(
            opened.records,
            [record("old", Some(7)), hold("left", 900).settled_in_full()]
        );
        assert_eq!(read_version(&opened.connection).await.unwrap(), 2);
        // The new columns take writes.
        let charged = SpendRecord {
            charged_tokens: Some(50),
            ..record("new", None)
        };
        append(&opened.connection, &charged).await.unwrap();
        drop(opened);

        let again = SpendJournal::open(&path).await.unwrap();
        assert_eq!(again.records.len(), 3);
        assert_eq!(again.records[2], charged);
    }

    #[tokio::test]
    async fn a_file_from_a_newer_version_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        let journal = SpendJournal::open(&path).await.unwrap();
        journal
            .connection
            .execute("PRAGMA user_version = 99", ())
            .await
            .unwrap();
        drop(journal);

        let error = SpendJournal::open(&path).await.err().unwrap().to_string();

        assert!(error.contains("newer version"), "{error}");
    }

    #[tokio::test]
    async fn a_file_that_is_not_a_database_fails_the_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spend.db");
        std::fs::write(&path, "this is not a database, it is a sentence").unwrap();

        let error = SpendJournal::open(&path).await.err().unwrap().to_string();

        assert!(error.contains("spend ledger"), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_new_ledger_and_its_lock_are_the_owners_alone() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made").join("spend.db");
        let _journal = SpendJournal::open(&path).await.unwrap();

        assert_eq!(mode(&path), 0o600);
        assert_eq!(mode(path.parent().unwrap()), 0o700);
        let lock = path.parent().unwrap().join("spend.db.lock");
        assert_eq!(mode(&lock), 0o600);
    }
}
