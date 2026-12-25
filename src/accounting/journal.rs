//! The spend journal: the file a budget's ledger is kept in.
//!
//! # Why an actor
//!
//! The file has one writer. The [`CostAccountant`](super::CostAccountant)
//! decides what was spent and tells this actor; this actor owns the database
//! connection and does the writing. The accountant never waits for it. A
//! write that fails comes back to the accountant as a [`SpendNotStored`]
//! message, which is how the accountant learns the file can no longer be
//! trusted.
//!
//! Writes are handled one at a time with `mutate_on`, so rows reach the file
//! in the order the accountant posted them.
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
use std::path::{Path, PathBuf};

/// The layout this build writes. Stored in the file as `user_version`.
const SCHEMA_VERSION: i64 = 1;

/// Asks the journal to store one record.
#[acton_message]
pub(crate) struct AppendSpend {
    /// The record to store.
    pub(crate) record: SpendRecord,
}

/// Asks the journal to store a hold, and to answer when it is on disk.
#[acton_message]
pub(crate) struct PlaceHold {
    /// The hold to store.
    pub(crate) hold: SpendHold,
}

/// Tells the accountant a hold is on disk.
#[acton_message]
pub(crate) struct HoldStored {
    /// The key of the hold.
    pub(crate) key: String,
}

/// Asks the journal to remove a hold whose request was never served.
#[acton_message]
pub(crate) struct DropHold {
    /// The key of the hold.
    pub(crate) key: String,
}

/// Tells the accountant a record or a hold could not be written.
#[acton_message]
pub(crate) struct SpendNotStored {
    /// The key of the record that was lost.
    pub(crate) key: String,
    /// What the database said.
    pub(crate) reason: String,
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
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|error| failed("has no directory and one could not be made", &error))?;
        }

        // One process at a time. A second one would not see this one's
        // spending, and would take this one's open holds for abandoned ones.
        let lock = claim(path).map_err(|error| failed("cannot be used", &error))?;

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

        initialize(&connection)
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

        Ok(OpenJournal {
            lock,
            database,
            connection,
            path: path.to_path_buf(),
            records,
        })
    }

    /// Starts the actor that writes to an open journal.
    pub(crate) async fn spawn(runtime: &mut ActorRuntime, journal: OpenJournal) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<SpendJournal>("spend_journal".to_string());
        builder.model.lock = Some(journal.lock);
        builder.model.database = Some(journal.database);
        builder.model.connection = Some(journal.connection);
        builder.model.path = journal.path;

        // One write at a time, in arrival order. The reply goes to whoever
        // sent the record, and only when the write failed: a stored row
        // needs no answer.
        builder.mutate_on::<AppendSpend>(|actor, envelope| {
            let reply = envelope.reply_envelope();
            let record = envelope.message().record.clone();
            let connection = actor.model.connection.clone();
            let path = actor.model.path.clone();
            Reply::pending(async move {
                let outcome = match connection {
                    Some(connection) => append(&connection, &record)
                        .await
                        .map_err(|error| error.to_string()),
                    None => Err("the journal has no open connection".to_owned()),
                };
                if let Err(reason) = outcome {
                    tracing::error!(
                        ledger = %path.display(),
                        key = %record.key,
                        %reason,
                        "a spend record could not be written"
                    );
                    reply
                        .send(SpendNotStored {
                            key: record.key,
                            reason,
                        })
                        .await;
                }
            })
        });

        // A hold is answered both ways: the accountant lets the request go
        // only once it knows the hold is on disk.
        builder.mutate_on::<PlaceHold>(|actor, envelope| {
            let reply = envelope.reply_envelope();
            let hold = envelope.message().hold.clone();
            let connection = actor.model.connection.clone();
            let path = actor.model.path.clone();
            Reply::pending(async move {
                let outcome = match connection {
                    Some(connection) => place(&connection, &hold).await,
                    None => Err("the journal has no open connection".to_owned()),
                };
                match outcome {
                    Ok(()) => reply.send(HoldStored { key: hold.key }).await,
                    Err(reason) => {
                        tracing::error!(
                            ledger = %path.display(),
                            key = %hold.key,
                            %reason,
                            "a hold could not be written"
                        );
                        reply
                            .send(SpendNotStored {
                                key: hold.key,
                                reason,
                            })
                            .await;
                    }
                }
            })
        });

        builder.mutate_on::<DropHold>(|actor, envelope| {
            let reply = envelope.reply_envelope();
            let key = envelope.message().key.clone();
            let connection = actor.model.connection.clone();
            Reply::pending(async move {
                let outcome = match connection {
                    Some(connection) => connection
                        .execute("DELETE FROM holds WHERE key = ?1", [key.as_str()])
                        .await
                        .map(|_| ())
                        .map_err(|error| error.to_string()),
                    None => Err("the journal has no open connection".to_owned()),
                };
                if let Err(reason) = outcome {
                    reply.send(SpendNotStored { key, reason }).await;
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
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let lock_path = PathBuf::from(name);
    let file = std::fs::OpenOptions::new()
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

/// Reads the layout version the file declares. A new file declares `0`.
async fn read_version(connection: &Connection) -> Result<i64, libsql::Error> {
    let mut rows = connection.query("PRAGMA user_version", ()).await?;
    match rows.next().await? {
        Some(row) => row.get::<i64>(0),
        None => Ok(0),
    }
}

/// Creates the table and asks the database to flush every commit to disk.
async fn initialize(connection: &Connection) -> Result<(), libsql::Error> {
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
                unsettled_hold INTEGER NOT NULL DEFAULT 0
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
                placed_at_ms INTEGER NOT NULL
            )",
            (),
        )
        .await?;
    connection
        .execute(&format!("PRAGMA user_version = {SCHEMA_VERSION}"), ())
        .await?;
    Ok(())
}

/// Reads every record, oldest first.
async fn read_all(connection: &Connection) -> Result<Vec<SpendRecord>, String> {
    let mut rows = connection
        .query(
            "SELECT key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold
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
                (key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold)
             SELECT key, provider, model, ?1, bound_microusd, placed_at_ms, 1 FROM holds",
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

/// Stores one hold. A key that is already held is left as it is.
async fn place(connection: &Connection, hold: &SpendHold) -> Result<(), String> {
    let bound = i64::try_from(hold.bound_microusd)
        .map_err(|_| format!("a hold of {} micro-USD does not fit", hold.bound_microusd))?;
    connection
        .execute(
            "INSERT OR IGNORE INTO holds (key, provider, model, bound_microusd, placed_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            libsql::params![
                hold.key.as_str(),
                hold.provider.as_str(),
                hold.model.as_str(),
                bound,
                hold.placed_at_ms
            ],
        )
        .await
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// Stores one record and removes the hold it settles, together. A key that
/// is already stored is left as it is.
async fn append(connection: &Connection, record: &SpendRecord) -> Result<(), String> {
    let usage = serde_json::to_string(&record.usage).map_err(|error| error.to_string())?;
    let cost = record
        .cost_microusd
        .map(|cost| {
            i64::try_from(cost).map_err(|_| format!("a cost of {cost} micro-USD does not fit"))
        })
        .transpose()?;
    let transaction = connection
        .transaction()
        .await
        .map_err(|error| error.to_string())?;
    transaction
        .execute(
            "INSERT OR IGNORE INTO spend
                (key, provider, model, usage, cost_microusd, posted_at_ms, unsettled_hold)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            libsql::params![
                record.key.as_str(),
                record.provider.as_str(),
                record.model.as_str(),
                usage,
                cost,
                record.posted_at_ms,
                i64::from(record.unsettled_hold)
            ],
        )
        .await
        .map_err(|error| error.to_string())?;
    transaction
        .execute("DELETE FROM holds WHERE key = ?1", [record.key.as_str()])
        .await
        .map_err(|error| error.to_string())?;
    transaction
        .commit()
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
        }
    }

    fn hold(key: &str, bound: u64) -> SpendHold {
        SpendHold {
            key: key.to_owned(),
            provider: "claude".to_owned(),
            model: "m".to_owned(),
            bound_microusd: bound,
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
}
