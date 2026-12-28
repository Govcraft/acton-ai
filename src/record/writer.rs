//! Writes a run's record to disk, as the run goes and when it ends.
//!
//! One actor owns the files of one run, so nothing else writes them and a
//! run that is killed leaves them as they stood. Everything that must not
//! be stored is taken out here, on the way to the disk: the credentials in
//! a request's own fields, and the keys and tokens the run is called with,
//! wherever they stand. A front end cannot forget it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::*;
use serde::Serialize;

use crate::facade::ActonAI;
use crate::record::{setup, RecordChanged, RunRecord, RunRecorder, Setup};
use crate::types::TurnId;

/// How long the final write may take before the caller gives up on it.
/// A record of a long run with large tool results is a large file.
pub(crate) const LONGEST_FINAL_WRITE: Duration = Duration::from_secs(300);

/// Why a record could not be read or written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordError {
    kind: RecordErrorKind,
}

/// What went wrong with a record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RecordErrorKind {
    /// The recorder did not answer.
    Read { why: String },
    /// What is known of the run could not be written as JSON.
    Describe { why: String },
    /// The writer did not say how the final write went.
    Unanswered { why: String },
    /// A file could not be written.
    Write {
        /// What the file holds, in the reader's words.
        what: &'static str,
        path: PathBuf,
        why: String,
    },
}

impl RecordError {
    const fn new(kind: RecordErrorKind) -> Self {
        Self { kind }
    }
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            RecordErrorKind::Read { why } => write!(f, "could not read the run record: {why}"),
            RecordErrorKind::Describe { why } => write!(f, "could not describe the run: {why}"),
            RecordErrorKind::Unanswered { why } => {
                write!(f, "could not write the run record: {why}")
            }
            RecordErrorKind::Write { what, path, why } => {
                write!(
                    f,
                    "could not write the {what} to '{}': {why}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for RecordError {}

/// Asks the ChatGPT sign-in, when a run has one, for its tokens as they
/// are now.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveSecrets {
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    chatgpt: Option<crate::chatgpt::ChatGpt>,
}

#[cfg(any(feature = "tls-ring", feature = "fips"))]
impl From<crate::chatgpt::ChatGpt> for LiveSecrets {
    fn from(chatgpt: crate::chatgpt::ChatGpt) -> Self {
        Self {
            chatgpt: Some(chatgpt),
        }
    }
}

impl LiveSecrets {
    /// The ones of this runtime.
    pub(crate) fn of(ai: &ActonAI) -> Self {
        #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
        let _ = ai;
        Self {
            #[cfg(any(feature = "tls-ring", feature = "fips"))]
            chatgpt: ai.chatgpt().cloned(),
        }
    }

    /// The tokens on disk at this moment. Empty without a sign-in.
    pub(crate) async fn now(&self) -> Vec<String> {
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let Some(chatgpt) = &self.chatgpt {
            return chatgpt.tokens_to_scrub().await;
        }
        Vec::new()
    }
}

/// A record being kept for one run.
#[derive(Debug, Clone)]
pub(crate) struct Recording {
    /// What the prompt writes into.
    pub(crate) recorder: RunRecorder,
    /// The run's identity, which is also its turn's.
    pub(crate) id: TurnId,
    /// The actor that owns the run's files.
    keeper: ActorHandle,
    /// Whether the run has any files.
    has_files: bool,
}

/// The files a finished run left behind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Written {
    /// The run record.
    pub(crate) record: Option<PathBuf>,
    /// The ATIF trajectory.
    pub(crate) trajectory: Option<PathBuf>,
}

impl Recording {
    /// Starts a record of the run that `id` names, written to `files`.
    pub(crate) async fn start(ai: &ActonAI, id: TurnId, files: Files) -> Self {
        Self {
            has_files: files.record.is_some() || files.trajectory.is_some(),
            recorder: ai.record_run().await,
            id,
            keeper: keeper(&mut ai.runtime().clone(), files).await,
        }
    }

    /// Has the files written while the run goes, not only when it ends.
    ///
    /// From here on, each request, reply and tool call is followed by the
    /// record so far being written to the files, described by `meta`. A run
    /// that is killed, by a task timeout for instance, then leaves its
    /// record and trajectory as they stood, with the status still `running`.
    /// Does nothing for a run that has no files.
    pub(crate) async fn keep_as_it_goes(&self, meta: &impl Serialize) {
        if !self.has_files {
            return;
        }
        match serde_json::to_value(meta) {
            Ok(meta) => {
                self.keeper.send(Describe { meta }).await;
                self.recorder.watch(&self.keeper).await;
            }
            Err(error) => tracing::debug!(%error, "the running run could not be described"),
        }
    }

    /// Stops recording a run that goes on. What was written of it stays.
    pub(crate) async fn abandon(self) {
        // The recorder goes first, so that no change is on its way to a
        // keeper that has stopped.
        let _record = self.recorder.finish().await;
        stop(&self.keeper).await;
    }

    /// Takes the record, complete or not, without writing it yet.
    ///
    /// This is the half of finishing that never waits on a disk. A caller
    /// with a person waiting reads the record here, says what it has to
    /// say, and then has the files written with [`Taken::keep`].
    pub(crate) async fn take(self, meta: &impl Serialize) -> Result<Taken, RecordError> {
        let Self {
            recorder, keeper, ..
        } = self;
        // Every change the recorder passed on is in the keeper's mailbox by
        // the time this returns, so the final record is handled last.
        let record = match recorder.finish().await {
            Err(error) => Err(RecordError::new(RecordErrorKind::Read {
                why: error.to_string(),
            })),
            Ok(mut record) => match serde_json::to_value(meta) {
                Err(error) => Err(RecordError::new(RecordErrorKind::Describe {
                    why: error.to_string(),
                })),
                Ok(meta) => {
                    record.meta = meta;
                    // The caller's copy is the one that is written: with
                    // the credentials in its request settings removed.
                    scrub(&mut record);
                    Ok(record)
                }
            },
        };
        match record {
            Ok(mut record) => {
                // What the run was made with, named by one id. It is read
                // from the record itself, so it says what was sent.
                let setups = setup::attach(&mut record);
                Ok(Taken {
                    record,
                    setups,
                    keeper,
                })
            }
            Err(error) => {
                stop(&keeper).await;
                Err(error)
            }
        }
    }
}

/// A finished run's record, read and not yet written.
pub(crate) struct Taken {
    /// The record as it will be written.
    pub(crate) record: RunRecord,
    /// The setups the run was made with: the provider it first asked, then
    /// any that took over. Empty when no request was sent.
    pub(crate) setups: Vec<Setup>,
    keeper: ActorHandle,
}

impl Taken {
    /// Writes the files that were asked for and returns where they went.
    /// Gives up after `limit`: what the keeper wrote as the run went is
    /// then what is on disk.
    pub(crate) async fn keep(self, limit: Duration) -> Result<Written, RecordError> {
        let Self { record, keeper, .. } = self;
        let kept = match keeper.ask_with_timeout(Keep { record }, limit).await {
            Ok(Kept { written }) => written,
            Err(error) => Err(RecordError::new(RecordErrorKind::Unanswered {
                why: error.to_string(),
            })),
        };
        stop(&keeper).await;
        kept
    }
}

/// Stops a keeper whose run is over.
async fn stop(keeper: &ActorHandle) {
    if let Err(error) = keeper.stop().await {
        tracing::debug!(%error, "the record keeper did not stop cleanly");
    }
}

/// Takes credentials out of a record before it is stored.
///
/// The settings each request was sent with include the provider's own
/// request fields, which is one more place a credential can sit.
fn scrub(record: &mut RunRecord) {
    let sent = record
        .rounds
        .iter_mut()
        .filter_map(|round| round.sampling.as_mut())
        .chain(record.sampling.as_mut());
    for sampling in sent {
        sampling.extra_body = crate::config::scrub::scrub_extra_body(&sampling.extra_body);
    }
}

/// Where a run's files go, and what must not go into them.
#[derive(Debug, Clone, Default)]
pub(crate) struct Files {
    pub(crate) record: Option<PathBuf>,
    pub(crate) trajectory: Option<PathBuf>,
    /// The API keys the run's providers are called with. A shell command
    /// can print one, and its output is part of the record.
    pub(crate) secrets: Vec<String>,
    /// Asked again before each write, for a token renewed since. What it
    /// answers is added to `secrets`, so a token that was replaced stays
    /// on the list.
    pub(crate) live: LiveSecrets,
}

/// The owner of a run's files. Nothing else writes them.
///
/// One write is in progress at a time, off the mailbox. A record that
/// arrives during a write waits, and a newer one replaces it: only the
/// latest is worth writing, and a long run's record is large. The final
/// record replaces whatever is waiting and is always written.
#[acton_actor]
struct Keeper {
    files: Files,
    /// What is known of the run while it is still going.
    meta: serde_json::Value,
    /// The newest record that has not been written.
    waiting: Option<RunRecord>,
    /// The final record, once the run has ended.
    last: Option<RunRecord>,
    /// Who is waiting to hear where the final record went.
    asked: Option<OutboundEnvelope>,
    /// Whether a write is in progress.
    writing: bool,
}

/// What the keeper writes next.
#[derive(Debug, PartialEq)]
struct Write {
    record: RunRecord,
    /// Whether this is the run's final record.
    last: bool,
}

impl Keeper {
    /// A record arrived while the run is still going.
    fn changed(&mut self, mut record: RunRecord) {
        // Nothing follows the final record.
        if self.last.is_none() && self.asked.is_none() {
            record.meta = self.meta.clone();
            self.waiting = Some(record);
        }
    }

    /// The run ended with this record.
    fn ended(&mut self, record: RunRecord) {
        self.waiting = None;
        self.last = Some(record);
    }

    /// Takes the next record to write, unless a write is in progress or
    /// there is nothing to write.
    fn next(&mut self) -> Option<Write> {
        if self.writing {
            return None;
        }
        let write = match self.last.take() {
            Some(record) => Write { record, last: true },
            None => Write {
                record: self.waiting.take()?,
                last: false,
            },
        };
        self.writing = true;
        Some(write)
    }
}

/// Describes the run whose record is being kept.
#[acton_message]
struct Describe {
    meta: serde_json::Value,
}

/// The run's final record, to be written.
#[acton_message]
struct Keep {
    record: RunRecord,
}

impl Request for Keep {
    type Response = Kept;
}

/// Where the final record went, or why it could not be written.
#[acton_message]
struct Kept {
    written: Result<Written, RecordError>,
}

/// A write ended.
#[acton_message]
struct Wrote {
    written: Result<Written, RecordError>,
    last: bool,
    /// The sign-in's tokens as they were at this write.
    seen: Vec<String>,
}

/// Starts the actor that owns a run's files.
async fn keeper(runtime: &mut ActorRuntime, files: Files) -> ActorHandle {
    let mut keeper = runtime.new_actor::<Keeper>();
    keeper.model.files = files;

    keeper.mutate_on_sync::<Describe>(|actor, ctx| {
        actor.model.meta.clone_from(&ctx.message().meta);
    });
    keeper.mutate_on_sync::<RecordChanged>(|actor, ctx| {
        actor.model.changed(ctx.message().record.clone());
        write_next(actor);
    });
    keeper.mutate_on_sync::<Keep>(|actor, ctx| {
        actor.model.asked = Some(ctx.reply_envelope());
        actor.model.ended(ctx.message().record.clone());
        write_next(actor);
    });
    keeper.mutate_on::<Wrote>(|actor, ctx| {
        let Wrote {
            written,
            last,
            seen,
        } = ctx.message().clone();
        actor.model.writing = false;
        for token in seen {
            if !actor.model.files.secrets.contains(&token) {
                actor.model.files.secrets.push(token);
            }
        }
        let asked = if last { actor.model.asked.take() } else { None };
        if let (false, Err(error)) = (last, &written) {
            // The final write reports its own failure. One on the way is
            // worth a line and no more: the next change tries again.
            tracing::debug!(%error, "the run's files could not be written as it goes");
        }
        write_next(actor);
        Reply::pending(async move {
            if let Some(asked) = asked {
                asked.send(Kept { written }).await;
            }
        })
    });

    keeper.start().await
}

/// Starts the next write, if there is one and none is in progress.
///
/// The write runs off the mailbox, on a thread that may block, and reports
/// back with a [`Wrote`].
fn write_next(actor: &mut ManagedActor<Started, Keeper>) {
    let Some(Write { record, last }) = actor.model.next() else {
        return;
    };
    let mut files = actor.model.files.clone();
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        // Read here and not when the record was started: the run may have
        // renewed its token since, and the new one can be in the record.
        let seen = files.live.now().await;
        files.secrets.extend(seen.iter().cloned());
        let written = tokio::task::spawn_blocking(move || write_files(&files, record))
            .await
            .unwrap_or_else(|error| {
                Err(RecordError::new(RecordErrorKind::Unanswered {
                    why: format!("the write did not finish: {error}"),
                }))
            });
        keeper
            .send(Wrote {
                written,
                last,
                seen,
            })
            .await;
    });
}

/// Writes the files that were asked for and says where they went.
fn write_files(files: &Files, mut record: RunRecord) -> Result<Written, RecordError> {
    scrub(&mut record);
    // Every record that is written names what its run was made with, the
    // one left by a run that was killed too.
    setup::attach(&mut record);

    let mut written = Written::default();
    if let Some(path) = &files.record {
        write_whole(path, "run record", &record, &files.secrets)?;
        written.record = Some(path.clone());
    }
    if let (Some(path), Some(trajectory)) = (&files.trajectory, record.to_atif()) {
        write_whole(path, "trajectory", &trajectory, &files.secrets)?;
        written.trajectory = Some(path.clone());
    }
    Ok(written)
}

/// Replaces every occurrence of a secret in a JSON document with
/// `[redacted]`.
///
/// The record keeps tool results as the model received them, and a command
/// such as `env` can print the very key the run is using. The search is for
/// the secret as JSON writes it inside a string, so the document stays
/// valid. A secret too short to be one is left alone: replacing every `x`
/// would say more about the key than the key does.
fn without_secrets(mut body: Vec<u8>, secrets: &[String]) -> Vec<u8> {
    const SHORTEST: usize = 8;

    for secret in secrets.iter().filter(|secret| secret.len() >= SHORTEST) {
        let Ok(quoted) = serde_json::to_string(secret) else {
            continue;
        };
        let needle = &quoted.as_bytes()[1..quoted.len() - 1];
        let mut cleaned = Vec::with_capacity(body.len());
        let mut rest = body.as_slice();
        while let Some(at) = rest
            .windows(needle.len())
            .position(|window| window == needle)
        {
            cleaned.extend_from_slice(&rest[..at]);
            cleaned.extend_from_slice(crate::config::redact::REDACTED.as_bytes());
            rest = &rest[at + needle.len()..];
        }
        cleaned.extend_from_slice(rest);
        body = cleaned;
    }
    body
}

/// Writes `value` as pretty JSON, whole or not at all: beside its final
/// name first, then moved into place, so a reader never finds half a file.
pub(crate) fn write_whole(
    path: &Path,
    what: &'static str,
    value: &impl Serialize,
    secrets: &[String],
) -> Result<(), RecordError> {
    let failed = |error: &dyn std::fmt::Display| {
        RecordError::new(RecordErrorKind::Write {
            what,
            path: path.to_path_buf(),
            why: error.to_string(),
        })
    };
    let body = serde_json::to_vec_pretty(value).map_err(|error| failed(&error))?;
    let mut body = without_secrets(body, secrets);
    body.push(b'\n');

    let directory = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    crate::owner_only::create_dir_all(directory).map_err(|error| failed(&error))?;
    let mut partial = path.to_path_buf().into_os_string();
    partial.push(format!(".{}.partial", std::process::id()));
    let partial = PathBuf::from(partial);
    write_private(&partial, &body)
        .and_then(|()| std::fs::rename(&partial, path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&partial);
            failed(&error)
        })
}

/// Writes a new file that only its owner can read.
///
/// A record holds everything the run saw: prompts, file contents, command
/// output. On a shared machine that is not for other accounts to read, so
/// the file does not take the looser mode a new file usually gets.
///
/// What an earlier attempt left under that name is removed first, and the
/// file is always a new one: a link of that name, which a repository or a
/// tool can have put there, is never followed.
fn write_private(path: &Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let mut options = crate::owner_only::options();
    let mut file = options.write(true).create_new(true).open(path)?;
    file.write_all(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty record, told apart from others by its duration.
    fn record(duration_ms: u64) -> RunRecord {
        RunRecord {
            schema_version: crate::record::RUN_RECORD_SCHEMA_VERSION,
            started_at: "2026-01-02T03:04:05.000Z".to_string(),
            finished_at: "2026-01-02T03:04:06.000Z".to_string(),
            duration_ms,
            meta: serde_json::Value::Null,
            usage: crate::messages::Usage::default(),
            cost: None,
            tools: Vec::new(),
            sampling: None,
            messages: Vec::new(),
            rounds: Vec::new(),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn the_keeper_writes_one_record_at_a_time_and_only_the_newest() {
        let mut keeper = Keeper {
            meta: serde_json::json!({ "status": "running" }),
            ..Keeper::default()
        };
        assert_eq!(keeper.next(), None, "nothing to write yet");

        keeper.changed(record(1));
        let first = keeper.next().expect("the first record is written at once");
        assert_eq!(first.record.duration_ms, 1);
        assert_eq!(first.record.meta["status"], "running");
        assert!(!first.last);

        // Two more arrive while that write is in progress.
        keeper.changed(record(2));
        keeper.changed(record(3));
        assert_eq!(keeper.next(), None, "one write at a time");

        keeper.writing = false;
        let second = keeper.next().expect("the newest is next");
        assert_eq!(second.record.duration_ms, 3, "the one between is skipped");
        keeper.writing = false;
        assert_eq!(keeper.next(), None);
    }

    #[test]
    fn the_final_record_replaces_what_was_waiting_and_nothing_follows_it() {
        let mut keeper = Keeper::default();
        keeper.changed(record(1));
        keeper.next().expect("a write begins");
        keeper.changed(record(2));

        let mut last = record(9);
        last.meta = serde_json::json!({ "status": "completed" });
        keeper.ended(last);
        // A change that was already on its way arrives after the end.
        keeper.changed(record(3));
        assert_eq!(keeper.next(), None, "the write in progress ends first");

        keeper.writing = false;
        let written = keeper.next().expect("the final record");
        assert!(written.last);
        assert_eq!(written.record.duration_ms, 9);
        assert_eq!(written.record.meta["status"], "completed");
        keeper.writing = false;
        assert_eq!(
            keeper.next(),
            None,
            "the late change is not written over it"
        );
    }

    #[test]
    fn a_secret_is_replaced_wherever_it_stands_and_the_json_stays_whole() {
        let secrets = vec![
            "sk-live-0123456789".to_string(),
            "p\"w\\d-with-quotes".to_string(),
            "short".to_string(),
        ];
        let document = serde_json::json!({
            "stdout": "KEY=sk-live-0123456789\nagain sk-live-0123456789",
            "other": "p\"w\\d-with-quotes",
            "kept": "a short word",
        });
        let body = serde_json::to_vec_pretty(&document).expect("json");

        let cleaned = without_secrets(body, &secrets);

        let read: serde_json::Value = serde_json::from_slice(&cleaned).expect("still JSON");
        assert_eq!(read["stdout"], "KEY=[redacted]\nagain [redacted]");
        assert_eq!(read["other"], "[redacted]");
        assert_eq!(read["kept"], "a short word");
    }

    #[test]
    fn a_key_the_person_wrote_into_a_running_turn_is_not_in_the_files() {
        let key = "sk-live-0123456789";
        let folder = tempfile::tempdir().expect("a folder");
        let files = Files {
            record: Some(folder.path().join("turn.json")),
            trajectory: Some(folder.path().join("turn.atif.json")),
            secrets: vec![key.to_string()],
            live: LiveSecrets::default(),
        };
        let mut heard = crate::record::atif::a_round_for_tests();
        let said = format!("use the key {key}");
        heard
            .messages_added
            .push(crate::messages::Message::user(said.as_str()));
        heard.said_meanwhile.push(said);
        let mut record = record(1);
        record.rounds.push(heard);

        let written = write_files(&files, record).expect("written");

        for path in [written.record, written.trajectory] {
            let text = std::fs::read_to_string(path.expect("a file")).expect("read");
            assert!(!text.contains(key), "{text}");
            assert!(text.contains("use the key [redacted]"), "{text}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_under_the_name_it_writes_to_first_is_not_followed() {
        use std::os::unix::fs::PermissionsExt as _;

        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("run.json");
        let first = format!("run.json.{}.partial", std::process::id());
        let first = folder.path().join(first);
        let elsewhere = folder.path().join("elsewhere");
        std::fs::write(&elsewhere, "theirs").expect("a file");
        std::os::unix::fs::symlink(&elsewhere, &first).expect("a link");

        write_whole(&path, "run record", &record(1), &[]).expect("written");

        let text = std::fs::read_to_string(&elsewhere).expect("it is there");
        assert_eq!(text, "theirs");
        assert!(first.symlink_metadata().is_err(), "the link is gone");
        let written = path.symlink_metadata().expect("the record");
        assert!(written.is_file());
        assert_eq!(written.permissions().mode() & 0o777, 0o600);
    }
}
