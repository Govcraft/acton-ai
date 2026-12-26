//! Writing a run's record to disk.
//!
//! The record itself is the library's [`RunRecord`]: every request, every
//! tool call, timing and cost. This module decides where the file goes and
//! fills in what only the CLI knows — which job ran, how it ended, and the
//! provider, settings and configuration it ran under — so that the file on
//! its own is enough to explain the run and to run it again.
//!
//! The files are written while the run goes as well as when it ends, by one
//! actor that owns them, so a run that is killed leaves them as they stood.

use crate::audit::ContextSource;
use crate::cli::error::CliError;
use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::config::ApprovalMode;
use crate::config::CliFileConfig;
use crate::messages::StopReason;
use crate::record::{RecordChanged, RunRecord, RunRecorder};
use crate::types::TurnId;
use acton_reactive::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A record being kept for one run.
pub(super) struct Recording {
    /// What the prompt writes into.
    pub(super) recorder: RunRecorder,
    /// The run's identity, which is also its turn's.
    pub(super) id: TurnId,
    /// The actor that owns the run's files.
    keeper: ActorHandle,
}

/// The files a finished run left behind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Written {
    /// The run record.
    pub(super) record: Option<PathBuf>,
    /// The ATIF trajectory.
    pub(super) trajectory: Option<PathBuf>,
}

impl Written {
    /// One line per file, for the terminal.
    pub(super) fn lines(&self) -> Vec<String> {
        [("record", &self.record), ("trajectory", &self.trajectory)]
            .into_iter()
            .filter_map(|(what, path)| {
                path.as_ref()
                    .map(|path| format!("{what}: {}", path.display()))
            })
            .collect()
    }
}

/// How long the final write may take before the command gives up on it.
/// A record of a long run with large tool results is a large file.
const LONGEST_FINAL_WRITE: Duration = Duration::from_secs(300);

impl Recording {
    /// Starts a record when a flag or the config asks for one.
    ///
    /// A flag wins and is read relative to the current directory. The
    /// config's path is relative to the config file, like every other path
    /// in it. A directory receives one record per run, named so that a
    /// plain listing sorts by time. The trajectory is always a single file.
    pub(super) async fn plan(
        record: Option<&Path>,
        trajectory: Option<&Path>,
        cli: Option<&CliFileConfig>,
        config_dir: &Path,
        job: &str,
        rt: &CliRuntime,
    ) -> Option<Self> {
        let target = match (record, cli.and_then(|cli| cli.record.as_deref())) {
            (Some(path), _) => Some(path.to_path_buf()),
            (None, Some(path)) => Some(config_dir.join(path)),
            (None, None) => None,
        };
        if target.is_none() && trajectory.is_none() {
            return None;
        }
        let id = TurnId::new();
        let record = target.map(|target| {
            if names_a_directory(&target) {
                target.join(file_name(job, &id))
            } else {
                target
            }
        });
        let files = Files {
            record,
            trajectory: trajectory.map(Path::to_path_buf),
            secrets: rt.record_secrets().await,
            live: rt.live_secrets(),
        };
        Some(Self {
            recorder: rt.ai.record_run().await,
            id,
            keeper: keeper(&mut rt.ai.runtime().clone(), files).await,
        })
    }

    /// Starts a record for one run among many, which the caller reads when
    /// the run is over. `record` is the file it is also written to.
    pub(super) async fn of_one(record: Option<PathBuf>, rt: &CliRuntime) -> Self {
        let files = Files {
            record,
            trajectory: None,
            secrets: rt.record_secrets().await,
            live: rt.live_secrets(),
        };
        Self {
            recorder: rt.ai.record_run().await,
            id: TurnId::new(),
            keeper: keeper(&mut rt.ai.runtime().clone(), files).await,
        }
    }

    /// Starts the record of one turn of an interactive chat, in a file of
    /// its own under `directory`. The turn takes the record's id, and the
    /// file takes the turn's: an id sorts by when it was made, so the files
    /// of a conversation list in the order its turns ran.
    pub(super) async fn of_chat_turn(directory: &Path, rt: &CliRuntime) -> Self {
        let id = TurnId::new();
        let files = Files {
            record: Some(chat_turn_file(directory, &id)),
            trajectory: None,
            secrets: rt.record_secrets().await,
            live: rt.live_secrets(),
        };
        Self {
            recorder: rt.ai.record_run().await,
            id,
            keeper: keeper(&mut rt.ai.runtime().clone(), files).await,
        }
    }

    /// Has the files written while the run goes, not only when it ends.
    ///
    /// From here on, each request, reply and tool call is followed by the
    /// record so far being written to the files, described by `meta`. A run
    /// that is killed, by a task timeout for instance, then leaves its
    /// record and trajectory as they stood, with the status still `running`.
    pub(super) async fn keep_as_it_goes(&self, meta: &RunMeta<'_>) {
        match serde_json::to_value(meta) {
            Ok(meta) => {
                self.keeper.send(Describe { meta }).await;
                self.recorder.watch(&self.keeper).await;
            }
            Err(error) => tracing::debug!(%error, "the running run could not be described"),
        }
    }

    /// Takes the record, complete or not, and writes the files that were
    /// asked for. Returns where they went.
    ///
    /// A run that never reached a model has a record and no trajectory.
    pub(super) async fn finish(self, meta: &RunMeta<'_>) -> Result<Written, CliError> {
        self.finish_and_keep(meta).await.map(|(written, _)| written)
    }

    /// [`finish`](Self::finish), handing back the record as well.
    pub(super) async fn finish_and_keep(
        self,
        meta: &RunMeta<'_>,
    ) -> Result<(Written, RunRecord), CliError> {
        let taken = self.take(meta).await?;
        let record = taken.record.clone();
        let written = taken.keep(LONGEST_FINAL_WRITE).await?;
        Ok((written, record))
    }

    /// Takes the record, complete or not, without writing it yet.
    ///
    /// This is the half of finishing that never waits on a disk. A caller
    /// with a person waiting reads the record here, says what it has to
    /// say, and then has the files written with [`Taken::keep`].
    pub(super) async fn take(self, meta: &RunMeta<'_>) -> Result<Taken, CliError> {
        let Self {
            recorder, keeper, ..
        } = self;
        // Every change the recorder passed on is in the keeper's mailbox by
        // the time this returns, so the final record is handled last.
        let record = match recorder.finish().await {
            Err(error) => Err(CliError::request(format!(
                "could not read the run record: {error}"
            ))),
            Ok(mut record) => match serde_json::to_value(meta) {
                Err(error) => Err(CliError::request(format!(
                    "could not describe the run: {error}"
                ))),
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
                let setups = crate::cli::setup::attach(&mut record);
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

/// Where the record of a chat's turn goes.
fn chat_turn_file(directory: &Path, turn: &TurnId) -> PathBuf {
    directory.join(format!("{turn}.json"))
}

/// A finished run's record, read and not yet written.
pub(super) struct Taken {
    /// The record as it will be written.
    pub(super) record: RunRecord,
    /// The setups the run was made with: the provider it first asked, then
    /// any that took over. Empty when no request was sent.
    pub(super) setups: Vec<crate::cli::setup::Setup>,
    keeper: ActorHandle,
}

impl Taken {
    /// Writes the files that were asked for and returns where they went.
    /// Gives up after `limit`: what the keeper wrote as the run went is
    /// then what is on disk.
    pub(super) async fn keep(self, limit: Duration) -> Result<Written, CliError> {
        let Self { record, keeper, .. } = self;
        let kept = match keeper.ask_with_timeout(Keep { record }, limit).await {
            Ok(Kept { written }) => written.map_err(CliError::request),
            Err(error) => Err(CliError::request(format!(
                "could not write the run record: {error}"
            ))),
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
        sampling.extra_body = crate::cli::commands::config::scrub_extra_body(&sampling.extra_body);
    }
}

/// Where a run's files go, and what must not go into them.
#[derive(Debug, Clone, Default)]
struct Files {
    record: Option<PathBuf>,
    trajectory: Option<PathBuf>,
    /// The API keys the run's providers are called with. A shell command
    /// can print one, and its output is part of the record.
    secrets: Vec<String>,
    /// Asked again before each write, for a token renewed since. What it
    /// answers is added to `secrets`, so a token that was replaced stays
    /// on the list.
    live: crate::cli::runtime::LiveSecrets,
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
    written: Result<Written, String>,
}

/// A write ended.
#[acton_message]
struct Wrote {
    written: Result<Written, String>,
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
            .unwrap_or_else(|error| Err(format!("the write did not finish: {error}")));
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
fn write_files(files: &Files, mut record: RunRecord) -> Result<Written, String> {
    scrub(&mut record);
    // Every record that is written names what its run was made with, the
    // one left by a run that was killed too.
    crate::cli::setup::attach(&mut record);

    let mut written = Written::default();
    if let Some(path) = &files.record {
        write_whole(path, "run record", &record, &files.secrets)
            .map_err(|error| error.to_string())?;
        written.record = Some(path.clone());
    }
    if let (Some(path), Some(trajectory)) = (&files.trajectory, record.to_atif()) {
        write_whole(path, "trajectory", &trajectory, &files.secrets)
            .map_err(|error| error.to_string())?;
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
pub(super) fn write_whole(
    path: &Path,
    what: &str,
    value: &impl Serialize,
    secrets: &[String],
) -> Result<(), CliError> {
    let failed = |error: &dyn std::fmt::Display| {
        CliError::request(format!(
            "could not write the {what} to '{}': {error}",
            path.display()
        ))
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

/// Writes a file that only its owner can read.
///
/// A record holds everything the run saw: prompts, file contents, command
/// output. On a shared machine that is not for other accounts to read, so
/// the file does not take the looser mode a new file usually gets.
fn write_private(path: &Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    // A file left behind by an earlier attempt keeps the mode it had.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(body)
}

/// An existing directory, or a path written like one.
fn names_a_directory(path: &Path) -> bool {
    path.is_dir()
        || path
            .as_os_str()
            .to_string_lossy()
            .ends_with(std::path::MAIN_SEPARATOR)
        || path.as_os_str().to_string_lossy().ends_with('/')
}

/// `20261225T101500Z-<job>-<id>.json`: sorts by time, says what ran, and
/// cannot collide with a run that started in the same second.
fn file_name(job: &str, id: &TurnId) -> String {
    let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let job: String = job
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let id = id.to_string();
    let short = &id[id.len().saturating_sub(8)..];
    format!("{stamp}-{job}-{short}.json")
}

/// What the CLI knows about a run that the prompt loop does not.
#[derive(Serialize)]
pub(super) struct RunMeta<'a> {
    /// The run's id. The audit trail and the lifecycle events carry the
    /// same value as the turn id.
    pub(super) id: String,
    pub(super) acton_ai_version: &'static str,
    pub(super) command: &'static str,
    pub(super) job: &'a str,
    /// The chat session the run was a turn of, when it was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) session: Option<&'a str>,
    pub(super) status: RunStatus,
    /// The message the command failed with.
    pub(super) error: Option<String>,
    pub(super) stop_reason: Option<StopReason>,
    /// The answer as `--json` reports it: `text`, `value` or `tool_call`.
    pub(super) answer: Option<serde_json::Value>,
    pub(super) provider: ProviderMeta,
    pub(super) settings: Settings,
    pub(super) input: Input<'a>,
    /// The evaluation trial this run was, when it was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) eval: Option<EvalRef<'a>>,
    pub(super) config: ConfigMeta,
    pub(super) platform: Platform,
}

/// Which trial of an evaluation a run was.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct EvalRef<'a> {
    /// The case's id in its dataset.
    pub(super) case: &'a str,
    /// Which run of the case, counted from 1.
    pub(super) trial: usize,
}

/// How the command ended.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub(super) enum RunStatus {
    /// The run had not ended when the file was written. A file that still
    /// says so is of a run that was killed.
    Running,
    Completed,
    Failed,
    /// The person stopped it. Only a turn of an interactive chat ends so.
    Stopped,
}

/// The provider the run was addressed to. Each round names the one that
/// actually served it, which failover can make a different one.
#[derive(Serialize)]
pub(super) struct ProviderMeta {
    name: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
}

/// The switches that decide what a run may do.
#[derive(Serialize)]
pub(super) struct Settings {
    max_tool_rounds: usize,
    workspace: PathBuf,
    approval: crate::config::ApprovalMode,
    sandbox: bool,
    /// The `AGENTS.md` files that joined the system prompt: path and
    /// content hash. Their text is in the first message.
    instruction_files: Vec<ContextSource>,
    /// The project's saved facts that joined the system prompt: which
    /// project, which facts and a hash of the text. Their text is in the
    /// first message. Absent for a run that was told none.
    #[serde(skip_serializing_if = "Option::is_none")]
    memory: Option<crate::cli::project_memory::MemoryUse>,
    /// Whether the chat keeps what its turns' tools returned, so that
    /// later turns are sent it. Absent for a run that is not a chat.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_history: Option<bool>,
}

/// What the operator fed the job.
#[derive(Serialize)]
pub(super) struct Input<'a> {
    pub(super) params: BTreeMap<&'a str, &'a str>,
    pub(super) stdin: Option<&'a str>,
}

/// The configuration in force, credentials removed.
#[derive(Serialize)]
pub(super) struct ConfigMeta {
    /// The config file that was loaded, when one was.
    file: Option<PathBuf>,
    /// The whole configuration after `--set` and `--unset`, as
    /// `acton-ai config --json` prints it.
    effective: crate::config::ActonAIConfig,
}

#[derive(Serialize)]
pub(super) struct Platform {
    os: &'static str,
    arch: &'static str,
}

/// How many of a conversation's newest records are read for the setup of
/// its last turn.
const RECORDS_READ_FOR_A_SETUP: usize = 4;

/// How long a one-shot message waits for its record's last write. Nothing
/// is on screen to hold up, and the process ends right after.
const ONE_SHOT_WRITE_WAIT: Duration = Duration::from_secs(30);

/// Keeps a record of each turn of an interactive chat.
///
/// A turn of a chat is a run like any other: the same record, in a file of
/// its own, written by the same keeper as it goes. What differs is what the
/// CLI knows about it, which is the session it belongs to.
pub(super) struct ChatRecords<'a> {
    pub(super) rt: &'a CliRuntime,
    pub(super) trust: &'a Trust,
    /// Where the turns' files go: one directory per conversation.
    pub(super) directory: PathBuf,
    pub(super) session: &'a str,
    pub(super) config_file: Option<&'a Path>,
    /// The project memory the chat's turns are told, when they are.
    pub(super) memory: Option<crate::cli::project_memory::MemoryUse>,
    /// Whether the chat keeps what its turns' tools returned.
    pub(super) tool_history: bool,
    /// What removes the oldest records once they take too much room, and
    /// the most they may take, in MiB. `None` when there is no limit.
    pub(super) shelf: Option<(ActorHandle, u64)>,
}

/// How a turn of a chat ended.
pub(super) enum ChatTurnEnd<'a> {
    Answered(&'a crate::stream::CollectedResponse),
    Failed(&'a crate::error::ActonAIError),
    Stopped,
}

impl ChatRecords<'_> {
    /// Starts the record of the turn that `message` opens. The file is
    /// written as the turn goes, so a chat that is killed leaves it.
    /// `files` are the instruction files the message goes out with.
    pub(super) async fn begin(&self, message: &str, files: &[ContextSource]) -> Recording {
        let recording = Recording::of_chat_turn(&self.directory, self.rt).await;
        let approval = self.approval().await;
        recording
            .keep_as_it_goes(&self.meta(&recording.id, message, None, approval, files))
            .await;
        recording
    }

    /// Ends the record of a turn that nothing draws, as a one-shot `chat
    /// -m` makes, and keeps it within the limit. Returns what there is to
    /// tell the person: that the record could not be kept, or that older
    /// ones were removed for it. A record that was kept says nothing.
    pub(super) async fn finish(
        &self,
        recording: Recording,
        message: &str,
        outcome: &Result<crate::stream::CollectedResponse, crate::error::ActonAIError>,
    ) -> Vec<String> {
        let end = match outcome {
            Ok(response) => ChatTurnEnd::Answered(response),
            Err(failure) => ChatTurnEnd::Failed(failure),
        };
        let approval = self.approval().await;
        let files = self.rt.context_sources();
        let meta = self.meta(&recording.id, message, Some(&end), approval, &files);
        let kept = match recording.take(&meta).await {
            Ok(taken) => taken.keep(ONE_SHOT_WRITE_WAIT).await.map(|_| ()),
            Err(error) => Err(error),
        };
        match kept {
            Ok(()) => self.make_room().await.into_iter().collect(),
            Err(error) => vec![format!("This turn's record was not kept: {error}")],
        }
    }

    /// The conversation's last recorded turn, with the file it is in, for
    /// a chat that is taken up again or opened after a one-shot message.
    /// `None` when no record can be read.
    pub(super) async fn last_record(&self) -> Option<(TurnId, RunRecord, PathBuf)> {
        let file = self.files().await.pop()?;
        let turn: TurnId = file.file_stem()?.to_str()?.parse().ok()?;
        let stored = tokio::fs::read(&file).await.ok()?;
        let record: RunRecord = serde_json::from_slice(&stored).ok()?;
        Some((turn, record, file))
    }

    /// The conversation's record files, oldest first. A turn's id sorts by
    /// when the turn began, and names its file.
    async fn files(&self) -> Vec<PathBuf> {
        let mut files = Vec::new();
        let Ok(mut entries) = tokio::fs::read_dir(&self.directory).await else {
            return files;
        };
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "json")
            {
                files.push(path);
            }
        }
        files.sort();
        files
    }

    /// How calls are approved now. `/settings` can change it while the
    /// chat runs, and a record states what its turn ran under, so the
    /// desk that rules on the calls is asked, not what the chat started
    /// with.
    pub(super) async fn approval(&self) -> ApprovalMode {
        match self.rt.approvals() {
            Some(approvals) => approvals.mode().await.unwrap_or(self.trust.approval),
            None => self.trust.approval,
        }
    }

    /// Starts what keeps the records of `rt`'s chats within `limit_mb`,
    /// for a chat on the conversation whose records are in `directory`.
    /// Nothing is started for no limit, which is 0.
    pub(super) async fn shelf_for(
        rt: &CliRuntime,
        directory: &Path,
        limit_mb: u64,
    ) -> Option<(ActorHandle, u64)> {
        let root = directory.parent()?.to_path_buf();
        if limit_mb == 0 {
            return None;
        }
        let shelf = crate::cli::turn_shelf::shelf(
            &mut rt.ai.runtime().clone(),
            root,
            directory.to_path_buf(),
            limit_mb,
        )
        .await;
        Some((shelf, limit_mb))
    }

    /// Makes room for the record that was just written, by removing the
    /// oldest records of other conversations when together they take more
    /// than the limit. Returns what to tell the person, when any went.
    pub(super) async fn make_room(&self) -> Option<String> {
        let (shelf, limit_mb) = self.shelf.as_ref()?;
        crate::cli::turn_shelf::tidy(shelf).await.said(*limit_mb)
    }

    /// The file a turn's record is written to.
    pub(super) fn file(&self, turn: &TurnId) -> PathBuf {
        chat_turn_file(&self.directory, turn)
    }

    /// The setup the conversation's last recorded turn was made with, for
    /// a chat that is taken up again.
    ///
    /// A turn's id sorts by when the turn began, so the last file by name
    /// is the last turn. A turn that asked no model names no setup, so a
    /// few files are looked at, and no more: a chat does not wait at its
    /// start on a folder of records.
    pub(super) async fn last_setup(&self) -> Option<crate::cli::setup::Setup> {
        let files = self.files().await;
        for file in files.iter().rev().take(RECORDS_READ_FOR_A_SETUP) {
            let Ok(stored) = tokio::fs::read(file).await else {
                continue;
            };
            if let Some(setup) = crate::cli::setup::read(&stored) {
                return Some(setup);
            }
        }
        None
    }

    /// What the record says of the turn, at whatever point it is written.
    pub(super) fn meta<'a>(
        &'a self,
        id: &TurnId,
        message: &'a str,
        end: Option<&ChatTurnEnd<'_>>,
        approval: ApprovalMode,
        files: &[ContextSource],
    ) -> RunMeta<'a> {
        let (status, error, stop_reason, answer) = match end {
            None => (RunStatus::Running, None, None, None),
            Some(ChatTurnEnd::Answered(response)) => (
                RunStatus::Completed,
                None,
                Some(response.stop_reason),
                Some(serde_json::json!({ "text": response.text })),
            ),
            Some(ChatTurnEnd::Failed(error)) => {
                (RunStatus::Failed, Some(error.to_string()), None, None)
            }
            Some(ChatTurnEnd::Stopped) => (RunStatus::Stopped, None, None, None),
        };
        RunMeta {
            id: id.to_string(),
            acton_ai_version: env!("CARGO_PKG_VERSION"),
            command: "chat",
            job: "chat",
            session: Some(self.session),
            status,
            error,
            stop_reason,
            answer,
            provider: ProviderMeta::of(self.rt, None),
            settings: Settings {
                approval,
                tool_history: Some(self.tool_history),
                instruction_files: files.to_vec(),
                ..Settings::of(
                    self.rt,
                    self.trust,
                    self.rt.ai.default_max_tool_rounds(),
                    self.memory.clone(),
                )
            },
            // The message is the turn's input, as a job's piped text is its
            // run's: `case` reads it from here.
            input: Input {
                params: BTreeMap::new(),
                stdin: Some(message),
            },
            eval: None,
            config: ConfigMeta::of(self.rt, self.config_file),
            platform: Platform::current(),
        }
    }
}

impl ProviderMeta {
    pub(super) fn of(rt: &CliRuntime, requested: Option<&str>) -> Self {
        let name = requested
            .unwrap_or_else(|| rt.ai.default_provider_name())
            .to_string();
        let configured = rt.effective_config().providers.get(&name);
        Self {
            kind: configured.map(|provider| provider.provider_type.clone()),
            model: rt.ai.provider_model(&name).map(str::to_string),
            base_url: configured.and_then(|provider| provider.base_url.clone()),
            name,
        }
    }
}

impl Settings {
    pub(super) fn of(
        rt: &CliRuntime,
        trust: &Trust,
        max_tool_rounds: usize,
        memory: Option<crate::cli::project_memory::MemoryUse>,
    ) -> Self {
        Self {
            max_tool_rounds,
            workspace: trust.workspace.clone(),
            approval: trust.approval,
            sandbox: rt.ai.sandbox_config().is_some(),
            instruction_files: rt.context_sources(),
            memory,
            tool_history: None,
        }
    }
}

impl ConfigMeta {
    pub(super) fn of(rt: &CliRuntime, file: Option<&Path>) -> Self {
        Self {
            // Absolute, so the record still says which file after it has
            // been moved away from the directory the run started in.
            file: file.map(|path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())),
            effective: rt.effective_config().clone(),
        }
    }
}

impl Platform {
    pub(super) const fn current() -> Self {
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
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
    fn a_directory_is_one_that_exists_or_is_written_with_a_trailing_slash() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(names_a_directory(dir.path()));
        assert!(names_a_directory(Path::new("runs/")));
        assert!(!names_a_directory(&dir.path().join("run.json")));
    }

    #[test]
    fn file_names_sort_by_time_and_survive_odd_job_names() {
        let id = TurnId::new();
        let name = file_name("nightly/report v2", &id);
        assert!(name.ends_with(".json"), "{name}");
        assert!(name.contains("-nightly_report_v2-"), "{name}");
        assert_eq!(name.find('T'), Some(8), "{name}");
        assert!(!name.contains('/'), "{name}");
    }
}
