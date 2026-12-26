//! Writing a run's record to disk.
//!
//! The record itself is the library's [`RunRecord`]: every request, every
//! tool call, timing and cost. This module decides where the file goes and
//! fills in what only the CLI knows — which job ran, how it ended, and the
//! provider, settings and configuration it ran under — so that the file on
//! its own is enough to explain the run and to run it again.
//!
//! The files are written by the library's record writer, while the run goes
//! as well as when it ends, so a run that is killed leaves them as they
//! stood.

use crate::audit::ContextSource;
use crate::cli::runtime::CliRuntime;
use crate::cli::trust::Trust;
use crate::config::ApprovalMode;
use crate::config::CliFileConfig;
use crate::messages::StopReason;
pub(super) use crate::record::writer::{write_whole, Recording, Written};
use crate::record::writer::{Files, LiveSecrets};
use crate::record::RunRecord;
use crate::types::TurnId;
use acton_reactive::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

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
            live: LiveSecrets::of(&rt.ai),
        };
        Some(Self::start(&rt.ai, id, files).await)
    }

    /// Starts a record for one run among many, which the caller reads when
    /// the run is over. `record` is the file it is also written to.
    pub(super) async fn of_one(record: Option<PathBuf>, rt: &CliRuntime) -> Self {
        let files = Files {
            record,
            trajectory: None,
            secrets: rt.record_secrets().await,
            live: LiveSecrets::of(&rt.ai),
        };
        Self::start(&rt.ai, TurnId::new(), files).await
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
            live: LiveSecrets::of(&rt.ai),
        };
        Self::start(&rt.ai, id, files).await
    }
}

/// Where the record of a chat's turn goes.
fn chat_turn_file(directory: &Path, turn: &TurnId) -> PathBuf {
    directory.join(format!("{turn}.json"))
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
        let shelf = crate::record::shelf::shelf(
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
        crate::record::shelf::tidy(shelf).await.said(*limit_mb)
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
    pub(super) async fn last_setup(&self) -> Option<crate::record::Setup> {
        let files = self.files().await;
        for file in files.iter().rev().take(RECORDS_READ_FOR_A_SETUP) {
            let Ok(stored) = tokio::fs::read(file).await else {
                continue;
            };
            if let Some(setup) = crate::record::setup::read(&stored) {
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
