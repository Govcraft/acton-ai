//! What a stored record says of its run besides what its prompts did: which
//! run it was, how it ended, and the provider, settings and configuration
//! it ran under. With it a file on its own is enough to explain the run and
//! to run it again.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::agents::RanAs;
use crate::memory::MemoryTold;
use crate::messages::StopReason;

/// What a run record says about the memory a run used.
///
/// Enough to tell whether two runs were told the same things: the project,
/// which facts, and a fingerprint of the text. The text itself is in the
/// record's first request, as part of the system prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MemoryUse {
    /// The project whose facts were loaded.
    pub project: String,
    /// The IDs of the facts the run was told, in the order they appeared.
    pub facts: Vec<String>,
    /// How many of the project's facts did not fit and were left out.
    pub omitted: usize,
    /// BLAKE3 of the text added to the system prompt, in hex: the same
    /// fingerprint an instruction file gets.
    pub content_hash: String,
    /// Whether the run could change what is saved. `false` for a run that
    /// was only told the facts.
    pub writable: bool,
}

impl MemoryUse {
    /// What a record says of what a run was told.
    #[must_use]
    pub fn of(told: &MemoryTold) -> Self {
        Self {
            project: told.project.clone(),
            facts: told.facts.iter().map(|fact| fact.id.to_string()).collect(),
            omitted: told.left_out,
            content_hash: told.content_hash.clone(),
            writable: told.writable,
        }
    }
}

/// What is known of a run besides what its prompts did.
#[derive(Serialize)]
pub(crate) struct RunMeta<'a> {
    /// The run's id. The audit trail and the lifecycle events carry the
    /// same value as the turn id.
    pub(crate) id: String,
    pub(crate) acton_ai_version: &'static str,
    pub(crate) command: &'static str,
    pub(crate) job: &'a str,
    /// The chat session the run was a turn of, when it was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<&'a str>,
    /// The agent that the turn ran as, for a chat that runs as one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) agent: Option<&'a RanAs>,
    pub(crate) status: RunStatus,
    /// The message the command failed with.
    pub(crate) error: Option<String>,
    pub(crate) stop_reason: Option<StopReason>,
    /// The answer as `--json` reports it: `text`, `value` or `tool_call`.
    pub(crate) answer: Option<serde_json::Value>,
    pub(crate) provider: ProviderMeta,
    pub(crate) settings: Settings,
    pub(crate) input: Input<'a>,
    /// The evaluation trial this run was, when it was one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) eval: Option<EvalRef<'a>>,
    pub(crate) config: ConfigMeta,
    pub(crate) platform: Platform,
}

/// Which trial of an evaluation a run was.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct EvalRef<'a> {
    /// The case's id in its dataset.
    pub(crate) case: &'a str,
    /// Which run of the case, counted from 1.
    pub(crate) trial: usize,
}

/// How the command ended.
#[derive(Serialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunStatus {
    /// The run had not ended when the file was written. A file that still
    /// says so when nobody runs it is of a run that was killed.
    Running,
    Completed,
    Failed,
    /// The person stopped it. Only a turn of an interactive chat ends so.
    Stopped,
    /// Its program ended while it ran. Whoever keeps the turn's conversation
    /// next writes this, in place of [`Running`](Self::Running).
    CutOff,
}

/// The provider the run was addressed to. Each round names the one that
/// actually served it, which failover can make a different one.
#[derive(Serialize)]
pub(crate) struct ProviderMeta {
    pub(crate) name: String,
    #[serde(rename = "type")]
    pub(crate) kind: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) base_url: Option<String>,
}

impl ProviderMeta {
    /// The provider named `name`, as `config` and the runtime know it.
    pub(crate) fn from_config(
        ai: &crate::facade::ActonAI,
        config: &crate::config::ActonAIConfig,
        name: &str,
    ) -> Self {
        let configured = config.providers.get(name);
        Self {
            kind: configured.map(|provider| provider.provider_type.clone()),
            model: ai.provider_model(name),
            base_url: configured.and_then(|provider| provider.base_url.clone()),
            name: name.to_string(),
        }
    }
}

/// The switches that decide what a run may do.
#[derive(Serialize)]
pub(crate) struct Settings {
    pub(crate) max_tool_rounds: usize,
    pub(crate) workspace: PathBuf,
    pub(crate) approval: crate::config::ApprovalMode,
    pub(crate) sandbox: bool,
    /// The `AGENTS.md` files that joined the system prompt: path and
    /// content hash. Their text is in the first message.
    pub(crate) instruction_files: Vec<crate::audit::ContextSource>,
    /// The project's saved facts that joined the system prompt: which
    /// project, which facts and a hash of the text. Their text is in the
    /// first message. Absent for a run that was told none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory: Option<MemoryUse>,
    /// Whether the chat keeps what its turns' tools returned, so that
    /// later turns are sent it. Absent for a run that is not a chat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_history: Option<bool>,
}

/// What the operator fed the job.
#[derive(Serialize)]
pub(crate) struct Input<'a> {
    pub(crate) params: BTreeMap<&'a str, &'a str>,
    pub(crate) stdin: Option<&'a str>,
}

/// The configuration in force, credentials removed.
#[derive(Serialize)]
pub(crate) struct ConfigMeta {
    /// The config file that was loaded, when one was.
    pub(crate) file: Option<PathBuf>,
    /// The whole configuration after `--set` and `--unset`, as
    /// `acton-ai config --json` prints it.
    pub(crate) effective: crate::config::ActonAIConfig,
}

#[derive(Serialize)]
pub(crate) struct Platform {
    pub(crate) os: &'static str,
    pub(crate) arch: &'static str,
}

impl Platform {
    pub(crate) const fn current() -> Self {
        Self {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
        }
    }
}
