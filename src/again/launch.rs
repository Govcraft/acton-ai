//! A runtime for one run, set apart from the conversation it is made
//! beside.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mti::prelude::*;
use serde_json::Value;

use super::files::FilesCopy;
use super::{RunSet, RunsConfig, SentWith, ToolsRun};
use crate::agents::RanAs;
use crate::case::text_of;
use crate::config::{redact, ActonAIConfig, ApprovalMode, ToolPolicyFileConfig};
use crate::facade::ActonAI;
use crate::job::rules::live_tools;
use crate::llm::SamplingParams;
use crate::policy::{ApprovalDecision, ToolInvocation};
use crate::providers::ProviderInfo;
use crate::record::RunRecord;
use crate::safe_defaults::{refuse_changes, ApprovalInForce, SafeDefaults};

/// What the probe prints when its write was refused.
const WRITE_REFUSED: &str = "acton-ai-probe:refused";

/// What a turn was sent besides its conversation, read from its record, so
/// that it can be sent again the same way. `None` is what the record does
/// not hold.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Sent {
    /// The whole system prompt: the operator's text with everything the
    /// front end added to it, the date included. Empty when none was sent.
    pub(super) system: Option<String>,
    /// Every sampling setting of the turn's first request. A setting that
    /// is unset here was not sent.
    pub(super) sampling: Option<SamplingParams>,
    /// The most tool rounds the turn could take.
    pub(super) max_rounds: Option<usize>,
    /// The agent it ran as.
    pub(super) agent: Option<RanAs>,
}

impl Sent {
    /// What the turn that `record` is of was sent.
    pub(super) fn of(record: &RunRecord) -> Self {
        let first = record
            .rounds
            .first()
            .and_then(|round| serde_json::to_value(round).ok());
        Self::read(&record.meta, first.as_ref())
    }

    /// The same from the record's parts: what is known of the turn, and its
    /// first request.
    ///
    /// A turn that reached no model has no request, so its record holds
    /// neither a prompt nor settings. Settings with a credential replaced
    /// in them are not what was sent, and count as not on record.
    fn read(meta: &Value, first: Option<&Value>) -> Self {
        let max_rounds = meta["settings"]["max_tool_rounds"]
            .as_u64()
            .and_then(|rounds| usize::try_from(rounds).ok());
        let agent = RanAs::of_meta(meta);
        let Some(first) = first else {
            return Self {
                max_rounds,
                agent,
                ..Self::default()
            };
        };
        let system = first["messages_added"]
            .as_array()
            .filter(|_| first["messages_carried"].as_u64() == Some(0))
            .map(|messages| {
                messages
                    .iter()
                    .filter(|message| message["role"].as_str() == Some("system"))
                    .map(|message| text_of(&message["content"]))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            });
        let sampling = match &first["sampling"] {
            Value::Null => Some(SamplingParams::default()),
            sent if sent.to_string().contains(redact::REDACTED) => None,
            sent => serde_json::from_value(sent.clone()).ok(),
        };
        Self {
            system,
            sampling,
            max_rounds,
            agent,
        }
    }
}

/// What the runs of one set ask, what they send, and where they write.
#[derive(Debug, Clone)]
pub(super) struct Side {
    /// The provider the runs ask, as the plan shows it.
    pub(super) provider: ProviderInfo,
    pub(super) sent: Sent,
    /// The folder the runs write to.
    pub(super) folder: PathBuf,
}

/// What every run of a plan is launched from.
pub(super) struct Launch {
    /// The runtime the runs are made beside.
    pub(super) ai: ActonAI,
    pub(super) how: Arc<RunsConfig>,
    /// The runs that are sent the turn as it is recorded.
    pub(super) recorded: Side,
    /// The runs that are sent it as a chat is set now, in a compared plan.
    pub(super) now: Option<Side>,
    /// The system prompt when the record holds none.
    pub(super) system: Option<String>,
    /// The built-in tools the conversation is offered.
    pub(super) offered: Vec<&'static str>,
    /// The conversation's workspace.
    pub(super) workspace: PathBuf,
    /// Whether each run gets a copy of the workspace.
    pub(super) copies: bool,
    pub(super) tools: ToolsRun,
}

impl Side {
    /// Whether `ai` asks what the person was shown in the plan.
    fn is_asked_by(&self, ai: &ActonAI) -> bool {
        let asks = ai.provider_info(&self.provider.name);
        asks.is_some_and(|asks| {
            asks.model == self.provider.model && asks.location == self.provider.location
        })
    }
}

/// One run's runtime, on its own copy of the files.
pub(super) struct Launched {
    pub(super) ai: ActonAI,
    /// The configuration it was launched from.
    pub(super) config: ActonAIConfig,
    /// The folder its tools work in.
    pub(super) workspace: PathBuf,
    /// The copy, which is removed when this is dropped.
    copy: Option<FilesCopy>,
}

impl Launched {
    /// Takes the runtime down, and the copy with it.
    pub(super) async fn end(self) {
        if let Err(error) = self.ai.shutdown().await {
            tracing::debug!(%error, "a run's runtime did not stop cleanly");
        }
        drop(self.copy);
    }
}

impl From<&SentWith> for Sent {
    /// All of it is known, so none of it is `None`.
    fn from(next: &SentWith) -> Self {
        Self {
            system: Some(next.system.clone().unwrap_or_default()),
            sampling: Some(next.sampling.clone()),
            max_rounds: Some(next.max_tool_rounds),
            agent: next.agent.clone(),
        }
    }
}

impl Launch {
    /// The side of the runs in `set`.
    pub(super) fn side(&self, set: RunSet) -> &Side {
        match (set, &self.now) {
            (RunSet::Now, Some(now)) => now,
            _ => &self.recorded,
        }
    }

    /// How the runs' tools will be ruled on. Makes one copy and one runtime
    /// to find out, where running unasked is possible at all.
    pub(super) async fn how_tools_run(&self) -> ToolsRun {
        if self.changes_are_refused().await {
            ToolsRun::Refused
        } else if self.has_allowlist() {
            ToolsRun::Allowlist
        } else if self.ai.sandbox_config().is_none() {
            ToolsRun::NoSandbox
        } else if self.copies && self.keeps_commands_to_a_copy().await {
            ToolsRun::Unasked
        } else {
            ToolsRun::Unproven
        }
    }

    fn has_allowlist(&self) -> bool {
        self.ai
            .tool_policy()
            .is_some_and(|policy| policy.allowlist().is_some())
    }

    /// Whether the person has the conversation refuse changes. That comes
    /// before any list of tools, so it holds for the runs too.
    async fn changes_are_refused(&self) -> bool {
        match self.ai.approvals() {
            Some(approvals) => approvals.mode().await == Some(ApprovalMode::Deny),
            None => self.ai.approval_in_force() == ApprovalInForce::ChangesRefused,
        }
    }

    /// Whether a command in a run's own sandbox, started in a run's copy,
    /// is refused a write in the person's real workspace.
    ///
    /// Only proof counts. The command has to have run to its end and
    /// reported the refusal itself, and the file must not be there
    /// afterwards. A probe that could not start, timed out or said anything
    /// else proves nothing.
    async fn keeps_commands_to_a_copy(&self) -> bool {
        let probe = match self.launch(RunSet::Recorded, None).await {
            Ok(probe) => probe,
            Err(why) => {
                tracing::debug!(why, "the sandbox could not be tried");
                return false;
            }
        };
        let target = self
            .workspace
            .join(format!(".acton-ai-{}", "probe".create_type_id::<V7>()));
        // A refusal is the sandbox's doing only where the write would
        // otherwise go through. In a folder the person cannot write in
        // themselves, it would be refused with no sandbox at work.
        let refused = can_write(&target).await
            && match probe.ai.sandboxed_execution() {
                Some(sandbox) => write_is_refused(&sandbox, &probe.workspace, &target).await,
                None => false,
            };
        probe.end().await;
        // Whatever the command said, a file that is there was written.
        let written = tokio::fs::try_exists(&target).await.unwrap_or(true);
        if written {
            let _ = tokio::fs::remove_file(&target).await;
        }
        refused && !written
    }

    /// A runtime for one run of `set`, and its copy of the files when it has one.
    /// `number` is `None` for the probe, which calls no model. Fails with
    /// why, in the words of what failed.
    pub(super) async fn launch(
        &self,
        set: RunSet,
        number: Option<usize>,
    ) -> Result<Launched, String> {
        let side = self.side(set);
        let copy = if self.copies {
            let copy = FilesCopy::of(&self.workspace)
                .await
                .map_err(|why| format!("no copy of the files: {why}"))?;
            let inner = &self.ai.inner;
            let closed = [&inner.kept_out[..], &inner.shielded[..]].concat();
            copy.leave_out(&closed)
                .await
                .map_err(|why| format!("no copy of the files: {why}"))?;
            Some(copy)
        } else {
            None
        };
        let workspace = copy.as_ref().map_or_else(
            || self.workspace.clone(),
            |copy| copy.workspace().to_path_buf(),
        );
        // Asked again for each run: the person can have the conversation
        // refuse changes while its runs are out.
        let refuses = self.changes_are_refused().await;
        let config = self.config(side, refuses);
        // Only a copy that was shown to hold its commands has any.
        let unasked = copy.is_some() && self.tools == ToolsRun::Unasked && !refuses;

        let parent = &self.ai;
        let mut builder = ActonAI::builder().app_name("acton-ai");
        if let Some(adds) = &self.how.adds {
            builder = adds(builder);
        }
        // The conversation's own sandbox, where the application gave it to
        // the builder. Without the folders it may write in.
        if let (None, Some(sandbox)) = (&config.sandbox, parent.sandbox_config()) {
            let mut sandbox = sandbox.clone();
            sandbox.read_write_paths.clear();
            builder = builder.with_process_sandbox_config(sandbox);
        }
        let mut defaults =
            SafeDefaults::new(&workspace).builtin_tools(self.offered.iter().copied());
        if unasked {
            defaults = defaults.ask(approve_what_a_copy_holds);
        }
        builder = builder
            .with_safe_defaults(config.clone(), defaults)
            .map_err(|error| error.to_string())?
            .default_provider(&side.provider.name)
            // What the turn was sent is laid over what the provider was
            // started with.
            .sampling_stays()
            // The person was told whom the runs ask.
            .no_stand_ins()
            .spend_on(parent)
            .with_prices_of(parent);
        if let Some(file) = &self.how.file {
            builder = builder.config_file(file);
        }
        for folder in &parent.inner.kept_out {
            builder = builder.keep_tools_out_of(folder);
        }
        for folder in &parent.inner.shielded {
            builder = builder.shield_from_tools(folder);
        }
        for path in &parent.inner.unwritable {
            builder = builder.keep_tools_from_changing(path);
        }
        for folder in &parent.inner.also_read {
            builder = builder.tools_also_read(folder);
        }
        // A shell command that is refused reads nothing. One that runs
        // unasked is held back by the sandbox or not at all.
        builder = builder.shell_asked_each_time(!unasked && !self.has_allowlist());
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let Some(chatgpt) = parent.chatgpt() {
            builder = builder.chatgpt_service(chatgpt.clone());
        }
        #[cfg(feature = "otel")]
        if parent.inner.telemetry.is_some() {
            builder = builder.telemetry_from_globals();
        }
        // A trail has one writer, and the conversation's runtime is it. A
        // run's calls go in a trail of its own, beside its record.
        if let (Some(trail), Some(number)) = (parent.audit_config(), number) {
            let file = side.folder.join("audit").join(format!("t{number}.jsonl"));
            builder = builder.audit(trail.moved_to(file));
        }
        let ai = builder.launch().await.map_err(|error| error.to_string())?;
        if !side.is_asked_by(&ai) {
            let _ = ai.shutdown().await;
            return Err(format!(
                "the provider {} is not the one in the plan any more",
                side.provider.name
            ));
        }
        Ok(Launched {
            ai,
            config,
            workspace,
            copy,
        })
    }

    /// The configuration of one run: the conversation's, without what acts
    /// outside the copy and what one process can have only once.
    fn config(&self, side: &Side, refuses: bool) -> ActonAIConfig {
        let mut config = self.how.config.clone();
        config.mcp_servers.clear();
        config.skills = None;
        // A run is never taken up again.
        config.checkpoint = None;
        config.introspection = None;
        config.telemetry = None;
        config.audit = None;
        config.tool_policy = Some(self.rules());
        // A folder the person lets the conversation's commands write in is
        // one of their own. Several unattended runs are not let into it.
        if let Some(paths) = config
            .sandbox
            .as_mut()
            .and_then(|sandbox| sandbox.paths.as_mut())
        {
            paths.read_write.clear();
        }
        // Nobody is asked, so of the conversation's mode only a `deny`
        // means anything here. It refuses what is on a list too.
        config.cli.get_or_insert_with(Default::default).approval =
            refuses.then_some(ApprovalMode::Deny);
        config.priced_as_in(&self.ai);
        if side.sent.sampling.is_some() {
            // The record's settings are all the turn was sent with. A
            // default the provider has got since, or that the person had
            // taken out, would be laid under them.
            for provider in config.providers.values_mut() {
                provider.clear_sampling();
                for own in provider.models.values_mut() {
                    own.clear_sampling();
                }
            }
        }
        config
    }

    /// The rules for tools that are in force in the conversation, without
    /// the tools whose answers change from day to day. What asks its person
    /// is no part of them.
    fn rules(&self) -> ToolPolicyFileConfig {
        let mut rules = ToolPolicyFileConfig::default();
        if let Some(parent) = self.ai.tool_policy() {
            rules.allow = parent.allowlist().map(<[String]>::to_vec);
            rules.deny = parent.denylist().to_vec();
            rules.per_turn_caps = parent.caps().clone();
        }
        let (_, refused) = live_tools(&[]);
        rules.deny.extend(refused.into_iter().map(str::to_string));
        rules
    }
}

/// The ruling for a run whose sandbox was shown to hold it to its copy: the
/// built-in tools that act on files run. `web_fetch` does not, since no
/// sandbox here holds back a request to a server.
async fn approve_what_a_copy_holds(call: ToolInvocation) -> ApprovalDecision {
    let holds = call.tool_name != "web_fetch"
        && crate::tools::builtins::BuiltinTools::available().contains(&call.tool_name.as_str());
    if holds {
        ApprovalDecision::Approve
    } else {
        refuse_changes(call).await
    }
}

/// Whether this process, outside any sandbox, can make the file `target`
/// and take it away again.
async fn can_write(target: &Path) -> bool {
    tokio::fs::write(target, b"").await.is_ok() && tokio::fs::remove_file(target).await.is_ok()
}

/// Has a command started in `from` try to make the file `target`, and says
/// whether it ran to its end and reported that it could not.
async fn write_is_refused(
    sandbox: &crate::tools::sandbox::SandboxedExecution,
    from: &Path,
    target: &Path,
) -> bool {
    let quoted = target.to_string_lossy().replace('\'', "'\\''");
    let command = format!(
        "if ( : > '{quoted}' ) 2>/dev/null; then rm -f -- '{quoted}'; \
         echo acton-ai-probe:written; else echo {WRITE_REFUSED}; fi"
    );
    let answer = sandbox
        .execute_in(
            Some(from),
            "bash",
            serde_json::json!({ "command": command, "timeout": 10 }),
        )
        .await;
    answer.is_ok_and(|response| {
        response.get("success").and_then(Value::as_bool) == Some(true)
            && response
                .get("stdout")
                .and_then(Value::as_str)
                .is_some_and(|out| out.lines().any(|line| line.trim() == WRITE_REFUSED))
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn what_a_turn_was_sent_with_is_read_from_its_first_request() {
        let sent = |messages: Value, sampling: Value| {
            Sent::read(
                &json!({ "settings": { "max_tool_rounds": 5 } }),
                Some(&json!({
                    "messages_carried": 0,
                    "messages_added": messages,
                    "sampling": sampling,
                })),
            )
        };
        let asked = json!([
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Hi" }
        ]);

        let whole = sent(asked.clone(), json!({ "temperature": 0.3 }));
        assert_eq!(whole.system.as_deref(), Some("Be brief."));
        assert_eq!(
            whole.sampling.and_then(|sampling| sampling.temperature),
            Some(0.3)
        );
        assert_eq!(whole.max_rounds, Some(5));

        // A request with no settings and no prompt was sent without them,
        // which is on record.
        let bare = sent(json!([{ "role": "user", "content": "Hi" }]), Value::Null);
        assert_eq!(bare.system.as_deref(), Some(""));
        assert_eq!(bare.sampling, Some(SamplingParams::default()));

        // A replaced credential is not what was sent, and a turn that
        // reached no model sent nothing.
        let replaced = sent(asked, json!({ "extra_body": { "token": "[redacted]" } }));
        assert_eq!(replaced.sampling, None);
        assert_eq!(Sent::read(&Value::Null, None), Sent::default());
    }

    #[tokio::test]
    async fn a_folder_the_person_cannot_write_in_proves_nothing_about_the_sandbox() {
        let dir = tempfile::tempdir().expect("a temp dir");
        // Where the person can write, the test file is made and removed.
        let open = dir.path().join(".acton-ai-probe");
        assert!(can_write(&open).await);
        assert!(!open.exists());

        // A read-only folder, for whoever the tests run as: nothing can be
        // made under a path that is a file. A refusal there would say
        // nothing about a sandbox, so the proof is not attempted.
        let closed = dir.path().join("closed");
        std::fs::write(&closed, b"").expect("written");
        assert!(!can_write(&closed.join(".acton-ai-probe")).await);
    }
}
