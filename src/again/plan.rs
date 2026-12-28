//! What running a turn again would do, and what it takes to do it.

use std::fmt;
use std::sync::Arc;

use super::launch::{Launch, Sent};
use super::whom::Whom;
use super::{
    files, AgainError, AgainErrorKind, NeedsYes, NotOnRecord, PlanRuns, Reads, RunPlan, RunsConfig,
    ToolsRun, MOST_RUNS,
};
use crate::case::{Case, CaseOptions, ReadCheck};
use crate::config::ApprovalMode;
use crate::facade::ActonAI;
use crate::safe_defaults::ApprovalInForce;
use crate::tools::builtins::BuiltinTools;
use crate::types::{BatchId, ConversationId};
use acton_reactive::prelude::*;

/// The most runs that are out at once.
const AT_ONCE: usize = 3;

/// A plan, with what its runs need.
pub(super) struct Ready {
    pub(super) conversation: ConversationId,
    pub(super) plan: RunPlan,
    pub(super) case: Case,
    pub(super) launch: Launch,
    whom: Whom,
    /// Whether the check is the turn's own, read when the plan was made.
    checked_as_kept: bool,
}

// Not derived: what the runs are launched from holds the providers' keys.
impl fmt::Debug for Ready {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ready")
            .field("conversation", &self.conversation)
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

/// Plans the runs `asked` for. `checked_as_kept` says that their check was
/// read from the turn's.
pub(super) async fn make(
    ai: &ActonAI,
    how: &Arc<RunsConfig>,
    asked: PlanRuns,
    checked_as_kept: bool,
) -> Result<Ready, AgainError> {
    let PlanRuns {
        conversation,
        turn,
        record,
        workspace,
        times,
        expect,
        system,
    } = asked;
    if !(1..=MOST_RUNS).contains(&times) {
        return Err(AgainErrorKind::HowMany {
            asked: times,
            most: MOST_RUNS,
        }
        .into());
    }
    // As recorded: the case is run at once and written nowhere but in the
    // runs' own records, whose writer takes the keys out.
    let mut options = CaseOptions::new()
        .named(turn.to_string())
        .for_running_at_once();
    if let Some(expect) = expect.clone() {
        options = options.checking(expect);
    }
    let made = Case::from_record(&record, options).map_err(AgainErrorKind::NotARecord)?;

    let whom = Whom::of(ai, &record).ok_or(AgainErrorKind::NoProvider)?;
    let provider = whom.asks.name.clone();
    let sent = Sent::of(&record);
    // A setting that would be refused when the first run asks is refused
    // here, before the person agrees to anything.
    if let Some(sampling) = &sent.sampling {
        ai.check_sampling(&provider, sampling)
            .map_err(|error| AgainErrorKind::SettingRefused(error.to_string()))?;
    }
    let not_on_record = sent.missing();
    let credential_replaced = sent
        .system
        .as_ref()
        .is_some_and(|system| system.contains(crate::config::redact::REDACTED));
    // What the conversation's own turns are offered, of the built-in tools.
    let offered: Vec<&'static str> = ai.builtins().map_or_else(Vec::new, |builtins| {
        BuiltinTools::available()
            .into_iter()
            .filter(|name| builtins.get_config(name).is_some())
            .collect()
    });
    let mut left_out: Vec<String> = record
        .tool_calls
        .iter()
        .map(|call| call.name.clone())
        .filter(|name| !offered.contains(&name.as_str()) && !made.origin.live_tools.contains(name))
        .collect();
    left_out.sort();
    left_out.dedup();

    let batch = BatchId::new();
    let folder = how
        .folder
        .join(conversation.to_string())
        .join(turn.to_string())
        .join(batch.to_string());
    let copies = files::can_copy(&workspace).await;
    let mut launch = Launch {
        ai: ai.clone(),
        how: Arc::clone(how),
        provider: whom.asks.clone(),
        sent,
        system,
        offered,
        workspace: workspace.clone(),
        copies,
        tools: ToolsRun::default(),
        folder: folder.clone(),
    };
    launch.tools = launch.how_tools_run().await;

    let priced = ai.is_priced(&provider);
    let needs_yes = needs_yes(ai, &whom, launch.tools).await;
    let plan = RunPlan {
        batch,
        turn,
        times,
        at_once: if priced { times.min(AT_ONCE) } else { 1 },
        workspace,
        copies,
        tools: launch.tools,
        needs_yes,
        expect,
        provider,
        model: whom.asks.model.clone(),
        location: whom.asks.location.clone(),
        turn_asked: whom.turn.clone(),
        live_tools: made.origin.live_tools,
        left_out,
        images: made.images,
        not_on_record,
        credential_replaced,
        priced,
        turn_cost_microusd: record.cost.as_ref().map(|cost| cost.total_microusd),
        left_of_cap_microusd: left_of_cap(ai).await,
        folder,
    };
    Ok(Ready {
        conversation,
        plan,
        case: made.case,
        launch,
        whom,
        checked_as_kept,
    })
}

impl Ready {
    /// What needs a yes at this moment.
    pub(super) async fn needs_yes_now(&self) -> Vec<NeedsYes> {
        needs_yes(&self.launch.ai, &self.whom, self.plan.tools).await
    }

    /// Whether the turn has another check by now. A plan that brought its
    /// own is not compared.
    pub(super) async fn check_changed(&self, reads: Option<&Reads>) -> bool {
        let Some(reads) = reads.filter(|_| self.checked_as_kept) else {
            return false;
        };
        let wanted = ReadCheck::new(self.conversation.clone(), self.plan.turn.clone());
        // Where nobody keeps checks any more, none can have changed.
        let now = reads.cases.ask(wanted).await;
        now.is_ok_and(|now| now.expect != self.plan.expect)
    }
}

/// What the person has to agree to before runs that ask `whom`, with tools
/// ruled on as `tools` says, may start.
async fn needs_yes(ai: &ActonAI, whom: &Whom, tools: ToolsRun) -> Vec<NeedsYes> {
    let mut reasons: Vec<NeedsYes> = whom.needs_yes().collect();
    if ai.is_priced(&whom.asks.name) {
        reasons.push(NeedsYes::Cost);
    }
    if tools == ToolsRun::Unasked && asks_its_person(ai).await {
        reasons.push(NeedsYes::UnaskedCommands);
    }
    reasons
}

/// Whether the conversation asks its person before a change.
async fn asks_its_person(ai: &ActonAI) -> bool {
    match ai.approvals() {
        Some(approvals) => approvals.mode().await != Some(ApprovalMode::Auto),
        None => ai.approval_in_force() != ApprovalInForce::NotAsked,
    }
}

/// What is left of the cap on spending, when there is one.
async fn left_of_cap(ai: &ActonAI) -> Option<u64> {
    let spend = ai.usage().await.ok()?.spend()?;
    spend
        .cap_microusd
        .map(|cap| cap.saturating_sub(spend.spent_microusd))
}

impl Sent {
    /// The parts that are not on record.
    fn missing(&self) -> Vec<NotOnRecord> {
        [
            (self.system.is_none(), NotOnRecord::SystemPrompt),
            (self.sampling.is_none(), NotOnRecord::ModelSettings),
            (self.max_rounds.is_none(), NotOnRecord::ToolRounds),
        ]
        .into_iter()
        .filter_map(|(missing, part)| missing.then_some(part))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::desk::{ApprovalRules, Approvals};
    use crate::config::ActonAIConfig;
    use crate::record::RunRecord;
    use crate::safe_defaults::SafeDefaults;

    /// The record of a turn that reached no model.
    fn never_asked() -> RunRecord {
        serde_json::from_value(serde_json::json!({
            "schemaVersion": 1,
            "started_at": "2026-12-26T00:00:00Z",
            "finished_at": "2026-12-26T00:00:01Z",
            "duration_ms": 1000,
            "meta": {},
            "usage": crate::messages::Usage::default(),
            "cost": null,
            "tools": [],
            "sampling": null,
            "messages": [],
            "rounds": [],
            "tool_calls": [],
        }))
        .expect("a record")
    }

    /// A plan is made while the conversation makes changes unasked, and the
    /// person has it ask from then on, before the runs start.
    #[tokio::test]
    async fn commands_need_a_yes_as_soon_as_the_conversation_asks() {
        let workspace = tempfile::tempdir().expect("a folder");
        let mut config = ActonAIConfig::default();
        config.sandbox.get_or_insert_with(Default::default).enabled = Some(false);
        let ai = ActonAI::builder()
            .app_name("needs-yes")
            .ollama("scripted-model")
            .with_safe_defaults(
                config,
                SafeDefaults::new(workspace.path())
                    .ask_through(&Approvals::new(ApprovalRules::new(ApprovalMode::Auto))),
            )
            .expect("the settings are right")
            .launch()
            .await
            .expect("the runtime launches");
        // Its model is on this machine, so asking it needs no yes.
        let whom = Whom::of(&ai, &never_asked()).expect("it has a provider");
        let reasons = || needs_yes(&ai, &whom, ToolsRun::Unasked);
        assert_eq!(reasons().await, []);

        let desk = ai.approvals().expect("it has a desk");
        desk.set_mode(ApprovalMode::Ask).await;

        assert_eq!(reasons().await, [NeedsYes::UnaskedCommands]);
        // Runs that refuse every change need none for it.
        assert_eq!(needs_yes(&ai, &whom, ToolsRun::Unproven).await, []);
    }
}
