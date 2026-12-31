//! What running a turn again would do, and what it takes to do it.

use std::fmt;
use std::sync::Arc;

use super::compared::differences;
use super::launch::{Launch, Sent, Side};
use super::whom::Whom;
use super::{
    files, kept, AgainError, AgainErrorKind, Compared, NeedsYes, NotOnRecord, PlanRuns, Reads,
    RunPlan, RunsConfig, SentWith, ToolsRun, MOST_RUNS,
};
use crate::case::{Case, CaseOptions, ReadCheck};
use crate::config::ApprovalMode;
use crate::facade::ActonAI;
use crate::record::RunRecord;
use crate::safe_defaults::ApprovalInForce;
use crate::tools::builtins::{BuiltinTools, ACTIVATE_SKILL_TOOL};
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
    /// What the second set of a compared plan is sent.
    next: Option<SentWith>,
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
        compared: next,
    } = asked;
    let most = MOST_RUNS / if next.is_some() { 2 } else { 1 };
    if !(1..=most).contains(&times) {
        return Err(AgainErrorKind::HowMany { asked: times, most }.into());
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
    if let Some(next) = &next {
        if !next.waiting.is_empty() {
            let files = next.waiting.iter().map(|file| file.path.clone());
            let files = files.collect();
            return Err(AgainErrorKind::FilesWait { files }.into());
        }
        can_be_compared(&whom, &not_on_record)?;
    }
    let credential_replaced = sent
        .system
        .as_ref()
        .is_some_and(|system| system.contains(crate::config::redact::REDACTED));
    // An answer's calls are named by a tool; the skill is in what it was
    // asked for.
    let mut skills: Vec<String> = record
        .tool_calls
        .iter()
        .filter(|call| call.name == ACTIVATE_SKILL_TOOL)
        .filter_map(|call| call.arguments["name"].as_str())
        .map(str::to_string)
        .collect();
    skills.sort();
    skills.dedup();
    // What the turn was offered, of the built-in tools: a chat that runs as an
    // agent may have fewer than there are.
    let had = |name: &&str| record.tools.iter().any(|tool| tool.name == *name);
    let offered: Vec<&'static str> = ai.builtins().map_or_else(Vec::new, |builtins| {
        BuiltinTools::available()
            .into_iter()
            .filter(|name| builtins.get_config(name).is_some())
            .filter(had)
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
    let recorded = Side {
        provider: whom.asks.clone(),
        sent,
        folder: folder.clone(),
    };
    let (now, compared) = match &next {
        Some(next) => {
            let (now, compared) = compare(ai, &record, &recorded, next).await?;
            (Some(now), Some(compared))
        }
        None => (None, None),
    };
    let no_copy = files::why_no_copy(&workspace).await;
    let copies = no_copy.is_none();
    let mut launch = Launch {
        ai: ai.clone(),
        how: Arc::clone(how),
        recorded,
        now,
        system,
        offered,
        workspace: workspace.clone(),
        copies,
        tools: ToolsRun::default(),
    };
    launch.tools = launch.how_tools_run().await;

    let priced = ai.is_priced(&provider);
    let needs_yes = needs_yes(ai, &whom, launch.now.as_ref(), launch.tools).await;
    let all_priced = priced && compared.as_ref().is_none_or(|now| now.priced);
    let runs = times * if compared.is_some() { 2 } else { 1 };
    let plan = RunPlan {
        batch,
        turn,
        times,
        at_once: if all_priced { runs.min(AT_ONCE) } else { 1 },
        workspace,
        copies,
        no_copy,
        tools: launch.tools,
        needs_yes,
        expect,
        provider,
        model: whom.asks.model.clone(),
        location: whom.asks.location.clone(),
        turn_asked: whom.turn.clone(),
        live_tools: made.origin.live_tools,
        left_out,
        skills,
        images: made.images,
        not_on_record,
        credential_replaced,
        priced,
        turn_cost_microusd: record.cost.as_ref().map(|cost| cost.total_microusd),
        left_of_cap_microusd: left_of_cap(ai).await,
        folder,
        compared,
    };
    Ok(Ready {
        conversation,
        plan,
        case: made.case,
        launch,
        whom,
        next,
        checked_as_kept,
    })
}

/// Whether runs as recorded say anything of the turn. They have to ask its
/// model, and be sent all that it was sent.
fn can_be_compared(whom: &Whom, missing: &[NotOnRecord]) -> Result<(), AgainErrorKind> {
    if !missing.is_empty() {
        let missing = missing.to_vec();
        return Err(AgainErrorKind::NotComparable { missing });
    }
    if whom.is_another_model() {
        let model = whom.turn.model.clone().unwrap_or_default();
        return Err(AgainErrorKind::ModelGone { model });
    }
    Ok(())
}

/// The second set of runs, which is sent the turn with `next`, and what the
/// plan says of it.
async fn compare(
    ai: &ActonAI,
    record: &RunRecord,
    recorded: &Side,
    next: &SentWith,
) -> Result<(Side, Compared), AgainError> {
    let provider = ai
        .provider_info(&next.provider)
        .ok_or(AgainErrorKind::NoProvider)?;
    ai.check_sampling(&provider.name, &next.sampling)
        .map_err(|error| AgainErrorKind::SettingRefused(error.to_string()))?;
    let now = Side {
        provider,
        sent: Sent::from(next),
        folder: recorded.folder.join(kept::NOW),
    };
    let differs = differences(recorded, &now, next, &ai.secrets().await);
    if differs.is_empty() {
        return Err(AgainErrorKind::NothingDiffers.into());
    }
    let (name, asks) = (&now.provider.name, &now.provider);
    let cost = ai.pricing().cost_for(name, &record.usage);
    let compared = Compared {
        differs,
        provider: name.clone(),
        model: asks.model.clone(),
        location: asks.location.clone(),
        priced: ai.is_priced(name),
        cost_microusd: cost.map(|cost| cost.total_microusd),
    };
    Ok((now, compared))
}

impl Ready {
    /// What needs a yes at this moment.
    pub(super) async fn needs_yes_now(&self) -> Vec<NeedsYes> {
        let Launch { ai, now, .. } = &self.launch;
        needs_yes(ai, &self.whom, now.as_ref(), self.plan.tools).await
    }

    /// Whether a chat that is set as `now` is not set as this plan says. A
    /// plan that compares nothing says nothing of it.
    pub(super) fn setup_changed(&self, now: Option<&SentWith>) -> bool {
        self.next.as_ref().is_some_and(|next| now != Some(next))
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

/// What the person has to agree to before runs that ask `whom`, and those of
/// a second set `now`, with tools ruled on as `tools` says, may start.
async fn needs_yes(
    ai: &ActonAI,
    whom: &Whom,
    now: Option<&Side>,
    tools: ToolsRun,
) -> Vec<NeedsYes> {
    let now = now.map(|now| &now.provider);
    let mut reasons: Vec<NeedsYes> = whom.needs_yes(now).collect();
    if ai.is_priced(&whom.asks.name) || now.is_some_and(|now| ai.is_priced(&now.name)) {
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
        let reasons = || needs_yes(&ai, &whom, None, ToolsRun::Unasked);
        assert_eq!(reasons().await, []);

        let desk = ai.approvals().expect("it has a desk");
        desk.set_mode(ApprovalMode::Ask).await;

        assert_eq!(reasons().await, [NeedsYes::UnaskedCommands]);
        // Runs that refuse every change need none for it.
        assert_eq!(needs_yes(&ai, &whom, None, ToolsRun::Unproven).await, []);
    }
}
