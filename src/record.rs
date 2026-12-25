//! A complete record of what a run did.
//!
//! A [`CollectedResponse`](crate::stream::CollectedResponse) says how a turn
//! ended. A [`RunRecord`] says how it got there: every request the loop sent
//! and what came back, every tool call with the decision that let it run or
//! stopped it, what each step cost, and how long each took. It is the thing
//! to keep when a run has to be explained, compared with another run, or
//! turned into a test.
//!
//! Recording is opt-in per prompt and costs nothing when it is off:
//!
//! ```rust,ignore
//! use acton_ai::record::RunRecorder;
//!
//! let recorder = RunRecorder::new();
//! let response = ai.prompt("Fix the failing test.")
//!     .record(&recorder)
//!     .collect()
//!     .await?;
//!
//! let record = recorder.snapshot();
//! std::fs::write("run.json", serde_json::to_string_pretty(&record)?)?;
//! ```
//!
//! # What is in it, and what that means for where it goes
//!
//! The record holds the messages exactly as they were sent: the system
//! prompt, everything the user said, every tool result in full. Nothing is
//! summarized or redacted, because a record with holes in it cannot be
//! replayed. Treat the file as you would treat the conversation itself. The
//! [audit trail](crate::audit) is the redacted, tamper-evident counterpart.
//!
//! API keys are never part of a request the loop builds, so they are not in
//! the record.

use crate::accounting::{CostBreakdown, PricingTable};
use crate::llm::SamplingParams;
use crate::messages::{
    LLMRequest, Message, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::prompt::Origin;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The version of the [`RunRecord`] layout. Raised when a field changes
/// meaning or goes away; a new optional field does not raise it.
pub const RUN_RECORD_SCHEMA_VERSION: u32 = 1;

/// Collects a [`RunRecord`] while prompts run.
///
/// Cheap to clone; every clone writes to the same record. Hand it to each
/// prompt whose work belongs to the run with
/// [`PromptBuilder::record`](crate::prompt::PromptBuilder::record), then take
/// the result with [`snapshot`](Self::snapshot).
#[derive(Debug, Clone)]
pub struct RunRecorder {
    inner: Arc<Mutex<Recording>>,
}

#[derive(Debug)]
struct Recording {
    started: Instant,
    started_at: String,
    pricing: PricingTable,
    /// The messages of each turn's last request, to tell what is new in its
    /// next one. A run has more than one turn when an agent was delegated
    /// part of it.
    contexts: HashMap<String, Vec<Message>>,
    tools: Vec<ToolDefinition>,
    sampling: Option<SamplingParams>,
    rounds: Vec<RoundRecord>,
    tool_calls: Vec<ToolCallRecord>,
}

impl Default for RunRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl RunRecorder {
    /// Starts a record. The run's clock starts now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Recording {
                started: Instant::now(),
                started_at: now(),
                pricing: PricingTable::new(),
                contexts: HashMap::new(),
                tools: Vec::new(),
                sampling: None,
                rounds: Vec::new(),
                tool_calls: Vec::new(),
            })),
        }
    }

    /// Prices each request with this table, keyed by configured provider
    /// name. Without it, or for a provider it does not name, cost is absent
    /// rather than zero.
    #[must_use]
    pub fn with_pricing(self, pricing: PricingTable) -> Self {
        self.lock().pricing = pricing;
        self
    }

    /// The record so far. Callable at any time, including after a failure.
    #[must_use]
    pub fn snapshot(&self) -> RunRecord {
        let recording = self.lock();
        let mut usage = Usage::default();
        let mut cost: Option<CostBreakdown> = None;
        for round in &recording.rounds {
            usage.input_tokens += round.usage.input_tokens;
            usage.output_tokens += round.usage.output_tokens;
            usage.reasoning_tokens += round.usage.reasoning_tokens;
            usage.cache_read_tokens += round.usage.cache_read_tokens;
            usage.cache_creation_tokens += round.usage.cache_creation_tokens;
            if let Some(round_cost) = round.cost {
                cost = Some(cost.map_or(round_cost, |total| total + round_cost));
            }
        }
        // A total that leaves out an unpriced request would understate the
        // spend while looking exact.
        let unpriced = recording
            .rounds
            .iter()
            .any(|round| round.cost.is_none() && !round.usage.is_empty());

        // The conversation is the caller's own. What an agent was delegated
        // is in the rounds, and reads there as its own conversation.
        let last = recording
            .rounds
            .iter()
            .rfind(|round| round.delegated_by.is_none());
        let mut messages = last
            .and_then(|round| recording.contexts.get(&round.turn_id))
            .cloned()
            .unwrap_or_default();
        if let Some(last) = last {
            if last.error.is_none() && (!last.text.is_empty() || !last.tool_calls.is_empty()) {
                let mut reply = Message::assistant(&last.text);
                if !last.tool_calls.is_empty() {
                    reply.tool_calls = Some(last.tool_calls.clone());
                }
                messages.push(reply);
            }
        }

        RunRecord {
            schema_version: RUN_RECORD_SCHEMA_VERSION,
            started_at: recording.started_at.clone(),
            finished_at: now(),
            duration_ms: millis(recording.started.elapsed()),
            meta: serde_json::Value::Null,
            usage,
            cost: if unpriced { None } else { cost },
            tools: recording.tools.clone(),
            sampling: recording.sampling.clone(),
            messages,
            rounds: recording.rounds.clone(),
            tool_calls: recording.tool_calls.clone(),
        }
    }

    /// Notes a request the loop is about to send. Returns the round's index,
    /// which [`round_finished`](Self::round_finished) takes back.
    pub(crate) fn round_started(
        &self,
        turn_id: &str,
        provider: &str,
        dispatch: usize,
        request: &LLMRequest,
        origin: &Origin,
    ) -> usize {
        let mut recording = self.lock();
        let context = recording.contexts.remove(turn_id).unwrap_or_default();
        let carried = context
            .iter()
            .zip(&request.messages)
            .take_while(|(before, now)| before == now)
            .count();
        // The request extends the last one, or it replaces it: a history that
        // compaction rewrote shares a prefix with the old one and nothing
        // more, and recording that prefix as "carried" would suggest the rest
        // was still there.
        let carried = if carried == context.len() { carried } else { 0 };
        let added = request.messages[carried..].to_vec();
        recording
            .contexts
            .insert(turn_id.to_string(), request.messages.clone());

        for tool in request.tools.iter().flatten() {
            if !recording.tools.iter().any(|known| known.name == tool.name) {
                recording.tools.push(tool.clone());
            }
        }
        if recording.sampling.is_none() {
            recording.sampling.clone_from(&request.sampling);
        }

        let index = recording.rounds.len();
        recording.rounds.push(RoundRecord {
            index,
            turn_id: turn_id.to_string(),
            agent: origin.agent.clone(),
            delegated_by: origin.delegated_by().map(ToString::to_string),
            correlation_id: request.correlation_id.to_string(),
            provider: provider.to_string(),
            model: String::new(),
            dispatch,
            started_at: now(),
            duration_ms: 0,
            messages_carried: carried,
            messages_added: added,
            tools: request
                .tools
                .iter()
                .flatten()
                .map(|tool| tool.name.clone())
                .collect(),
            tool_choice: request.tool_choice.clone(),
            text: String::new(),
            tool_calls: Vec::new(),
            stop_reason: None,
            usage: Usage::default(),
            cost: None,
            error: None,
        });
        index
    }

    /// Notes how the request at `index` ended.
    pub(crate) fn round_finished(&self, index: usize, elapsed: Duration, end: RoundEnd<'_>) {
        let mut recording = self.lock();
        let cost = match &end {
            RoundEnd::Answered { usage, .. } if !usage.is_empty() => recording
                .rounds
                .get(index)
                .and_then(|round| recording.pricing.cost_for(&round.provider, usage)),
            _ => None,
        };
        let Some(round) = recording.rounds.get_mut(index) else {
            return;
        };
        round.duration_ms = millis(elapsed);
        match end {
            RoundEnd::Answered {
                model,
                text,
                tool_calls,
                stop_reason,
                usage,
                error,
            } => {
                round.model = model.to_string();
                round.text = text.to_string();
                round.tool_calls = tool_calls.to_vec();
                round.stop_reason = Some(stop_reason);
                round.usage = *usage;
                round.cost = cost;
                // A failure the provider gave up on arrives without its
                // cause, which went to the log. The round still has to say
                // that it failed.
                round.error = error.map(str::to_string).or_else(|| {
                    (stop_reason == StopReason::Error)
                        .then(|| "the request failed; the provider's log has the cause".to_string())
                });
            }
            RoundEnd::Failed { model, error } => {
                round.model = model.to_string();
                round.stop_reason = Some(StopReason::Error);
                round.error = Some(error);
            }
        }
    }

    /// Notes a tool call, however it ended.
    pub(crate) fn tool_call(&self, call: ToolCallEnd<'_>) {
        let mut recording = self.lock();
        let round = recording
            .rounds
            .iter()
            .rposition(|round| round.correlation_id == call.correlation_id);
        let started_at = chrono::Utc::now()
            - chrono::Duration::from_std(call.elapsed).unwrap_or_else(|_| chrono::Duration::zero());
        recording.tool_calls.push(ToolCallRecord {
            turn_id: call.turn_id.to_string(),
            agent: call.origin.agent.clone(),
            delegated_by: call.origin.delegated_by().map(ToString::to_string),
            round,
            id: call.call.id.clone(),
            name: call.call.name.clone(),
            arguments: call.call.arguments.clone(),
            arguments_run: call
                .arguments_run
                .filter(|run| **run != call.call.arguments)
                .cloned(),
            decision: call.decision,
            decided_by: call.decided_by,
            started_at: timestamp(started_at),
            duration_ms: millis(call.elapsed),
            result: call.result,
        });
    }

    fn lock(&self) -> MutexGuard<'_, Recording> {
        // A panic elsewhere must not cost the record of the run it ended.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// How a request ended, as the loop saw it.
pub(crate) enum RoundEnd<'a> {
    /// The provider answered, possibly with an error stop.
    Answered {
        model: &'a str,
        text: &'a str,
        tool_calls: &'a [ToolCall],
        stop_reason: StopReason,
        usage: &'a Usage,
        error: Option<&'a str>,
    },
    /// The request never produced an answer.
    Failed { model: &'a str, error: String },
}

/// One finished tool call, as the loop saw it.
pub(crate) struct ToolCallEnd<'a> {
    pub(crate) turn_id: &'a str,
    pub(crate) correlation_id: &'a str,
    pub(crate) call: &'a ToolCall,
    /// The arguments the tool ran with, when the gate let it run.
    pub(crate) arguments_run: Option<&'a serde_json::Value>,
    pub(crate) decision: ToolDecision,
    pub(crate) decided_by: String,
    pub(crate) elapsed: Duration,
    pub(crate) result: ToolResult,
    pub(crate) origin: &'a Origin,
}

/// Everything a run did, in the order it did it.
///
/// Serializes to plain JSON. See the [module documentation](self) for what
/// the contents imply about where the file may go.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// The layout version, [`RUN_RECORD_SCHEMA_VERSION`].
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// When the recorder was created, RFC 3339 in UTC.
    pub started_at: String,
    /// When this snapshot was taken.
    pub finished_at: String,
    /// The time between the two.
    pub duration_ms: u64,
    /// Whatever the caller wants kept with the run. The recorder leaves it
    /// empty; set it on the snapshot before saving.
    ///
    /// The `acton-ai` CLI stores the command and job, how the run ended, and
    /// the provider, settings and configuration it ran under.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub meta: serde_json::Value,
    /// Tokens across every round.
    pub usage: Usage,
    /// What the run cost. Absent unless every round that used tokens could
    /// be priced; never a partial sum.
    pub cost: Option<CostBreakdown>,
    /// Every tool the model was offered, with the schema it was shown.
    pub tools: Vec<ToolDefinition>,
    /// The sampling settings sent with the requests, when any were.
    pub sampling: Option<SamplingParams>,
    /// The conversation as the model last saw it, then its final reply.
    ///
    /// Each round's `messages_carried` and `messages_added` say exactly which
    /// messages its request held; this list is the convenient view for
    /// reading a run from top to bottom.
    pub messages: Vec<Message>,
    /// One entry per request sent to a provider, retries and failovers
    /// included. Requests an agent made for a task it was delegated are
    /// here too, each naming the turn that delegated it.
    pub rounds: Vec<RoundRecord>,
    /// One entry per tool call the model made, in the order they finished.
    pub tool_calls: Vec<ToolCallRecord>,
}

impl RunRecord {
    /// The reply the run ended on, or an empty string when the last request
    /// failed or the run never sent one.
    ///
    /// The run's own reply: what an agent answered to a task it was
    /// delegated is a tool result, not this.
    #[must_use]
    pub fn final_text(&self) -> &str {
        self.rounds
            .iter()
            .rfind(|round| round.delegated_by.is_none())
            .filter(|round| round.error.is_none())
            .map_or("", |round| round.text.as_str())
    }

    /// The messages the request at `index` carried, rebuilt from the rounds
    /// before it. `None` when there is no such round.
    #[must_use]
    pub fn request_messages(&self, index: usize) -> Option<Vec<Message>> {
        let turn = &self.rounds.get(index)?.turn_id;
        let mut context: Vec<Message> = Vec::new();
        // Each turn carries its own messages forward, and the requests of a
        // delegated turn sit between those of the turn that waits for it.
        let same_turn = |round: &&RoundRecord| round.turn_id == *turn;
        for round in self.rounds.get(..=index)?.iter().filter(same_turn) {
            context.truncate(round.messages_carried);
            context.extend(round.messages_added.iter().cloned());
        }
        Some(context)
    }
}

/// One request to a provider and its answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoundRecord {
    /// Position in [`RunRecord::rounds`].
    pub index: usize,
    /// The turn the request belongs to.
    pub turn_id: String,
    /// The agent that ran the turn, by the name in its config. Absent when
    /// no agent did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The turn that delegated this one to the agent. Absent for the run's
    /// own turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegated_by: Option<String>,
    /// The request's own identity. Tool calls name it to say which round
    /// asked for them.
    pub correlation_id: String,
    /// The configured provider name the request went to.
    pub provider: String,
    /// The model that answered, which a fallback may have changed from the
    /// configured one.
    pub model: String,
    /// The request's number within its turn, counting retries and failovers.
    pub dispatch: usize,
    /// When the request was sent.
    pub started_at: String,
    /// How long until the answer was complete.
    pub duration_ms: u64,
    /// How many messages the request kept from the request before it. Zero
    /// on a first request and after compaction rewrote the history.
    pub messages_carried: usize,
    /// The messages the request added after those.
    pub messages_added: Vec<Message>,
    /// The names of the tools offered with the request.
    pub tools: Vec<String>,
    /// The tool choice sent with the request, when one was.
    pub tool_choice: Option<ToolChoice>,
    /// The text the model wrote.
    pub text: String,
    /// The tool calls the model made.
    pub tool_calls: Vec<ToolCall>,
    /// Why the model stopped. Absent only while the request is in flight.
    pub stop_reason: Option<StopReason>,
    /// Tokens the provider reported. All zeros means it reported nothing.
    pub usage: Usage,
    /// What the request cost, when the provider is priced.
    pub cost: Option<CostBreakdown>,
    /// What went wrong, when the request failed. The provider's own words
    /// for a failure worth retrying; a plain statement otherwise.
    pub error: Option<String>,
}

/// Whether a tool call was allowed to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDecision {
    /// The call ran.
    Approved,
    /// The call was stopped before it ran.
    Refused,
}

/// What came of a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResult {
    /// The tool returned this value.
    Ok(serde_json::Value),
    /// The tool ran and failed, or was refused, with this message.
    Error(String),
}

/// One tool call: what was asked, who decided, what happened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    /// The turn the call belongs to.
    pub turn_id: String,
    /// The agent that ran the turn, by the name in its config. Absent when
    /// no agent did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The turn that delegated this one to the agent. Absent for the run's
    /// own turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegated_by: Option<String>,
    /// The index of the round that asked for the call.
    pub round: Option<usize>,
    /// The provider's id for the call.
    pub id: String,
    /// The tool the model named.
    pub name: String,
    /// The arguments the model proposed.
    pub arguments: serde_json::Value,
    /// The arguments the tool ran with, when an approval hook changed them.
    pub arguments_run: Option<serde_json::Value>,
    /// Whether the call ran.
    pub decision: ToolDecision,
    /// What made that decision: `no_policy`, `allowlist`, `callback` and so
    /// on, as the audit trail names them.
    pub decided_by: String,
    /// When the call was taken up, approval included.
    pub started_at: String,
    /// How long it took from then until its result was known.
    pub duration_ms: u64,
    /// The full result, as the model received it.
    pub result: ToolResult,
}

fn now() -> String {
    timestamp(chrono::Utc::now())
}

fn timestamp(at: chrono::DateTime<chrono::Utc>) -> String {
    at.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn millis(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::ModelPricing;
    use crate::types::{AgentId, CorrelationId};

    fn request(messages: Vec<Message>) -> LLMRequest {
        LLMRequest {
            correlation_id: CorrelationId::new(),
            agent_id: AgentId::new(),
            messages,
            tools: None,
            sampling: None,
            tool_choice: None,
        }
    }

    fn answer(recorder: &RunRecorder, index: usize, text: &str, usage: Usage) {
        recorder.round_finished(
            index,
            Duration::from_millis(5),
            RoundEnd::Answered {
                model: "m",
                text,
                tool_calls: &[],
                stop_reason: StopReason::EndTurn,
                usage: &usage,
                error: None,
            },
        );
    }

    fn tokens(input: u64, output: u64) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            ..Usage::default()
        }
    }

    #[test]
    fn a_request_that_extends_the_last_one_records_only_what_is_new() {
        let recorder = RunRecorder::new();
        let first = vec![Message::system("s"), Message::user("u")];
        let mut second = first.clone();
        second.push(Message::assistant("a"));
        second.push(Message::user("again"));

        let one =
            recorder.round_started("turn", "p", 1, &request(first.clone()), &Origin::default());
        answer(&recorder, one, "a", Usage::default());
        let two =
            recorder.round_started("turn", "p", 2, &request(second.clone()), &Origin::default());
        answer(&recorder, two, "b", Usage::default());

        let record = recorder.snapshot();
        assert_eq!(record.rounds[0].messages_carried, 0);
        assert_eq!(record.rounds[0].messages_added, first);
        assert_eq!(record.rounds[1].messages_carried, 2);
        assert_eq!(record.rounds[1].messages_added, second[2..]);
        assert_eq!(record.request_messages(1), Some(second.clone()));
        // The last request, then the reply to it.
        assert_eq!(record.messages.len(), 5);
        assert_eq!(record.messages[4].content, "b");
    }

    #[test]
    fn a_rewritten_history_is_recorded_whole() {
        let recorder = RunRecorder::new();
        let long = vec![
            Message::system("s"),
            Message::user("one"),
            Message::assistant("two"),
            Message::user("three"),
        ];
        // What compaction leaves: the same opening, a summary where the
        // middle was.
        let compacted = vec![
            Message::system("s"),
            Message::user("summary of one and two"),
            Message::user("three"),
        ];

        let one = recorder.round_started("turn", "p", 1, &request(long), &Origin::default());
        answer(&recorder, one, "x", Usage::default());
        let two = recorder.round_started(
            "turn",
            "p",
            2,
            &request(compacted.clone()),
            &Origin::default(),
        );
        answer(&recorder, two, "y", Usage::default());

        let record = recorder.snapshot();
        assert_eq!(record.rounds[1].messages_carried, 0);
        assert_eq!(record.rounds[1].messages_added, compacted);
        assert_eq!(record.request_messages(1), Some(compacted));
    }

    #[test]
    fn a_retry_of_the_same_request_adds_nothing() {
        let recorder = RunRecorder::new();
        let messages = vec![Message::user("u")];
        let one = recorder.round_started(
            "turn",
            "p",
            1,
            &request(messages.clone()),
            &Origin::default(),
        );
        recorder.round_finished(
            one,
            Duration::from_millis(1),
            RoundEnd::Failed {
                model: "m",
                error: "connection reset".to_string(),
            },
        );
        let two = recorder.round_started("turn", "p", 2, &request(messages), &Origin::default());
        answer(&recorder, two, "ok", Usage::default());

        let record = recorder.snapshot();
        assert_eq!(record.rounds[0].error.as_deref(), Some("connection reset"));
        assert_eq!(record.rounds[0].stop_reason, Some(StopReason::Error));
        assert_eq!(record.rounds[1].messages_carried, 1);
        assert!(record.rounds[1].messages_added.is_empty());
        assert_eq!(record.final_text(), "ok");
    }

    #[test]
    fn cost_is_a_whole_sum_or_absent() {
        let mut pricing = PricingTable::new();
        pricing.insert("priced", ModelPricing::from_dollars_per_mtok(1.0, 2.0));
        let recorder = RunRecorder::new().with_pricing(pricing);

        let one = recorder.round_started(
            "turn",
            "priced",
            1,
            &request(vec![Message::user("u")]),
            &Origin::default(),
        );
        answer(&recorder, one, "a", tokens(1_000_000, 500_000));
        let priced = recorder.snapshot();
        assert_eq!(priced.cost.expect("priced").total_microusd, 2_000_000);
        assert_eq!(priced.usage.input_tokens, 1_000_000);

        // One round on a provider nobody priced: the total would be wrong,
        // so there is no total.
        let two = recorder.round_started(
            "turn",
            "free",
            2,
            &request(vec![Message::user("u")]),
            &Origin::default(),
        );
        answer(&recorder, two, "b", tokens(10, 10));
        let mixed = recorder.snapshot();
        assert!(mixed.rounds[0].cost.is_some());
        assert_eq!(mixed.rounds[1].cost, None);
        assert_eq!(mixed.cost, None);
        assert_eq!(mixed.usage.input_tokens, 1_000_010);
    }

    #[test]
    fn a_tool_call_names_its_round_and_keeps_rewritten_arguments_apart() {
        let recorder = RunRecorder::new();
        let asked = request(vec![Message::user("u")]);
        let correlation = asked.correlation_id.to_string();
        let one = recorder.round_started("turn", "p", 1, &asked, &Origin::default());
        answer(&recorder, one, "", Usage::default());

        let call = ToolCall {
            id: "call_1".to_string(),
            name: "bash".to_string(),
            arguments: serde_json::json!({ "command": "rm -rf build" }),
        };
        let rewritten = serde_json::json!({ "command": "rm -rf ./build" });
        for arguments_run in [Some(&call.arguments), Some(&rewritten)] {
            recorder.tool_call(ToolCallEnd {
                turn_id: "turn",
                correlation_id: &correlation,
                call: &call,
                arguments_run,
                decision: ToolDecision::Approved,
                decided_by: "callback".to_string(),
                elapsed: Duration::from_millis(40),
                result: ToolResult::Ok(serde_json::json!({ "exit_code": 0 })),
                origin: &Origin::default(),
            });
        }

        let record = recorder.snapshot();
        assert_eq!(record.tool_calls[0].round, Some(0));
        assert_eq!(record.tool_calls[0].arguments_run, None);
        assert_eq!(record.tool_calls[1].arguments_run, Some(rewritten));
        assert_eq!(record.tool_calls[1].duration_ms, 40);
    }
}
