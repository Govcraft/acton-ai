//! A run record as an ATIF trajectory.
//!
//! [ATIF], the Agent Trajectory Interchange Format, is the trajectory layout
//! eval harnesses such as [Harbor] read. [`RunRecord::to_atif`] turns a
//! record into one, so a run made with this crate can be scored, viewed and
//! compared with the tools built around that format.
//!
//! The mapping:
//!
//! - Each system or user message becomes a step from that source.
//! - Each request becomes one `agent` step: the reply, the tool calls it
//!   asked for, their results as the step's observation, and the request's
//!   tokens and cost.
//! - A request that failed is still a step, with the cause under
//!   `extra.error`, so retries and failovers stay visible.
//! - Messages that were sent again after the history was rewritten, and
//!   history the caller supplied from an earlier run, are marked
//!   `is_copied_context`.
//!
//! What ATIF has no field for is kept under `extra`: the provider, the stop
//! reason, timing, who decided each tool call, and the record's `meta`.
//!
//! [ATIF]: https://harborframework.com/docs/agents/trajectory-format
//! [Harbor]: https://harborframework.com

use super::{RoundRecord, RunRecord, ToolCallRecord, ToolDecision, ToolResult};
use crate::messages::{Message, MessageRole, ToolCall as CalledTool};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// The ATIF version [`RunRecord::to_atif`] writes.
pub const ATIF_SCHEMA_VERSION: &str = "ATIF-v1.8";

/// Free-form fields ATIF allows beside its own.
pub type Extra = Map<String, Value>;

/// A whole run, in ATIF's layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trajectory {
    /// The ATIF version, [`ATIF_SCHEMA_VERSION`].
    pub schema_version: String,
    /// The run's id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// What ran.
    pub agent: Agent,
    /// Everything that happened, in order. Never empty.
    pub steps: Vec<Step>,
    /// Totals across the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_metrics: Option<FinalMetrics>,
    /// The record's timing and `meta`, under `acton_ai`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// The agent a trajectory came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Agent {
    /// Always `acton-ai`.
    pub name: String,
    /// The acton-ai version that made the run.
    pub version: String,
    /// The model that answered last.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// The tools the model was offered, as OpenAI function definitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_definitions: Option<Vec<Value>>,
}

/// Who a step came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepSource {
    /// The system prompt.
    System,
    /// The person, or the job's input.
    User,
    /// The model.
    Agent,
}

/// One thing that happened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    /// The step's place in the run, counted from 1.
    pub step_id: usize,
    /// When the request was sent, for an `agent` step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Who it came from.
    pub source: StepSource,
    /// The model that answered, for an `agent` step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// The text.
    pub message: String,
    /// The tool calls the model asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// What those calls returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<Observation>,
    /// The request's tokens and cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    /// Set when the step repeats context from before this point rather
    /// than adding to the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_copied_context: Option<bool>,
    /// What ATIF has no field for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// A tool call the model asked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// The provider's id for the call.
    pub tool_call_id: String,
    /// The tool's name.
    pub function_name: String,
    /// The arguments the model proposed. ATIF wants an object, so any other
    /// value is wrapped as `{"input": value}`.
    pub arguments: Extra,
}

/// The results of a step's tool calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// One result per call that finished.
    pub results: Vec<ObservationResult>,
}

/// What one tool call returned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationResult {
    /// The call this answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_call_id: Option<String>,
    /// The result as the model saw it, or the error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Whether it was approved, by what, how long it took, and whether it
    /// failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// One request's tokens and cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// Every input token, cached ones included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Output tokens, reasoning included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    /// The input tokens read from a prompt cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    /// The request's cost, when the provider has a price.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Reasoning and cache-write tokens, when there were any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Extra>,
}

/// Totals across a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalMetrics {
    /// Every input token, cached ones included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_prompt_tokens: Option<u64>,
    /// Output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_completion_tokens: Option<u64>,
    /// The input tokens read from a prompt cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_cached_tokens: Option<u64>,
    /// The run's cost. Absent unless every request that used tokens has a
    /// price, as in the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_cost_usd: Option<f64>,
    /// How many steps the trajectory has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<usize>,
}

impl RunRecord {
    /// The record as an ATIF trajectory.
    ///
    /// `None` for a record with no request in it: ATIF needs at least one
    /// step, and a run that never reached a model has none.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let record = recorder.finish().await?;
    /// if let Some(trajectory) = record.to_atif() {
    ///     std::fs::write("trajectory.json", serde_json::to_string_pretty(&trajectory)?)?;
    /// }
    /// ```
    #[must_use]
    pub fn to_atif(&self) -> Option<Trajectory> {
        let mut steps = Vec::new();
        let mut previous: Option<&RoundRecord> = None;
        for round in &self.rounds {
            // The same turn sending a history that does not extend the last
            // one: compaction rewrote it, so all of it is repeated context.
            let rewritten = previous.is_some_and(|before| before.turn_id == round.turn_id)
                && round.messages_carried == 0
                && !round.messages_added.is_empty();
            for message in &round.messages_added {
                let own = previous.is_some_and(|before| came_from(before, message));
                if own && !rewritten {
                    // Already in the trajectory as the last agent step.
                    continue;
                }
                context_step(&mut steps, message, rewritten);
            }
            steps.push(self.agent_step(round));
            previous = Some(round);
        }
        if steps.is_empty() {
            return None;
        }
        for (index, step) in steps.iter_mut().enumerate() {
            step.step_id = index + 1;
        }

        let meta = |key: &str| self.meta.get(key).and_then(Value::as_str);
        let total_steps = steps.len();
        Some(Trajectory {
            schema_version: ATIF_SCHEMA_VERSION.to_string(),
            session_id: meta("id")
                .map(str::to_string)
                .or_else(|| self.rounds.first().map(|round| round.turn_id.clone())),
            agent: Agent {
                name: "acton-ai".to_string(),
                version: meta("acton_ai_version")
                    .unwrap_or(env!("CARGO_PKG_VERSION"))
                    .to_string(),
                model_name: self
                    .rounds
                    .iter()
                    .rev()
                    .find(|round| !round.model.is_empty())
                    .map(|round| round.model.clone()),
                tool_definitions: (!self.tools.is_empty()).then(|| {
                    self.tools
                        .iter()
                        .map(|tool| {
                            json!({
                                "type": "function",
                                "function": {
                                    "name": tool.name,
                                    "description": tool.description,
                                    "parameters": tool.input_schema,
                                },
                            })
                        })
                        .collect()
                }),
            },
            steps,
            final_metrics: Some(FinalMetrics {
                total_prompt_tokens: Some(prompt_tokens(&self.usage)),
                total_completion_tokens: Some(self.usage.output_tokens),
                total_cached_tokens: Some(self.usage.cache_read_tokens),
                total_cost_usd: self.cost.map(|cost| cost.total_usd()),
                total_steps: Some(total_steps),
            }),
            extra: Some(extra([(
                "acton_ai",
                json!({
                    "run_record_schema_version": self.schema_version,
                    "started_at": self.started_at,
                    "finished_at": self.finished_at,
                    "duration_ms": self.duration_ms,
                    "meta": self.meta,
                }),
            )])),
        })
    }

    /// One request and what came of it.
    fn agent_step(&self, round: &RoundRecord) -> Step {
        // Ids are the provider's, and some models repeat one within a
        // reply or leave them all empty. The nth call with an id takes the
        // nth result recorded under it, so no result stands in for another.
        let mut taken: Vec<&str> = Vec::new();
        let results: Vec<ObservationResult> = round
            .tool_calls
            .iter()
            .filter_map(|call| {
                let earlier = taken.iter().filter(|id| **id == call.id).count();
                taken.push(&call.id);
                self.tool_calls
                    .iter()
                    .filter(|done| done.round == Some(round.index) && done.id == call.id)
                    .nth(earlier)
            })
            .map(observed)
            .collect();

        let mut fields = vec![
            ("provider", json!(round.provider)),
            ("turn_id", json!(round.turn_id)),
            ("correlation_id", json!(round.correlation_id)),
            ("dispatch", json!(round.dispatch)),
            ("duration_ms", json!(round.duration_ms)),
        ];
        // Set on the steps of a turn the run delegated to another agent.
        if let Some(agent) = &round.agent {
            fields.push(("agent", json!(agent)));
        }
        if let Some(delegated_by) = &round.delegated_by {
            fields.push(("delegated_by", json!(delegated_by)));
        }
        if let Some(stop_reason) = round.stop_reason {
            fields.push(("stop_reason", json!(stop_reason)));
        }
        if let Some(error) = &round.error {
            fields.push(("error", json!(error)));
        }
        if let Some(call) = &round.broken_call {
            fields.push(("broken_call", json!(call)));
        }

        Step {
            step_id: 0,
            timestamp: Some(round.started_at.clone()),
            source: StepSource::Agent,
            model_name: (!round.model.is_empty()).then(|| round.model.clone()),
            message: round.text.clone(),
            tool_calls: (!round.tool_calls.is_empty())
                .then(|| round.tool_calls.iter().map(called).collect()),
            observation: (!results.is_empty()).then_some(Observation { results }),
            metrics: (!round.usage.is_empty()).then(|| {
                let mut more = Vec::new();
                if round.usage.reasoning_tokens > 0 {
                    more.push(("reasoning_tokens", json!(round.usage.reasoning_tokens)));
                }
                if round.usage.cache_creation_tokens > 0 {
                    more.push((
                        "cache_creation_tokens",
                        json!(round.usage.cache_creation_tokens),
                    ));
                }
                Metrics {
                    prompt_tokens: Some(prompt_tokens(&round.usage)),
                    completion_tokens: Some(round.usage.output_tokens),
                    cached_tokens: Some(round.usage.cache_read_tokens),
                    cost_usd: round.cost.map(|cost| cost.total_usd()),
                    extra: (!more.is_empty()).then(|| extra(more)),
                }
            }),
            is_copied_context: None,
            extra: Some(extra(fields)),
        }
    }
}

/// Whether `round` produced this message: its reply, or the result of a
/// call it made.
fn came_from(round: &RoundRecord, message: &Message) -> bool {
    match message.role {
        MessageRole::Assistant => {
            let calls = message.tool_calls.as_deref().unwrap_or_default();
            message.content == round.text
                && calls.len() == round.tool_calls.len()
                && calls
                    .iter()
                    .zip(&round.tool_calls)
                    .all(|(sent, made)| sent.id == made.id)
        }
        MessageRole::Tool => round
            .tool_calls
            .iter()
            .any(|call| Some(&call.id) == message.tool_call_id.as_ref()),
        MessageRole::System | MessageRole::User => false,
    }
}

/// Adds a message that reached the model without being produced by the
/// round before it.
///
/// A system or user message is new unless the history was rewritten. An
/// assistant or tool message here is always from before: the caller supplied
/// it, or compaction kept it.
fn context_step(steps: &mut Vec<Step>, message: &Message, rewritten: bool) {
    let plain = |source, copied: bool| Step {
        step_id: 0,
        timestamp: None,
        source,
        model_name: None,
        // The text. ATIF 1.8 has no place for an image, so a message that
        // carried any says how many were left out.
        message: message.text().into_owned(),
        tool_calls: None,
        observation: None,
        metrics: None,
        is_copied_context: copied.then_some(true),
        extra: match message.content.images().count() {
            0 => None,
            images => Some(extra([("images_omitted", json!(images))])),
        },
    };
    match message.role {
        MessageRole::System => steps.push(plain(StepSource::System, rewritten)),
        MessageRole::User => steps.push(plain(StepSource::User, rewritten)),
        MessageRole::Assistant => {
            let mut step = plain(StepSource::Agent, true);
            step.tool_calls = message
                .tool_calls
                .as_ref()
                .filter(|calls| !calls.is_empty())
                .map(|calls| calls.iter().map(called).collect());
            steps.push(step);
        }
        MessageRole::Tool => {
            let result = ObservationResult {
                source_call_id: message.tool_call_id.clone(),
                content: Some(message.text().into_owned()),
                extra: None,
            };
            // A result belongs to the step that made the call. ATIF refuses
            // one that names a call from anywhere else.
            let owner = steps.last_mut().filter(|step| {
                step.is_copied_context == Some(true)
                    && step.tool_calls.as_ref().is_some_and(|calls| {
                        calls
                            .iter()
                            .any(|call| Some(&call.tool_call_id) == result.source_call_id.as_ref())
                    })
            });
            if let Some(step) = owner {
                step.observation
                    .get_or_insert_with(|| Observation {
                        results: Vec::new(),
                    })
                    .results
                    .push(result);
            } else {
                let mut step = plain(StepSource::User, true);
                step.extra = Some(extra([
                    ("role", json!("tool")),
                    ("tool_call_id", json!(message.tool_call_id)),
                ]));
                steps.push(step);
            }
        }
    }
}

fn called(call: &CalledTool) -> ToolCall {
    ToolCall {
        tool_call_id: call.id.clone(),
        function_name: call.name.clone(),
        arguments: match &call.arguments {
            Value::Object(fields) => fields.clone(),
            other => extra([("input", other.clone())]),
        },
    }
}

fn observed(done: &ToolCallRecord) -> ObservationResult {
    let (content, failed) = match &done.result {
        ToolResult::Ok(Value::String(text)) => (text.clone(), false),
        ToolResult::Ok(value) => (value.to_string(), false),
        ToolResult::Error(error) => (error.clone(), true),
    };
    let mut fields = vec![
        (
            "decision",
            json!(match done.decision {
                ToolDecision::Approved => "approved",
                ToolDecision::Refused => "refused",
            }),
        ),
        ("decided_by", json!(done.decided_by)),
        ("started_at", json!(done.started_at)),
        ("duration_ms", json!(done.duration_ms)),
        ("is_error", json!(failed)),
    ];
    if let Some(arguments) = &done.arguments_run {
        fields.push(("arguments_run", arguments.clone()));
    }
    ObservationResult {
        source_call_id: Some(done.id.clone()),
        content: Some(done.in_words.clone().unwrap_or(content)),
        extra: Some(extra(fields)),
    }
}

/// ATIF counts cached tokens as prompt tokens; the record keeps them apart.
const fn prompt_tokens(usage: &crate::messages::Usage) -> u64 {
    usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens
}

fn extra<'a>(fields: impl IntoIterator<Item = (&'a str, Value)>) -> Extra {
    fields
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

/// A round that answered, for the tests of what is written.
#[cfg(test)]
pub(super) fn a_round_for_tests() -> RoundRecord {
    tests::round(0, 0, Vec::new(), "Done.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting::CostBreakdown;
    use crate::messages::{StopReason, Usage};
    use crate::record::RUN_RECORD_SCHEMA_VERSION;

    pub(super) fn round(
        index: usize,
        carried: usize,
        added: Vec<Message>,
        text: &str,
    ) -> RoundRecord {
        RoundRecord {
            index,
            turn_id: "turn_1".to_string(),
            agent: None,
            delegated_by: None,
            correlation_id: format!("request_{index}"),
            api: None,
            location: None,
            provider: "local".to_string(),
            model: "scripted".to_string(),
            dispatch: index + 1,
            started_at: "2026-01-02T03:04:05.000Z".to_string(),
            duration_ms: 12,
            messages_carried: carried,
            messages_added: added,
            said_meanwhile: Vec::new(),
            images_left_out: 0,
            tools: Vec::new(),
            tool_choice: None,
            sampling: None,
            limits: None,
            instead_of: None,
            context: None,
            text: text.to_string(),
            tool_calls: Vec::new(),
            broken_call: None,
            usage_incomplete: false,
            stop_reason: Some(StopReason::EndTurn),
            usage: Usage {
                input_tokens: 100,
                output_tokens: 20,
                cache_read_tokens: 50,
                ..Usage::default()
            },
            cost: None,
            error: None,
        }
    }

    fn record(rounds: Vec<RoundRecord>, tool_calls: Vec<ToolCallRecord>) -> RunRecord {
        let mut usage = Usage::default();
        for round in &rounds {
            usage += round.usage;
        }
        RunRecord {
            schema_version: RUN_RECORD_SCHEMA_VERSION,
            started_at: "2026-01-02T03:04:05.000Z".to_string(),
            finished_at: "2026-01-02T03:04:06.000Z".to_string(),
            duration_ms: 1000,
            meta: json!({ "id": "turn_1", "acton_ai_version": "9.9.9" }),
            usage,
            cost: None,
            tools: Vec::new(),
            sampling: None,
            known_files: None,
            messages: Vec::new(),
            rounds,
            tool_calls,
        }
    }

    fn bash(id: &str) -> CalledTool {
        CalledTool {
            id: id.to_string(),
            name: "bash".to_string(),
            arguments: json!({ "command": "ls" }),
        }
    }

    fn tool_message(id: &str, content: &str) -> Message {
        Message::tool(id, content)
    }

    fn ran(round: usize, id: &str, result: ToolResult) -> ToolCallRecord {
        ToolCallRecord {
            turn_id: "turn_1".to_string(),
            agent: None,
            delegated_by: None,
            round: Some(round),
            id: id.to_string(),
            name: "bash".to_string(),
            arguments: json!({ "command": "ls" }),
            arguments_run: None,
            decision: ToolDecision::Approved,
            decided_by: "policy".to_string(),
            answered: None,
            words: None,
            started_at: "2026-01-02T03:04:05.100Z".to_string(),
            duration_ms: 7,
            result,
            in_words: None,
        }
    }

    /// A run with one tool round: ask, call `bash`, answer.
    fn tool_run() -> RunRecord {
        let mut first = round(
            0,
            0,
            vec![
                Message::system("Be brief."),
                Message::user("List the files."),
            ],
            "",
        );
        first.tool_calls = vec![bash("call_1")];
        let mut reply = Message::assistant("");
        reply.tool_calls = Some(vec![bash("call_1")]);
        let second = round(
            1,
            2,
            vec![reply, tool_message("call_1", "a.txt")],
            "One file.",
        );
        record(
            vec![first, second],
            vec![ran(0, "call_1", ToolResult::Ok(json!("a.txt")))],
        )
    }

    #[test]
    fn calls_that_share_an_id_each_keep_their_own_result() {
        let mut first = round(0, 0, vec![Message::user("List both.")], "");
        first.tool_calls = vec![bash("call_0"), bash("call_0"), bash("")];
        let run = record(
            vec![first],
            vec![
                ran(0, "call_0", ToolResult::Ok(json!("first"))),
                ran(0, "", ToolResult::Ok(json!("third"))),
                ran(0, "call_0", ToolResult::Error("second failed".to_string())),
            ],
        );

        let trajectory = run.to_atif().expect("the run made requests");

        let step = trajectory.steps.last().expect("the agent step");
        let contents: Vec<&str> = step
            .observation
            .as_ref()
            .expect("the results")
            .results
            .iter()
            .filter_map(|result| result.content.as_deref())
            .collect();
        assert_eq!(contents, ["first", "second failed", "third"]);
    }

    #[test]
    fn a_tool_round_becomes_one_agent_step_with_its_observation() {
        let trajectory = tool_run().to_atif().expect("the run made requests");

        let sources: Vec<StepSource> = trajectory.steps.iter().map(|step| step.source).collect();
        assert_eq!(
            sources,
            [
                StepSource::System,
                StepSource::User,
                StepSource::Agent,
                StepSource::Agent
            ],
            "the reply and the tool result are not repeated as steps of their own"
        );
        let ids: Vec<usize> = trajectory.steps.iter().map(|step| step.step_id).collect();
        assert_eq!(ids, [1, 2, 3, 4]);

        let call = &trajectory.steps[2];
        let asked = call.tool_calls.as_ref().expect("the call");
        assert_eq!(asked[0].function_name, "bash");
        assert_eq!(asked[0].arguments["command"], "ls");
        let result = &call.observation.as_ref().expect("the result").results[0];
        assert_eq!(result.source_call_id.as_deref(), Some("call_1"));
        assert_eq!(result.content.as_deref(), Some("a.txt"));
        assert_eq!(
            result.extra.as_ref().expect("extra")["decision"],
            "approved"
        );

        assert_eq!(trajectory.steps[3].message, "One file.");
        assert_eq!(trajectory.session_id.as_deref(), Some("turn_1"));
        assert_eq!(trajectory.agent.version, "9.9.9");
        assert_eq!(trajectory.agent.model_name.as_deref(), Some("scripted"));
    }

    #[test]
    fn cached_tokens_count_as_prompt_tokens_and_cost_is_absent_without_a_price() {
        let mut run = tool_run();
        let trajectory = run.to_atif().expect("the run made requests");
        let metrics = trajectory.steps[2].metrics.as_ref().expect("metrics");
        assert_eq!(metrics.prompt_tokens, Some(150));
        assert_eq!(metrics.cached_tokens, Some(50));
        assert_eq!(metrics.completion_tokens, Some(20));
        assert_eq!(metrics.cost_usd, None);
        let totals = trajectory.final_metrics.as_ref().expect("totals");
        assert_eq!(totals.total_prompt_tokens, Some(300));
        assert_eq!(totals.total_cost_usd, None);
        assert_eq!(totals.total_steps, Some(4));

        run.cost = Some(CostBreakdown {
            total_microusd: 2_500_000,
            ..CostBreakdown::default()
        });
        let priced = run.to_atif().expect("the run made requests");
        assert_eq!(
            priced.final_metrics.expect("totals").total_cost_usd,
            Some(2.5)
        );
    }

    #[test]
    fn a_failed_request_is_a_step_that_says_why() {
        let mut failed = round(0, 0, vec![Message::user("hi")], "");
        failed.stop_reason = Some(StopReason::Error);
        failed.error = Some("connection reset".to_string());
        failed.usage = Usage::default();
        let retried = round(1, 1, Vec::new(), "hello");

        let trajectory = record(vec![failed, retried], Vec::new())
            .to_atif()
            .expect("the run made requests");
        assert_eq!(trajectory.steps.len(), 3);
        let step = &trajectory.steps[1];
        assert_eq!(
            step.extra.as_ref().expect("extra")["error"],
            "connection reset"
        );
        assert_eq!(step.metrics, None, "no tokens were used");
        assert_eq!(trajectory.steps[2].message, "hello");
    }

    #[test]
    fn a_rewritten_history_is_marked_as_copied_context() {
        let first = round(0, 0, vec![Message::system("s"), Message::user("one")], "a");
        // Same turn, but the request no longer extends the last one.
        let second = round(
            1,
            0,
            vec![Message::system("s"), Message::user("summary of one")],
            "b",
        );
        let trajectory = record(vec![first, second], Vec::new())
            .to_atif()
            .expect("the run made requests");

        let copied: Vec<Option<bool>> = trajectory
            .steps
            .iter()
            .map(|step| step.is_copied_context)
            .collect();
        assert_eq!(copied, [None, None, None, Some(true), Some(true), None]);
    }

    #[test]
    fn history_the_caller_supplied_keeps_its_tool_results_with_their_calls() {
        let mut earlier = Message::assistant("");
        earlier.tool_calls = Some(vec![bash("old_call")]);
        let only = round(
            0,
            0,
            vec![
                Message::user("before"),
                earlier,
                tool_message("old_call", "old result"),
                Message::user("now"),
            ],
            "done",
        );
        let trajectory = record(vec![only], Vec::new())
            .to_atif()
            .expect("the run made requests");

        assert_eq!(trajectory.steps.len(), 4);
        let old = &trajectory.steps[1];
        assert_eq!(old.source, StepSource::Agent);
        assert_eq!(old.is_copied_context, Some(true));
        let result = &old.observation.as_ref().expect("its result").results[0];
        assert_eq!(result.source_call_id.as_deref(), Some("old_call"));
        assert_eq!(
            trajectory.steps[2].is_copied_context, None,
            "the new question"
        );
    }

    #[test]
    fn a_run_that_never_reached_a_model_has_no_trajectory() {
        assert_eq!(record(Vec::new(), Vec::new()).to_atif(), None);
    }

    #[test]
    fn arguments_that_are_not_an_object_are_wrapped() {
        let call = called(&CalledTool {
            id: "c".to_string(),
            name: "t".to_string(),
            arguments: json!("raw"),
        });
        assert_eq!(call.arguments["input"], "raw");
    }
}
