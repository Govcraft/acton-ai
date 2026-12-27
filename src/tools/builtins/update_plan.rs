//! The `update_plan` built-in tool: the model writes down what it is doing.
//!
//! Unusual among the built-ins in that it *does* nothing. There is no file to
//! read, no process to spawn, no socket to open — the whole tool is
//! [`Plan::parse`](crate::tools::plan::Plan::parse) plus the echo of what it
//! recorded. The observable effect happens one level up: the prompt round loop
//! recognizes a successful `update_plan` result and broadcasts
//! [`PlanUpdated`](crate::messages::PlanUpdated), which is how a UI, a log,
//! or an operator's status line learns what the model thinks it is doing.
//!
//! Because the executor is pure, a refused plan costs nothing and is worth
//! being strict about: the refusal comes back to the model as an ordinary tool
//! result naming the problem, and models correct these on the next round.
//!
//! The plan on record has exactly one owner, the prompt loop that is serving
//! the turn, so this tool never holds a handle to it. A model that has run out
//! of ideas tends to send the plan it already sent, and "recorded" a second
//! time tells it nothing. So the loop compares each call with the plan it
//! holds, using [`mark_unchanged_plan`], and marks a repeat in the call's
//! arguments under [`PLAN_UNCHANGED_ARG`]. The tool then answers `unchanged`
//! and names the step to do next.

use crate::messages::ToolDefinition;
use crate::tools::plan::{Plan, PlanStepStatus, RawPlanStep, UPDATE_PLAN_TOOL};
use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use serde::Deserialize;
use serde_json::{json, Value};

/// The argument key the prompt loop marks a plan sent again unchanged under.
///
/// Underscore-prefixed so it reads as internal: the model never supplies it,
/// and the input schema does not advertise it.
pub(crate) const PLAN_UNCHANGED_ARG: &str = "_unchanged";

/// What the model sends when it calls `update_plan`.
#[derive(Debug, Deserialize)]
struct UpdatePlanArgs {
    /// The steps, in order.
    steps: Vec<RawPlanStep>,
    /// An optional note about the plan as a whole.
    #[serde(default)]
    note: Option<String>,
    /// Set by the prompt loop, never by the model: this is the plan already
    /// on record.
    #[serde(rename = "_unchanged", default)]
    unchanged: bool,
}

/// A call that passed validation.
#[derive(Debug)]
struct PlanUpdate {
    /// The plan the call carries.
    plan: Plan,
    /// Whether it is the plan the turn had already recorded.
    unchanged: bool,
}

/// Returns the call's arguments, marked when they carry the plan on record.
///
/// Pure. `recorded` is the plan the turn holds, `None` before its first. The
/// mark is the prompt loop's alone: one that arrives in the model's own
/// arguments is removed, so a model cannot tell itself that nothing changed.
/// Arguments that are not a valid plan come back without a mark, and the tool
/// refuses them as it always did.
pub(crate) fn mark_unchanged_plan(mut arguments: Value, recorded: Option<&Plan>) -> Value {
    if let Value::Object(map) = &mut arguments {
        map.remove(PLAN_UNCHANGED_ARG);
    }
    let unchanged = recorded.is_some_and(|recorded| {
        UpdatePlanTool::update_from_args(&arguments).is_ok_and(|update| update.plan == *recorded)
    });
    if unchanged {
        if let Value::Object(map) = &mut arguments {
            map.insert(PLAN_UNCHANGED_ARG.to_string(), Value::Bool(true));
        }
    }
    arguments
}

/// What the model is told when it sends the plan it already sent.
///
/// It says that the call changed nothing and what to do instead, by name: a
/// model that repeats its plan has usually lost the thread between planning
/// and doing, and the step's own title is the shortest way back.
fn unchanged_message(plan: &Plan) -> String {
    match plan.next_open() {
        Some(step) => format!(
            "This is the same plan that is already recorded, so this call changed nothing. \
             Sending the plan again does not move the task forward. The next step is \
             \"{}\": do that step now, with the tool it needs, and update the plan when \
             the step is finished.",
            step.title()
        ),
        None => "This is the same plan that is already recorded, so this call changed \
                 nothing. Every step in it is completed. If the task is finished, reply \
                 with your answer instead of calling update_plan again."
            .to_string(),
    }
}

/// The `update_plan` tool executor.
///
/// Validates a model-supplied plan and echoes back the normalized version.
/// Holds no state and touches nothing outside its arguments.
#[derive(Debug, Default, Clone)]
pub struct UpdatePlanTool;

impl UpdatePlanTool {
    /// Creates a new `update_plan` tool.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        ToolConfig::new(ToolDefinition {
            // Validate-and-echo over its own arguments: sending the same
            // plan twice records the same plan, so checkpoint resume may
            // safely re-run a call a crash left uncertain.
            idempotent: true,
            parallel: false,
            name: UPDATE_PLAN_TOOL.to_string(),
            description: "Maintain a structured plan for the current task and show your \
                 progress through it. Use it only for genuinely multi-step work: skip \
                 planning entirely for trivial tasks, and never send a single-step plan \
                 — it will be rejected. Send the WHOLE plan on every call, not a diff. \
                 Keep at most one step 'in_progress' at a time, and call update_plan \
                 again immediately after completing a step, marking it 'completed' and \
                 the next step 'in_progress'. Steps are short, distinct phrases."
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "The complete ordered list of steps, resent in full on every call. At least two steps: a plan too small to split is a plan not worth sending.",
                        "minItems": crate::tools::plan::MIN_PLAN_STEPS,
                        "maxItems": crate::tools::plan::MAX_PLAN_STEPS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {
                                    "type": "string",
                                    "description": "What this step does, in a few words"
                                },
                                "status": {
                                    "type": "string",
                                    "description": "Where this step stands; at most one step may be 'in_progress'",
                                    "enum": PlanStepStatus::all()
                                        .iter()
                                        .map(|status| status.as_str())
                                        .collect::<Vec<_>>()
                                }
                            },
                            "required": ["title", "status"]
                        }
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional one-line note about the plan or why it changed"
                    }
                },
                "required": ["steps"]
            }),
        })
    }

    /// Validates model-supplied arguments into a plan.
    ///
    /// The single place arguments become a [`Plan`], so `execute` and
    /// `validate_args` cannot disagree about what is acceptable.
    ///
    /// # Errors
    ///
    /// A validation [`ToolError`] whose message is the sentence handed back to
    /// the model: either serde's account of unusable JSON, or the
    /// [`PlanError`](crate::tools::plan::PlanError) naming the broken rule.
    fn update_from_args(args: &Value) -> Result<PlanUpdate, ToolError> {
        let args: UpdatePlanArgs = serde_json::from_value(args.clone()).map_err(|e| {
            ToolError::validation_failed(UPDATE_PLAN_TOOL, format!("invalid arguments: {e}"))
        })?;

        let plan = Plan::parse(&args.steps, args.note.as_deref())
            .map_err(|e| ToolError::validation_failed(UPDATE_PLAN_TOOL, e.to_string()))?;
        Ok(PlanUpdate {
            plan,
            unchanged: args.unchanged,
        })
    }

    /// Renders a validated call as the tool's result value.
    ///
    /// The normalized plan is echoed back under `plan` for two readers: the
    /// model, which sees exactly what was recorded rather than what it sent,
    /// and the round loop, which reads it back out with
    /// [`plan_from_tool_result`](crate::tools::plan::plan_from_tool_result) to
    /// broadcast it. A plan sent again unchanged is answered with the status
    /// `unchanged` and a `message` naming the step to do next.
    fn result_value(update: &PlanUpdate) -> Result<Value, ToolError> {
        let plan = &update.plan;
        let encoded = serde_json::to_value(plan).map_err(|e| {
            ToolError::execution_failed(UPDATE_PLAN_TOOL, format!("could not encode the plan: {e}"))
        })?;

        let mut result = json!({
            "status": if update.unchanged { "unchanged" } else { "recorded" },
            "plan": encoded,
            "completed": plan.completed_count(),
            "total": plan.step_count(),
        });
        if update.unchanged {
            result["message"] = Value::String(unchanged_message(plan));
        }
        Ok(result)
    }
}

impl ToolExecutorTrait for UpdatePlanTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        Box::pin(async move {
            let update = Self::update_from_args(&args)?;
            Self::result_value(&update)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        Self::update_from_args(args).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::plan::plan_from_tool_result;

    fn valid_args() -> Value {
        json!({
            "steps": [
                {"title": "read the failing test", "status": "completed"},
                {"title": "fix the parser", "status": "in_progress"},
                {"title": "run the suite", "status": "pending"},
            ],
            "note": "parser first, then the suite",
        })
    }

    #[tokio::test]
    async fn a_valid_plan_is_recorded_and_echoed_back() {
        let result = UpdatePlanTool::new()
            .execute(valid_args())
            .await
            .expect("a well-formed plan is recorded");

        assert_eq!(result["status"], "recorded");
        assert_eq!(result["completed"], 1);
        assert_eq!(result["total"], 3);

        // The echo is what the model reads back, and what the round loop
        // broadcasts — so it has to be a plan again, not just plan-shaped.
        let plan = plan_from_tool_result(UPDATE_PLAN_TOOL, &result)
            .expect("the result must carry a recoverable plan");
        assert_eq!(plan.step_count(), 3);
        assert_eq!(
            plan.in_progress().map(|step| step.title().as_str()),
            Some("fix the parser")
        );
    }

    /// The plan `valid_args` carries, as the turn would hold it.
    fn recorded() -> Plan {
        UpdatePlanTool::update_from_args(&valid_args())
            .expect("valid")
            .plan
    }

    #[test]
    fn the_plan_on_record_sent_again_is_marked() {
        let marked = mark_unchanged_plan(valid_args(), Some(&recorded()));

        assert_eq!(marked[PLAN_UNCHANGED_ARG], true);
        assert_eq!(marked["steps"], valid_args()["steps"], "nothing else moves");
    }

    #[test]
    fn a_plan_that_reads_the_same_after_tidying_is_marked() {
        let mut padded = valid_args();
        padded["steps"][1]["title"] = json!("  fix the parser ");

        let marked = mark_unchanged_plan(padded, Some(&recorded()));

        assert_eq!(marked[PLAN_UNCHANGED_ARG], true);
    }

    #[test]
    fn a_plan_that_moved_is_not_marked() {
        let mut moved = valid_args();
        moved["steps"][1]["status"] = json!("completed");
        moved["steps"][2]["status"] = json!("in_progress");
        assert!(mark_unchanged_plan(moved, Some(&recorded()))
            .get(PLAN_UNCHANGED_ARG)
            .is_none());

        // A new note is a change the plan's readers have not seen yet.
        let mut renoted = valid_args();
        renoted["note"] = json!("the suite first after all");
        assert!(mark_unchanged_plan(renoted, Some(&recorded()))
            .get(PLAN_UNCHANGED_ARG)
            .is_none());
    }

    #[test]
    fn a_first_plan_is_not_marked() {
        assert!(mark_unchanged_plan(valid_args(), None)
            .get(PLAN_UNCHANGED_ARG)
            .is_none());
    }

    #[test]
    fn the_mark_is_not_the_models_to_set() {
        let mut claimed = valid_args();
        claimed[PLAN_UNCHANGED_ARG] = json!(true);
        assert!(
            mark_unchanged_plan(claimed.clone(), None)
                .get(PLAN_UNCHANGED_ARG)
                .is_none(),
            "a first plan is new whatever the model says about it"
        );

        // Not even a value that would fail to parse survives.
        claimed[PLAN_UNCHANGED_ARG] = json!("yes");
        let marked = mark_unchanged_plan(claimed, Some(&recorded()));
        assert_eq!(marked[PLAN_UNCHANGED_ARG], true);
    }

    #[test]
    fn arguments_that_are_no_plan_pass_through_unmarked() {
        for args in [
            Value::Null,
            json!("steps"),
            json!({}),
            json!({"steps": [{"title": "only one", "status": "pending"}]}),
        ] {
            assert_eq!(
                mark_unchanged_plan(args.clone(), Some(&recorded())),
                args,
                "the tool refuses these itself"
            );
        }
    }

    #[tokio::test]
    async fn an_unchanged_plan_is_answered_with_the_step_to_do_next() {
        let result = UpdatePlanTool::new()
            .execute(mark_unchanged_plan(valid_args(), Some(&recorded())))
            .await
            .expect("a repeated plan is still a valid plan");

        assert_eq!(result["status"], "unchanged");
        let message = result["message"].as_str().expect("a message");
        assert!(message.contains("changed nothing"), "{message}");
        assert!(
            message.contains("The next step is \"fix the parser\""),
            "the step in progress is named: {message}"
        );
        assert!(!message.contains("  "), "no runs of spaces: {message:?}");

        // The round loop and the plan's subscribers still read the plan.
        assert_eq!(
            plan_from_tool_result(UPDATE_PLAN_TOOL, &result),
            Some(recorded())
        );
        assert_eq!(result["completed"], 1);
        assert_eq!(result["total"], 3);
    }

    #[tokio::test]
    async fn an_unchanged_plan_with_nothing_in_progress_names_the_first_pending_step() {
        let args = json!({
            "steps": [
                {"title": "read the failing test", "status": "completed"},
                {"title": "fix the parser", "status": "pending"},
                {"title": "run the suite", "status": "pending"},
            ],
        });
        let recorded = UpdatePlanTool::update_from_args(&args).expect("valid").plan;

        let result = UpdatePlanTool::new()
            .execute(mark_unchanged_plan(args, Some(&recorded)))
            .await
            .expect("valid");

        let message = result["message"].as_str().expect("a message");
        assert!(
            message.contains("The next step is \"fix the parser\""),
            "{message}"
        );
    }

    #[tokio::test]
    async fn an_unchanged_finished_plan_asks_for_the_answer() {
        let args = json!({
            "steps": [
                {"title": "fix the parser", "status": "completed"},
                {"title": "run the suite", "status": "completed"},
            ],
        });
        let recorded = UpdatePlanTool::update_from_args(&args).expect("valid").plan;

        let result = UpdatePlanTool::new()
            .execute(mark_unchanged_plan(args, Some(&recorded)))
            .await
            .expect("valid");

        assert_eq!(result["status"], "unchanged");
        let message = result["message"].as_str().expect("a message");
        assert!(
            message.contains("Every step in it is completed"),
            "{message}"
        );
        assert!(message.contains("reply with your answer"), "{message}");
        assert!(!message.contains("  "), "no runs of spaces: {message:?}");
    }

    #[tokio::test]
    async fn a_plan_that_is_new_carries_no_message() {
        let result = UpdatePlanTool::new()
            .execute(valid_args())
            .await
            .expect("valid");

        assert_eq!(result["status"], "recorded");
        assert!(result.get("message").is_none(), "{result}");
    }

    #[tokio::test]
    async fn the_echoed_plan_is_normalized_rather_than_repeated() {
        let result = UpdatePlanTool::new()
            .execute(json!({
                "steps": [
                    {"title": "  tidy the imports  ", "status": "pending"},
                    {"title": "run the lints", "status": "pending"},
                ],
                "note": "   ",
            }))
            .await
            .expect("padding is not a failure");

        assert_eq!(result["plan"]["steps"][0]["title"], "tidy the imports");
        assert!(
            result["plan"]["note"].is_null(),
            "a blank note is recorded as absent: {result}"
        );
    }

    #[tokio::test]
    async fn two_steps_in_progress_are_refused_with_a_usable_sentence() {
        let error = UpdatePlanTool::new()
            .execute(json!({
                "steps": [
                    {"title": "a", "status": "in_progress"},
                    {"title": "b", "status": "in_progress"},
                ],
            }))
            .await
            .expect_err("only one step may be in flight");

        let message = error.to_string();
        assert!(
            message.contains("plan steps 1 and 2 are both in_progress"),
            "the model must be told which steps clash: {message}"
        );
    }

    #[tokio::test]
    async fn an_empty_plan_is_refused() {
        let error = UpdatePlanTool::new()
            .execute(json!({"steps": []}))
            .await
            .expect_err("a plan needs steps");

        assert!(error.to_string().contains("at least two"), "{error}");
    }

    #[tokio::test]
    async fn a_single_step_plan_is_refused_with_a_corrective_message() {
        let error = UpdatePlanTool::new()
            .execute(json!({
                "steps": [{"title": "do the whole task", "status": "in_progress"}],
            }))
            .await
            .expect_err("a single-step plan is the tool's own anti-pattern");

        // The message must tell the model what to do instead — split the
        // work, or skip planning — not merely that it was wrong.
        let message = error.to_string();
        assert!(message.contains("at least two"), "{message}");
        assert!(message.contains("skip planning"), "{message}");
    }

    #[tokio::test]
    async fn malformed_arguments_are_refused_rather_than_panicking() {
        let tool = UpdatePlanTool::new();

        for args in [
            json!({}),
            json!({"steps": "not an array"}),
            json!({"steps": [{"status": "pending"}]}),
            json!({"steps": [{"title": "a", "status": "done"}]}),
        ] {
            let error = tool
                .execute(args.clone())
                .await
                .expect_err("model-supplied arguments are untrusted");
            assert!(
                error.to_string().contains("invalid arguments"),
                "{args} -> {error}"
            );
        }
    }

    #[tokio::test]
    async fn validate_args_agrees_with_execute() {
        let tool = UpdatePlanTool::new();

        assert!(tool.validate_args(&valid_args()).is_ok());
        assert!(tool.execute(valid_args()).await.is_ok());

        let bad = json!({"steps": [{"title": "  ", "status": "pending"}]});
        assert!(tool.validate_args(&bad).is_err());
        assert!(tool.execute(bad).await.is_err());
    }

    #[test]
    fn the_tool_needs_no_sandbox() {
        // It reads its arguments and returns a value. There is nothing here
        // for a subprocess to contain.
        assert!(!UpdatePlanTool::new().requires_sandbox());
    }

    #[test]
    fn the_offered_schema_names_the_three_statuses() {
        let config = UpdatePlanTool::config();
        assert_eq!(config.definition.name, UPDATE_PLAN_TOOL);

        let schema = &config.definition.input_schema;
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["required"], json!(["steps"]));

        let statuses = &schema["properties"]["steps"]["items"]["properties"]["status"]["enum"];
        assert_eq!(
            statuses,
            &json!(["pending", "in_progress", "completed"]),
            "the schema must offer exactly the statuses the parser accepts"
        );
    }
}
