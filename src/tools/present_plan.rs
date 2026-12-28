//! `present_plan`: how a model shows the person its plan before it begins.
//!
//! In a conversation [held](crate::approval::desk::Guard::PlanFirst) to a
//! plan first, the approval desk puts the call to the person and waits, as
//! it does with a call that needs a yes. The tool runs once they agreed, so
//! the plan and the work are one turn, and the model keeps what it read.
//! Their no with words is what the plan should say instead.
//!
//! The tool is always offered, also while nobody waits for a plan. One that
//! came and went would change the list of tools, which stands at the start
//! of every request, and the provider's prompt cache would be lost twice for
//! each plan. A plan that nobody waits for is answered at once.
//!
//! It is not [`update_plan`](crate::tools::plan), which is how a model says
//! which step it is on while it works.

use serde_json::{json, Value};

use crate::conversation::ConversationBuilder;
use crate::error::ActonAIError;
use crate::messages::ToolDefinition;
use crate::tools::{ToolError, ToolExecutionFuture, ToolExecutorTrait};

/// The name the model calls it by.
pub const PRESENT_PLAN_TOOL: &str = "present_plan";

/// What the model is told before a message for which the person wants a plan
/// first.
///
/// A [chat session](crate::session) adds it to the conversation by itself. In
/// one that also has [`update_plan`](crate::tools::plan) it adds
/// [`PLAN_NOTE_BESIDE_UPDATE_PLAN`] instead.
pub const PLAN_NOTE: &str =
    "For the next message the user wants to read a plan before anything is changed. Look around \
     with the tools that only read, as much as you need. Then call `present_plan` with the whole \
     plan: which files and what in them, step by step, and what you are unsure of. The plan \
     reaches them only through `present_plan`: do not write it as your answer, and do not ask \
     whether they approve, because the call asks them. Change nothing before they agree. If the \
     message asks for no change, answer it without a plan.";

/// The same for a model that has [`update_plan`](crate::tools::plan) too. A
/// small model that wants to plan calls that one first, by its name, and is
/// refused.
pub const PLAN_NOTE_BESIDE_UPDATE_PLAN: &str =
    "For the next message the user wants to read a plan before anything is changed. Look around \
     with the tools that only read, as much as you need. Then call `present_plan` with the whole \
     plan: which files and what in them, step by step, and what you are unsure of. The plan \
     reaches them only through `present_plan`: do not send it to `update_plan`, which shows \
     your progress once the work has begun, do not write it as your answer, and do not ask \
     whether they approve, because the call asks them. Change nothing before they agree. If the \
     message asks for no change, answer it without a plan.";

/// Whether `note` is what a model was told before a message for which the
/// person wants a plan first.
#[must_use]
pub fn is_plan_note(note: &str) -> bool {
    [PLAN_NOTE, PLAN_NOTE_BESIDE_UPDATE_PLAN].contains(&note)
}

/// What a front end sends the model once the person agreed to a plan that
/// stands in its answer.
pub const GO_AHEAD: &str = "Go ahead with the plan.";

/// What the model hears once the person agreed. It is as true of a plan that
/// nobody waited for.
const BEGIN: &str = "The user has read the plan and said yes. Do not write it again. Your next \
                     step is the first call of the work itself. A call that needs the user's yes \
                     is asked about as usual.";

/// What people type to agree to something, in small letters.
const YES: [&str; 9] = [
    "yes", "y", "yep", "yeah", "ok", "okay", "sure", "go", "go ahead",
];

/// Whether `text` is nothing but a yes.
///
/// A plan that the model wrote as its answer isn't agreed to with a typed
/// yes: the model may have asked something else. A front end can say so, once,
/// before it sends one.
#[must_use]
pub fn is_bare_yes(text: &str) -> bool {
    let text = text.trim().trim_end_matches(['.', '!']).to_lowercase();
    YES.contains(&text.as_str())
}

/// The plan in a call of `tool`. `None` for every other tool, and for a call
/// with no plan in it.
#[must_use]
pub fn plan_in<'a>(tool: &str, arguments: &'a Value) -> Option<&'a str> {
    (tool == PRESENT_PLAN_TOOL)
        .then(|| read(arguments).ok())
        .flatten()
}

/// The first line of a plan that says something, without the marks of a
/// heading or a list, to name the plan by.
#[must_use]
pub fn first_line(plan: &str) -> &str {
    let marks = |mark: char| mark.is_whitespace() || matches!(mark, '#' | '*' | '-' | '>');
    plan.lines()
        .map(|line| line.trim_start_matches(marks).trim_end_matches(marks))
        .find(|line| !line.is_empty())
        .unwrap_or_default()
}

/// The tool, to give to a conversation.
#[derive(Clone, Copy, Debug, Default)]
pub struct PresentPlan;

impl PresentPlan {
    /// Gives a conversation the tool.
    ///
    /// # Errors
    ///
    /// When the conversation already has a tool of this name.
    pub fn install(builder: ConversationBuilder) -> Result<ConversationBuilder, ActonAIError> {
        builder.with_tool_executor(Self::definition(), Self)
    }

    /// The tool as a model is told about it.
    #[must_use]
    pub fn definition() -> ToolDefinition {
        ToolDefinition {
            name: PRESENT_PLAN_TOOL.to_string(),
            description: "Show the user your plan and wait for their yes. Use it only when you \
                          were told that they want to read a plan first."
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "string",
                        "description": "The whole plan, in Markdown."
                    }
                },
                "required": ["plan"]
            }),
            idempotent: true,
            parallel: false,
        }
    }
}

impl ToolExecutorTrait for PresentPlan {
    fn execute(&self, args: Value) -> ToolExecutionFuture {
        Box::pin(async move { read(&args).map(|_| Value::from(BEGIN)) })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        read(args).map(|_| ())
    }
}

/// The plan in a call's arguments.
pub(crate) fn read(args: &Value) -> Result<&str, ToolError> {
    let plan = args.get("plan").and_then(Value::as_str).map(str::trim);
    plan.filter(|plan| !plan.is_empty()).ok_or_else(|| {
        ToolError::validation_failed(
            PRESENT_PLAN_TOOL,
            "`plan` must hold the whole plan as text, so the user has something to read",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_read_from_the_call_that_shows_one() {
        let plan = json!({ "plan": " 1. Look.\n2. Write. " });
        assert_eq!(
            plan_in(PRESENT_PLAN_TOOL, &plan),
            Some("1. Look.\n2. Write.")
        );
        assert_eq!(plan_in("bash", &plan), None);
        for empty in [json!({}), json!({ "plan": " " }), json!({ "plan": 3 })] {
            assert_eq!(plan_in(PRESENT_PLAN_TOOL, &empty), None);
        }
    }

    #[test]
    fn a_plan_is_named_by_its_first_line() {
        assert_eq!(first_line("\n## Tidy up\n\n1. Look"), "Tidy up");
        assert_eq!(first_line("**The plan**\n- one"), "The plan");
        assert_eq!(first_line("1. Look at a.txt"), "1. Look at a.txt");
        assert_eq!(first_line("---\n"), "");
    }
}
