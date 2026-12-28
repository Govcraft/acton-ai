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
pub(crate) fn is_plan_note(note: &str) -> bool {
    [PLAN_NOTE, PLAN_NOTE_BESIDE_UPDATE_PLAN].contains(&note)
}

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
