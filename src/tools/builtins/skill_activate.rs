//! Activate skill built-in tool.
//!
//! Activates a skill and returns its full instructions.

use crate::messages::ToolDefinition;
use crate::skills::SkillRegistry;
use crate::tools::{ToolConfig, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;

/// The name the model calls the tool by.
pub(crate) const ACTIVATE_SKILL_TOOL: &str = "activate_skill";

/// Activate skill tool executor.
///
/// Activates a skill by name and returns its full instructions.
#[derive(Debug)]
pub struct ActivateSkillTool {
    /// Reference to the skill registry
    registry: Arc<SkillRegistry>,
}

/// Arguments for the activate_skill tool.
#[derive(Debug, Deserialize)]
struct ActivateSkillArgs {
    /// Name of the skill to activate
    name: String,
}

/// Result of activating a skill.
#[derive(Debug, Serialize)]
struct ActivateSkillResult {
    /// Skill name
    name: String,
    /// Skill description
    description: String,
    /// Full instructions content
    instructions: String,
    /// Path to the skill file
    path: String,
    /// Tags associated with the skill
    tags: Vec<String>,
}

impl ActivateSkillTool {
    /// Creates a new activate skill tool with the given registry.
    #[must_use]
    pub fn new(registry: Arc<SkillRegistry>) -> Self {
        Self { registry }
    }

    /// Returns the tool configuration for registration.
    #[must_use]
    pub fn config() -> ToolConfig {
        ToolConfig::new(ToolDefinition {
            idempotent: false,
            parallel: false,
            name: ACTIVATE_SKILL_TOOL.to_string(),
            description: "Activate a skill and receive its full instructions. Call list_skills first to see available skills.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill to activate"
                    }
                },
                "required": ["name"]
            }),
        })
    }
}

impl ToolExecutorTrait for ActivateSkillTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let registry = Arc::clone(&self.registry);

        Box::pin(async move {
            let args: ActivateSkillArgs = serde_json::from_value(args).map_err(|e| {
                ToolError::validation_failed("activate_skill", format!("invalid arguments: {e}"))
            })?;

            if args.name.is_empty() {
                return Err(ToolError::validation_failed(
                    "activate_skill",
                    "skill name cannot be empty",
                ));
            }

            let skill = registry.get(&args.name).ok_or_else(|| {
                ToolError::execution_failed(
                    "activate_skill",
                    format!("skill '{}' not found", args.name),
                )
            })?;

            let result = ActivateSkillResult {
                name: skill.name().to_string(),
                description: skill.description().to_string(),
                instructions: skill.instructions().to_string(),
                path: skill.info.path.display().to_string(),
                tags: skill.info.tags.clone(),
            };

            Ok(json!(result))
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        let args: ActivateSkillArgs = serde_json::from_value(args.clone()).map_err(|e| {
            ToolError::validation_failed("activate_skill", format!("invalid arguments: {e}"))
        })?;

        if args.name.is_empty() {
            return Err(ToolError::validation_failed(
                "activate_skill",
                "skill name cannot be empty",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skills::{LoadedSkill, SkillInfo};

    fn create_test_registry() -> Arc<SkillRegistry> {
        let mut registry = SkillRegistry::new();

        registry.add(LoadedSkill {
            info: SkillInfo {
                name: "code-review".to_string(),
                description: "Review code for quality".to_string(),
                path: std::path::PathBuf::from("/skills/code-review.md"),
                tags: vec!["code".to_string(), "review".to_string()],
            },
            content: "# Code Review\n\nReview the code carefully.".to_string(),
            triggers: vec![],
            enabled_by_default: false,
        });

        Arc::new(registry)
    }

    #[tokio::test]
    async fn activate_existing_skill() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool
            .execute(json!({
                "name": "code-review"
            }))
            .await
            .unwrap();

        assert_eq!(result["name"], "code-review");
        assert_eq!(result["description"], "Review code for quality");
        assert!(result["instructions"]
            .as_str()
            .unwrap()
            .contains("Code Review"));
        assert_eq!(result["path"], "/skills/code-review.md");
    }

    #[tokio::test]
    async fn activate_nonexistent_skill() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool
            .execute(json!({
                "name": "nonexistent"
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not found"));
    }

    #[tokio::test]
    async fn activate_empty_name_fails() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool
            .execute(json!({
                "name": ""
            }))
            .await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("cannot be empty"));
    }

    #[tokio::test]
    async fn activate_missing_name_fails() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool.execute(json!({})).await;

        assert!(result.is_err());
    }

    #[test]
    fn config_has_correct_schema() {
        let config = ActivateSkillTool::config();
        assert_eq!(config.definition.name, "activate_skill");
        assert!(config.definition.description.contains("Activate a skill"));

        let schema = &config.definition.input_schema;
        assert!(schema["properties"]["name"].is_object());
        let required = schema["required"].as_array().unwrap();
        assert!(required.contains(&json!("name")));
    }

    #[test]
    fn validate_args_empty_name() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool.validate_args(&json!({"name": ""}));
        assert!(result.is_err());
    }

    #[test]
    fn validate_args_valid() {
        let registry = create_test_registry();
        let tool = ActivateSkillTool::new(registry);

        let result = tool.validate_args(&json!({"name": "code-review"}));
        assert!(result.is_ok());
    }
}
