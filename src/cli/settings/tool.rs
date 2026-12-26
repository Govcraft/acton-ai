//! The tool a chat's model looks the chat's own settings up with.
//!
//! A model asked "where is your config file?" has only the files it can
//! see to go by, and the one in the workspace is not always the one the
//! chat was started with. This tool asks the settings keeper, which knows:
//! the file a chat runs on, every setting, its value and where the value
//! came from. It reads. A key is never in the answer, only whether one is
//! set. A person changes a setting with `/settings` or `/model`, and the
//! answer says so.

use std::time::Duration;

use acton_reactive::prelude::*;
use serde_json::{json, Value};

use super::keeper::Look;
use super::{Entry, Kind, Sheet, When};
use crate::approval::SETTINGS_TOOL;
use crate::conversation::ConversationBuilder;
use crate::error::ActonAIError;
use crate::messages::ToolDefinition;
use crate::tools::{ToolError, ToolExecutionFuture, ToolExecutorTrait};

/// How long the keeper has to answer. It answers from memory.
const KEEPER_REPLY: Duration = Duration::from_secs(5);

/// Gives `builder`'s conversation the tool, answered by `keeper`.
pub(crate) fn install(
    builder: ConversationBuilder,
    keeper: ActorHandle,
) -> Result<ConversationBuilder, ActonAIError> {
    builder.with_tool_executor(definition(), SettingsTool { keeper })
}

fn definition() -> ToolDefinition {
    ToolDefinition {
        name: SETTINGS_TOOL.to_string(),
        description: "Look up this chat's own settings: the configuration file acton-ai is \
                      running on, the session, provider, model, approval mode, sandbox and the \
                      rest, each with where its value came from. Use it for any question about \
                      acton-ai's settings or its config file, instead of searching for files: \
                      a config file in the workspace may not be the one in use. Read-only."
            .to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {},
            "required": []
        }),
        idempotent: true,
        parallel: true,
    }
}

#[derive(Debug)]
struct SettingsTool {
    keeper: ActorHandle,
}

impl ToolExecutorTrait for SettingsTool {
    fn execute(&self, _args: Value) -> ToolExecutionFuture {
        let keeper = self.keeper.clone();
        Box::pin(async move {
            let sheet = keeper
                .ask_with_timeout(Look, KEEPER_REPLY)
                .await
                .map_err(|error| {
                    ToolError::execution_failed(
                        SETTINGS_TOOL,
                        format!("the settings could not be read: {error}"),
                    )
                })?;
            Ok(told(&sheet))
        })
    }

    fn validate_args(&self, _args: &Value) -> Result<(), ToolError> {
        Ok(())
    }
}

/// The settings as the model reads them.
fn told(sheet: &Sheet) -> Value {
    let file = super::tilde(&sheet.file);
    json!({
        "config_file": {
            // The whole path is the one a file tool takes; the short form
            // is the one the person sees in `/settings`.
            "path": sheet.file.display().to_string(),
            "shown_as": file,
            "exists": sheet.file_exists,
            "note": "The file this chat was started with and the one a saved change is \
                     written to. Another config file in the workspace is not in use.",
        },
        "settings": sheet.entries.iter().map(setting).collect::<Vec<_>>(),
        "to_change": "The person changes a setting by typing `/settings NAME VALUE` in the \
                      chat, which writes it to the config file, with `--session` to keep \
                      it to this session, or `/model NAME` for another model. A change \
                      that loosens safety is kept to the chat unless they add `--save`. You cannot change one: tell them the command.",
    })
}

fn setting(entry: &Entry) -> Value {
    let mut told = json!({
        "name": entry.word,
        "is": entry.name,
        // What the list shows. For an API key that is whether one is set,
        // never the key.
        "value": entry.shown,
        "from": entry.source.shown(),
    });
    if let Value::Object(map) = &mut told {
        if let Some(key) = entry.key_shown() {
            map.insert("config_key".to_string(), json!(key));
        }
        if let Some(next) = &entry.next {
            map.insert("saved_for_next_chat".to_string(), json!(next));
        }
        let changes = match (&entry.kind, entry.changes(), entry.when) {
            (Kind::Fixed(why), _, _) => why.clone(),
            (_, false, _) => "not changed from the chat".to_string(),
            (_, true, When::AtOnce) => "can change in this chat".to_string(),
            (_, true, When::NextChat) => "a saved change starts with the next chat".to_string(),
        };
        map.insert("changes".to_string(), json!(changes));
    }
    told
}

#[cfg(test)]
mod tests {
    use super::super::catalog::tests::{running, sheet_of, FILE};
    use super::*;

    #[test]
    fn the_answer_names_the_file_in_use_and_never_a_key() {
        let sheet = sheet_of(FILE, Some(&running()));
        let told = told(&sheet);
        assert_eq!(told["config_file"]["path"], "/somewhere/acton-ai.toml");
        let text = told.to_string();
        assert!(!text.contains("sk-ant-not-a-real-key"), "{text}");
        assert!(text.contains("/settings NAME VALUE"));

        let settings = told["settings"].as_array().expect("a list");
        let named = |name: &str| {
            settings
                .iter()
                .find(|setting| setting["name"] == name)
                .unwrap_or_else(|| panic!("{name} is listed"))
        };
        assert_eq!(named("provider")["value"], "local");
        assert_eq!(named("provider")["from"], "config file");
        assert_eq!(
            named("temperature")["config_key"],
            "providers.local.temperature"
        );
        assert_eq!(named("session")["value"], "stats");
        assert_eq!(
            named("context")["changes"],
            "a saved change starts with the next chat"
        );
    }

    /// No listed value is a provider's address, so a credential written
    /// into one stays out of what the model is told.
    #[test]
    fn a_credential_inside_an_address_is_not_told() {
        let file = FILE.replace(
            "[providers.local]",
            "[providers.elsewhere]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
             base_url = \"https://someone:hunter2-in-the-address@api.example.com/v1\"\n\n\
             [providers.local]",
        );
        assert!(file.contains("hunter2-in-the-address"), "the file names it");
        let told = told(&sheet_of(&file, Some(&running()))).to_string();
        assert!(!told.contains("hunter2-in-the-address"), "{told}");
        assert!(!told.contains("someone:"), "{told}");
    }

    #[test]
    fn the_description_is_small_enough_to_send_with_every_request() {
        let definition = definition();
        assert!(
            definition.description.len() < 500,
            "{}",
            definition.description.len()
        );
        assert!(crate::approval::needs_approval("bash"));
        assert!(!crate::approval::needs_approval(SETTINGS_TOOL));
    }
}
