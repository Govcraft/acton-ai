//! The tool a chat's model looks the chat's own settings up with.
//!
//! A model asked "where is your config file?" has only the files it can
//! see to go by, and the one in the workspace is not always the one the
//! chat was started with. This tool asks the settings keeper, which knows:
//! the file a chat runs on, every setting, its value and where the value
//! came from. A key is never in the answer, only whether one is set.
//!
//! The same tool lets the model propose a change to a few settings: how
//! hard it thinks, how freely it samples, and a move to another local
//! provider. The proposal goes to the keeper, which asks the person on
//! the screen, whatever the approval mode. The tool changes nothing and
//! could not: the person's key is what the keeper acts on. Everything
//! else a person changes with `/settings` or `/model`, and the answer
//! says so.

use std::time::Duration;

use acton_reactive::prelude::*;
use serde_json::{json, Value};
use tokio::sync::watch;

use super::keeper::{Look, Outcome, Propose};
use super::{Entry, Kind, Sheet, When};
use crate::approval::SETTINGS_TOOL;
use crate::conversation::ConversationBuilder;
use crate::error::ActonAIError;
use crate::messages::ToolDefinition;
use crate::tools::{ToolError, ToolExecutionFuture, ToolExecutorTrait};

/// How long the keeper has to answer. It answers from memory.
const KEEPER_REPLY: Duration = Duration::from_secs(5);

/// How long a person has to answer a proposal: as long as they like, as
/// for a call that waits for their yes.
const PERSON_REPLY: Duration = Duration::from_secs(365 * 24 * 60 * 60);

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
                      a config file in the workspace may not be the one in use. With \
                      `propose` it asks the person to change your reasoning effort, \
                      temperature or provider. For any other setting they want changed, \
                      such as the sandbox or the approval mode, call it with `propose` too: \
                      it tells you the command for them to type."
            .to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "propose": {
                    "type": "object",
                    "description": "Leave out to read. The person is asked and may say no.",
                    "properties": {
                        "setting": {"type": "string", "description": "Its `name` in the list."},
                        "value": {"type": "string"},
                        "reason": {"type": "string", "description": "One short sentence."}
                    },
                    "required": ["setting", "value", "reason"]
                }
            },
            "required": []
        }),
        // A proposal asks a person something, so a call is not repeated
        // for free and two are not put to them side by side.
        idempotent: false,
        parallel: false,
    }
}

#[derive(Debug)]
struct SettingsTool {
    keeper: ActorHandle,
}

impl ToolExecutorTrait for SettingsTool {
    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let keeper = self.keeper.clone();
        Box::pin(async move {
            if let Some(asked) = proposal_in(&args) {
                let (named, value, reason) = asked?;
                // Held until the keeper answers. A stopped turn drops
                // this future, and with it the question on the screen.
                let (_held, leash) = watch::channel(());
                let outcome = keeper
                    .ask_with_timeout(
                        Propose {
                            named,
                            value,
                            reason,
                            leash,
                        },
                        PERSON_REPLY,
                    )
                    .await
                    .map_err(|error| {
                        ToolError::execution_failed(
                            SETTINGS_TOOL,
                            format!("the proposal could not be made: {error}"),
                        )
                    })?;
                return Ok(proposed(&outcome));
            }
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

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        proposal_in(args).map_or(Ok(()), |asked| asked.map(|_| ()))
    }

    /// A proposal waits for the person's key, for as long as they take.
    /// A read is answered from memory and keeps the turn's limit.
    fn waits_for_person(&self, args: &Value) -> bool {
        proposal_in(args).is_some()
    }
}

/// The proposal a call carries, when it carries one: the setting, the
/// value and the reason.
fn proposal_in(args: &Value) -> Option<Result<(String, String, String), ToolError>> {
    let propose = args.get("propose").filter(|propose| !propose.is_null())?;
    let text = |field: &str| match propose.get(field) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        // A number is how a model writes a temperature.
        Some(Value::Number(number)) => Ok(number.to_string()),
        _ => Err(ToolError::validation_failed(
            SETTINGS_TOOL,
            format!("`propose` needs `{field}` as text"),
        )),
    };
    Some((|| Ok((text("setting")?, text("value")?, text("reason")?)))())
}

/// What became of a proposal, as the model reads it. A word a person
/// would have to type is never part of it.
fn proposed(outcome: &Outcome) -> Value {
    match outcome {
        Outcome::Changed(changed) => {
            let kept = match &changed.saved_to {
                Some(file) => format!("saved to {} as the default", super::tilde(file)),
                None => "for this chat".to_string(),
            };
            json!({
                "changed": true,
                "answer": format!(
                    "The person agreed. {} is now {} (it was {}), {kept}. It counts from \
                     their next message.",
                    changed.name, changed.to, changed.from
                ),
            })
        }
        Outcome::Refused(why) => json!({ "changed": false, "answer": why }),
        // The keeper never answers a proposal this way. If it did, the
        // word stays with the person.
        Outcome::Pending(_) => json!({
            "changed": false,
            "answer": "Only the person can change this. Nothing changed. They change a \
                       setting with `/settings NAME VALUE`.",
        }),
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
                      that loosens safety is kept to the chat unless they add `--save`, and \
                      one to a setting that is read when a chat starts needs `--save` then. \
                      You cannot change one. Call this tool with `propose` to ask them for \
                      another reasoning effort, temperature or local provider. For anything \
                      else, tell them the command.",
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

    /// A call with nothing in it reads, as it always did. A proposal
    /// needs all three parts, and a temperature may come as a number.
    #[test]
    fn a_call_is_a_proposal_only_when_it_carries_one() {
        assert!(proposal_in(&json!({})).is_none());
        assert!(proposal_in(&json!({ "propose": null })).is_none());
        let whole = json!({ "propose": {
            "setting": " temperature ", "value": 0.2, "reason": "steadier"
        }});
        let asked = proposal_in(&whole).expect("a proposal").expect("whole");
        assert_eq!(asked.0, "temperature");
        assert_eq!(asked.1, "0.2");
        let tool = SettingsTool {
            keeper: ActorHandle::default(),
        };
        assert!(tool.validate_args(&whole).is_ok());
        let short = json!({ "propose": { "setting": "temperature", "value": "0.2" } });
        assert!(tool.validate_args(&short).is_err());
    }

    /// What the model reads of an outcome never holds a word a person
    /// would have to type, and says plainly whether anything changed.
    #[test]
    fn the_model_is_told_what_became_of_its_proposal() {
        use super::super::keeper::tests::a_pending_change;

        let held = proposed(&a_pending_change());
        assert_eq!(held["changed"], false);
        let Outcome::Pending(pending) = a_pending_change() else {
            panic!("a change that waits for its word");
        };
        assert!(!held.to_string().contains(pending.word.as_str()), "{held}");

        let no = proposed(&Outcome::Refused("The person said no.".to_string()));
        assert_eq!(no["changed"], false);
        assert_eq!(no["answer"], "The person said no.");
    }

    /// Without a setting's name here, a model asked to change that setting
    /// did not call the tool at all.
    #[test]
    fn the_description_names_every_setting_the_model_may_propose() {
        let description = definition().description;
        for (_, name) in super::super::keeper::MAY_PROPOSE {
            assert!(
                description.contains(name),
                "`{name}` is missing from: {description}"
            );
        }
    }

    #[test]
    fn the_description_is_small_enough_to_send_with_every_request() {
        let definition = definition();
        assert!(
            definition.description.len() < 720,
            "{}",
            definition.description.len()
        );
        assert!(crate::approval::needs_approval("bash"));
        assert!(!crate::approval::needs_approval(SETTINGS_TOOL));
    }
}
