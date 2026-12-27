//! The tool a chat's model looks the chat's own settings up with, and
//! proposes a change to a few of them.
//!
//! The tool and its rules are the library's, in
//! [`crate::config::tool`]: what may be proposed, that a person is always
//! asked, and what a no means. The open chat puts a proposal to the person,
//! and makes the change they agree to. What is here is what only the
//! command line knows: the words a person types for a change that is
//! theirs to make.

use super::{Id, Sheet};
use crate::config::tool::{Asker, Proposable, SettingsTool, StartedSettingsTool, Unasked};
use crate::facade::ActonAI;

/// The settings a model may ask to have changed.
const MAY_PROPOSE: [Proposable; 3] = [
    Proposable::Effort,
    Proposable::Temperature,
    Proposable::Provider,
];

/// How a setting is changed at the prompt, said with the list.
const HOW_TO_CHANGE: &str =
    "The person changes a setting by typing `/settings NAME VALUE` in the chat, which writes it \
     to the config file, with `--session` to keep it to this session, or `/model NAME` for \
     another model. A change that loosens safety is kept to the chat unless they add `--save`, \
     and one to a setting that is read when a chat starts needs `--save` then.";

/// Starts the tool of the chat that `sheet` lists the settings of. Its
/// proposals are for whoever is there to answer in the open chat.
pub(crate) async fn start(ai: &ActonAI, sheet: Sheet) -> StartedSettingsTool {
    let mut tool = SettingsTool::for_runtime(ai)
        .asker(Asker::of_the_chat())
        .may_propose(MAY_PROPOSE)
        .of_app("acton-ai")
        .how_to_change(HOW_TO_CHANGE);
    // Rows of the chat's, which the configuration does not hold.
    for id in [Id::Session, Id::Workspace] {
        if let Some(row) = sheet.entry(id) {
            tool = tool.also_tell(row.name, row.shown.as_str());
        }
    }
    tool.for_the_person(move |unasked| for_the_person(&sheet, unasked))
        .start()
        .await
}

/// What a model is told about a setting it may not ask to have changed.
///
/// The command it is given is one the chat takes as typed. A setting that
/// is read when a chat starts cannot change in this one, and a change to it
/// that loosens something is saved only when the person asks, so that
/// command ends in `--save`. `sheet` is the list as the chat began. Where a
/// value has changed since and makes the difference, the chat itself says
/// that `--save` is wanted.
fn for_the_person(sheet: &Sheet, unasked: &Unasked) -> String {
    let row = match &unasked.key {
        Some(key) => sheet.row(key),
        None => sheet.find(&unasked.setting),
    };
    let named = row.map_or(unasked.setting.as_str(), |row| row.word);
    let value = &unasked.value;
    let needs_save = matches!(
        sheet.propose(named, value, sheet.keeps(named, value)),
        Err(super::propose::Refusal::NeedsSaving { .. })
    );
    let command = match row.map(|row| row.id) {
        Some(Id::Provider) => format!("/model {value}"),
        _ if needs_save => format!("/settings {named} {value} --save"),
        _ => format!("/settings {named} {value}"),
    };
    format!("Tell them to type `{command}` in the chat.")
}

#[cfg(test)]
mod tests {
    use super::super::catalog::tests::{running, sheet_of, FILE};
    use super::super::propose::Refusal;
    use super::super::{Keep, Kind};
    use super::*;
    use crate::cli::chat_ui::settings_view::{parse, Ask};
    use crate::tools::ToolExecutorTrait as _;

    /// Every command the model can be given for the person is one the
    /// chat takes as typed: read by the chat's own parser and judged the
    /// way the keeper judges a typed change, none is turned away for want
    /// of `--save` or for carrying it.
    #[test]
    fn every_command_given_for_the_person_is_one_the_chat_takes() {
        let sheet = sheet_of(FILE, Some(&running()));
        let mut saved = Vec::new();
        for entry in &sheet.entries {
            let mut values: Vec<String> = match &entry.kind {
                Kind::Choice(choices) => choices.iter().map(|c| c.value.clone()).collect(),
                Kind::Whole { least, most } => vec![least.to_string(), most.to_string()],
                Kind::Decimal { least, most } => vec![least.to_string(), most.to_string()],
                Kind::Dollars => vec!["0.5".to_string(), "5000".to_string()],
                Kind::Price => vec!["3/15".to_string(), "0/0.075".to_string()],
                Kind::Text | Kind::Fixed(_) => vec!["something".to_string()],
            };
            values.extend(["default", "on", "off", "none"].map(String::from));
            for value in values {
                let unasked = Unasked {
                    // The model names it as the library's list does.
                    setting: entry.name.to_string(),
                    value: value.clone(),
                    key: entry.key.clone(),
                };
                let told = for_the_person(&sheet, &unasked);
                let command = told.split('`').nth(1).expect("a command in backticks");
                let Some(arguments) = command.strip_prefix("/settings ") else {
                    assert!(command.starts_with("/model "), "{command}");
                    continue;
                };
                let Ask::Change(change) = parse(arguments) else {
                    panic!("`{command}` does not read as a change");
                };
                assert_eq!((change.named.as_str(), &change.value), (entry.word, &value));
                let keep = change
                    .keep
                    .unwrap_or_else(|| sheet.keeps(&change.named, &change.value));
                let judged = sheet.propose(&change.named, &change.value, keep);
                assert!(
                    !matches!(judged, Err(Refusal::NeedsSaving { .. })),
                    "`{command}` is turned away: {}",
                    judged
                        .err()
                        .map(|refusal| refusal.said())
                        .unwrap_or_default()
                );
                if change.keep == Some(Keep::Saved) {
                    // `--save` is there only where the chat would have
                    // asked for it.
                    assert!(
                        matches!(
                            sheet.propose(&change.named, &change.value, Keep::ThisChat),
                            Err(Refusal::NeedsSaving { .. })
                        ),
                        "`{command}` needs no --save"
                    );
                    saved.push(command.to_string());
                }
            }
        }
        // The sandbox is read when a chat starts, and turning it off takes
        // away something that holds the model back. Where there is none
        // unless the file sets one up, there is nothing to turn off.
        assert_eq!(
            saved.contains(&"/settings sandbox off --save".to_string()),
            crate::safe_defaults::SANDBOX_BY_DEFAULT,
            "{saved:?}"
        );
    }

    /// Without a setting's name in the description, a model asked to change
    /// that setting did not call the tool at all. It is sent with every
    /// request, so it stays short.
    #[tokio::test]
    async fn the_tool_names_what_may_be_proposed_and_the_commands_for_the_rest() {
        let ai = ActonAI::builder()
            .app_name("the-chats-settings-tool")
            .apply_config(crate::config::from_str(FILE).expect("a configuration"))
            .expect("it applies")
            .launch()
            .await
            .expect("it launches");
        let sheet = sheet_of(FILE, Some(&running()));
        let tool = start(&ai, sheet).await;
        let description = tool.definition().description;
        for setting in MAY_PROPOSE {
            assert!(description.contains(setting.name()), "{description}");
        }
        assert!(description.contains("acton-ai"), "{description}");
        assert!(description.len() < 720, "{}", description.len());

        let told = tool.executor().execute(serde_json::json!({})).await;
        let told = told.expect("it reads").to_string();
        for wanted in ["/settings NAME VALUE", "/model NAME", "--save", "stats"] {
            assert!(told.contains(wanted), "{wanted}: {told}");
        }
        assert!(!told.contains("sk-ant-not-a-real-key"), "{told}");
        tool.stop().await;
        ai.shutdown().await.expect("it stops");
    }
}
