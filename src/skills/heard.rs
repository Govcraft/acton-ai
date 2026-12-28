//! What the model of a chat that is opened again knows of the skills.
//!
//! The chat it continues had other skills, perhaps days ago. Nobody kept
//! which, and nobody has to: what the model read of them is in the
//! conversation, so it is compared with what there is now.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Deserialize;

use super::{SkillChanges, SkillRegistry};
use crate::memory::note::{self, Noted};
use crate::messages::{Message, MessageRole};
use crate::tools::builtins::{ACTIVATE_SKILL_TOOL, LIST_SKILLS_TOOL};

/// What a conversation says of skills, as its model has read it.
#[derive(Debug, Default)]
struct Heard {
    /// The skills it takes to be there, with what it read of each.
    skills: BTreeMap<String, Read>,
    /// Whether it had a whole list. Without one it doesn't take a skill it
    /// never heard of to be missing.
    listed: bool,
}

/// What the model read of one skill. `None` for what it did not read, or was
/// told no longer holds.
#[derive(Debug, Default)]
struct Read {
    description: Option<String>,
    instructions: Option<String>,
}

/// The answer of `list_skills`, as far as it matters here.
#[derive(Deserialize)]
struct Listed {
    skills: Vec<ListedSkill>,
}

#[derive(Deserialize)]
struct ListedSkill {
    name: String,
    description: String,
}

/// The answer of `activate_skill`, as far as it matters here.
#[derive(Deserialize)]
struct Activated {
    name: String,
    description: String,
    instructions: String,
}

impl Heard {
    /// Reads `history` from the start. A result that was cut or replaced
    /// tells the model nothing, and so it does here.
    fn from(history: &[Message]) -> Self {
        let mut heard = Self::default();
        let mut calls = HashMap::new();
        for message in history {
            for call in message.tool_calls.iter().flatten() {
                calls.insert(call.id.as_str(), call);
            }
            let answers = message.tool_call_id.as_deref();
            match answers.and_then(|id| calls.get(id)) {
                Some(call) if call.name == LIST_SKILLS_TOOL => {
                    let whole = call.arguments["filter"].as_str().is_none_or(str::is_empty);
                    if let Ok(listed) = serde_json::from_str(&message.text()) {
                        heard.lists(listed, whole);
                    }
                }
                Some(call) if call.name == ACTIVATE_SKILL_TOOL => {
                    if let Ok(read) = serde_json::from_str(&message.text()) {
                        heard.reads(read);
                    }
                }
                _ if message.role == MessageRole::User => {
                    for noted in note::read(message).into_iter().flat_map(|said| said.notes) {
                        heard.is_told(noted);
                    }
                }
                _ => {}
            }
        }
        heard
    }

    fn lists(&mut self, listed: Listed, whole: bool) {
        if whole {
            self.listed = true;
            let names: BTreeSet<&str> = listed.skills.iter().map(|s| s.name.as_str()).collect();
            self.skills.retain(|name, _| names.contains(name.as_str()));
        }
        for skill in listed.skills {
            self.skills.entry(skill.name).or_default().description = Some(skill.description);
        }
    }

    fn reads(&mut self, read: Activated) {
        let skill = Read {
            description: Some(read.description),
            instructions: Some(read.instructions),
        };
        self.skills.insert(read.name, skill);
    }

    fn is_told(&mut self, noted: Noted) {
        let Noted::SkillsChanged(told) = noted else {
            return;
        };
        for name in told.gone {
            self.skills.remove(&name);
        }
        for name in told.added.into_iter().chain(told.changed) {
            self.skills.insert(name, Read::default());
        }
    }
}

impl SkillRegistry {
    /// What is different here from what `history` says of skills. Nothing
    /// for a conversation that never came to speak of any.
    pub(super) fn changes_since_heard(&self, history: &[Message]) -> SkillChanges {
        let heard = Heard::from(history);
        let mut changes = SkillChanges::default();
        for (name, read) in &heard.skills {
            let Some(now) = self.get(name) else {
                changes.gone.push(name.clone());
                continue;
            };
            let holds = |was: &Option<String>, is: &str| was.as_deref().is_none_or(|was| was == is);
            if !holds(&read.description, now.description())
                || !holds(&read.instructions, now.instructions())
            {
                changes.changed.push(name.clone());
            }
        }
        if heard.listed {
            let names = self.iter().map(|skill| skill.name());
            let new = names.filter(|name| !heard.skills.contains_key(*name));
            changes.added = new.map(ToString::to_string).collect();
        }
        changes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::ToolCall;
    use crate::skills::{LoadedSkill, SkillInfo};
    use crate::tools::builtins::{ActivateSkillTool, ListSkillsTool};
    use crate::tools::ToolExecutorTrait;
    use serde_json::{json, Value};
    use std::sync::Arc;

    fn skills(all: &[(&str, &str, &str)]) -> SkillRegistry {
        let mut registry = SkillRegistry::new();
        for (name, description, content) in all {
            registry.add(LoadedSkill {
                info: SkillInfo {
                    name: (*name).to_string(),
                    description: (*description).to_string(),
                    path: format!("/skills/{name}/SKILL.md").into(),
                    tags: Vec::new(),
                },
                content: (*content).to_string(),
                triggers: Vec::new(),
                enabled_by_default: false,
            });
        }
        registry
    }

    /// What the real tool answers when a model with the skills `of` calls it.
    async fn called(of: &SkillRegistry, tool: &str, args: Value) -> [Message; 2] {
        let of = Arc::new(of.clone());
        let answer = match tool {
            LIST_SKILLS_TOOL => ListSkillsTool::new(of).execute(args.clone()).await,
            _ => ActivateSkillTool::new(of).execute(args.clone()).await,
        };
        let call = ToolCall {
            id: format!("call_{tool}"),
            name: tool.to_string(),
            arguments: args,
        };
        let answer = answer.expect("it answers").to_string();
        [
            Message::assistant_with_tools("", vec![call]),
            Message::tool(format!("call_{tool}"), answer),
        ]
    }

    fn named(changes: &SkillChanges) -> [String; 3] {
        [&changes.changed, &changes.gone, &changes.added].map(|names| names.join(" "))
    }

    #[tokio::test]
    async fn what_was_listed_and_read_is_compared_with_what_there_is() {
        let was = skills(&[
            ("notes", "Writes notes", "Short."),
            ("old", "Is old", "x"),
            ("plain", "Is plain", "x"),
        ]);
        let now = skills(&[
            ("notes", "Writes notes", "Long."),
            ("plain", "Is plain", "y"),
            ("tidy", "Tidies up", "x"),
        ]);
        let mut history = vec![Message::user("Which skills are there?")];
        assert!(now.changes_since_heard(&history).is_empty());

        // It read what `notes` says, so that is out of date. It never read
        // `plain`, so there is nothing to put right.
        history.extend(called(&was, ACTIVATE_SKILL_TOOL, json!({ "name": "notes" })).await);
        assert_eq!(named(&now.changes_since_heard(&history)), ["notes", "", ""]);
        history.extend(called(&was, LIST_SKILLS_TOOL, json!({})).await);
        assert!(was.changes_since_heard(&history).is_empty());
        assert_eq!(
            named(&now.changes_since_heard(&history)),
            ["notes", "old", "tidy"]
        );

        // Once it is told, it is not told again.
        let news = now.news_since_heard(&history).expect("news");
        history.push(Message::user(note::wrap(&news)));
        assert_eq!(now.news_since_heard(&history), None);
        assert_eq!(
            named(&was.changes_since_heard(&history)),
            ["", "tidy", "old"]
        );
    }

    #[tokio::test]
    async fn a_part_of_the_list_and_a_result_that_was_taken_out_say_little() {
        let was = skills(&[("notes", "Writes notes", "x"), ("old", "Is old", "x")]);
        let now = skills(&[("tidy", "Tidies up", "x")]);
        let some = called(&was, LIST_SKILLS_TOOL, json!({ "filter": "old" })).await;
        assert_eq!(named(&now.changes_since_heard(&some)), ["", "old", ""]);

        let [asked, _] = some;
        let replaced = Message::tool("call_list_skills", "[removed to save room]");
        assert!(now.changes_since_heard(&[asked, replaced]).is_empty());
    }
}
