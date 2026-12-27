//! The skills a person can start in the chat by typing their names.
//!
//! A command of the chat's own keeps its name. A skill that is called the
//! same is started with `/skill:name`, which works for every skill.

use std::sync::Arc;

use super::slash::{self, SlashAction};
use super::text::{count, Line, Tone};
use crate::approval::make_safe;
use crate::facade::ActonAI;
use crate::skills::{called, SkillRegistry, StartedSkill};

/// The most skills the list under the box shows.
pub(crate) const SKILLS_SHOWN: usize = 8;

/// The skills of this chat. Cheap to clone.
#[derive(Clone, Debug, Default)]
pub(crate) struct Skills(Option<Arc<SkillRegistry>>);

/// A skill as a list offers it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Offered {
    /// What to type for it.
    pub(crate) name: String,
    /// What it is for, on one line.
    pub(crate) what: String,
}

impl Skills {
    pub(crate) fn of(ai: &ActonAI) -> Self {
        Self(ai.skills().cloned())
    }

    /// The skill that `typed` starts. `None` for a message, for a command of
    /// the chat's own, and for a name nobody knows.
    pub(crate) fn started(&self, typed: &str) -> Option<StartedSkill> {
        let call = called(typed).filter(|call| call.is_skill || !is_own(call.name))?;
        let skill = self.0.as_ref()?.get(call.name)?;
        Some(StartedSkill::new(skill, call.arguments))
    }

    /// What the person should know about the skill that `typed` starts,
    /// which they may expect to do more than it does here.
    pub(crate) fn caution(&self, typed: &str) -> Option<&'static str> {
        let registry = self.0.as_ref()?;
        let skill = registry.get(called(typed)?.name)?;
        skill.has_commands().then_some(
            "This skill has commands that some apps run while they read it. Here the model \
             reads them as text.",
        )
    }

    /// The skills whose names complete what has been typed so far, by name.
    pub(crate) fn offered(&self, typed: &str) -> Vec<Offered> {
        if !typed.starts_with('/') || typed.contains(char::is_whitespace) {
            return Vec::new();
        }
        let all = self.0.iter().flat_map(|registry| registry.iter());
        let mut offered: Vec<Offered> = all
            .map(|skill| {
                let name = skill.name();
                let by_kind = is_own(name) || typed.starts_with("/skill:");
                let kind = if by_kind { "skill:" } else { "" };
                let what = skill.description();
                let what = what.split_whitespace().collect::<Vec<_>>().join(" ");
                Offered {
                    name: format!("/{kind}{name}"),
                    what: make_safe(&what),
                }
            })
            .filter(|offered| offered.name.starts_with(typed))
            .collect();
        offered.sort_by(|one, other| one.name.cmp(&other.name));
        offered
    }

    /// The skills as `/help` lists them. Nothing when there are none.
    pub(crate) fn help(&self) -> Vec<Line> {
        let offered = self.offered("/");
        if offered.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![Line::new(), Line::of(Tone::Strong, "  Your skills")];
        lines.extend(offered.into_iter().map(|skill| {
            Line::plain("    ")
                .with(Tone::Accent, format!("{:<20}", skill.name))
                .with(Tone::Plain, format!(" {}", skill.what))
        }));
        lines.push(Line::dim(
            "    What you type after a name goes with it. A changed skill counts from the next start.",
        ));
        lines
    }
}

/// Whether the chat has a command of its own by this name.
fn is_own(name: &str) -> bool {
    !matches!(
        slash::parse(&format!("/{name}")),
        SlashAction::Unknown(_) | SlashAction::NotSlash
    )
}

/// The line under a message that started `skill`.
pub(crate) fn started_line(skill: &StartedSkill) -> Line {
    let lines = skill.text.lines().count().max(1);
    let lines = match lines {
        1 => "1 line".to_string(),
        more => format!("{} lines", count(more as u64)),
    };
    let name = make_safe(&skill.name);
    Line::dim(format!("  skill {name} · {lines} · ctrl+o shows them"))
}

/// The skill's text as the model was given it, a line to a row.
pub(crate) fn text_rows(skill: &StartedSkill) -> Vec<Line> {
    let lines = skill.text.lines();
    lines.map(|line| Line::plain(make_safe(line))).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::skills::{LoadedSkill, SkillInfo};

    pub(crate) fn skills(of: &[(&str, &str)]) -> Skills {
        let mut registry = SkillRegistry::new();
        for (name, content) in of {
            registry.add(LoadedSkill {
                info: SkillInfo {
                    name: (*name).to_string(),
                    description: format!("What {name}\n  does"),
                    path: format!("/skills/{name}/SKILL.md").into(),
                    tags: Vec::new(),
                },
                content: (*content).to_string(),
                triggers: Vec::new(),
                enabled_by_default: false,
            });
        }
        Skills(Some(Arc::new(registry)))
    }

    fn names(skills: &Skills, typed: &str) -> Vec<String> {
        let offered = skills.offered(typed).into_iter();
        offered.map(|offered| offered.name).collect()
    }

    #[test]
    fn a_command_of_the_chat_keeps_its_name() {
        let skills = skills(&[("clear", "Clear it."), ("notes", "Write $0.")]);
        assert!(skills.started("/clear").is_none());
        let clear = skills.started("/skill:clear").expect("a skill");
        assert_eq!(&*clear.text, "Clear it.");
        let notes = skills.started("/notes v1").expect("a skill");
        assert_eq!(&*notes.text, "Write v1.");
        for other in ["notes", "/other", "/skill:other", "see /notes"] {
            assert!(skills.started(other).is_none(), "{other}");
        }
        assert!(Skills::default().started("/notes").is_none());
    }

    #[test]
    fn names_are_offered_as_they_have_to_be_typed() {
        let skills = skills(&[("notes", ""), ("clear", ""), ("new-post", "")]);
        assert_eq!(names(&skills, "/"), ["/new-post", "/notes", "/skill:clear"]);
        assert_eq!(names(&skills, "/n"), ["/new-post", "/notes"]);
        assert_eq!(
            names(&skills, "/skill:n"),
            ["/skill:new-post", "/skill:notes"]
        );
        assert!(names(&skills, "/notes v1").is_empty());
        assert_eq!(skills.offered("/no")[0].what, "What notes does");
    }

    #[test]
    fn a_skill_with_commands_says_that_nobody_runs_them() {
        let skills = skills(&[("diff", "See !`git diff`"), ("notes", "Write.")]);
        assert!(skills.caution("/diff").is_some());
        assert!(skills.caution("/notes").is_none());
    }
}
