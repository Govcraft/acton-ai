//! Which skills a person can start, and what a line they typed does with
//! them.
//!
//! These are answers for every front end: which skills there are, which of
//! them wait for the person's word, and which one a line starts. How that
//! looks and what it is called is the front end's.

use super::{called, LoadedSkill, ProjectSkill, SkillRegistry, SkillSource, StartedSkill};

/// What stands before the name of a skill that is called as one.
const BY_KIND: &str = "/skill:";

/// A skill as a list shows it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct OfferedSkill<'a> {
    /// The skill.
    pub skill: &'a LoadedSkill,
    /// Where it comes from.
    pub source: SkillSource,
    /// For a skill of the project: what the person is shown of it, and what
    /// they said about it.
    pub project: Option<&'a ProjectSkill>,
    /// What to type to start it: `/notes`, or `/skill:notes` where the
    /// application has a command of that name.
    pub call: String,
}

impl OfferedSkill<'_> {
    /// Whether the person is shown its text and asked before it is used.
    #[must_use]
    pub fn asks_first(&self) -> bool {
        self.project
            .is_some_and(|theirs| !theirs.standing.in_force())
    }
}

/// What a line that a person typed does with a skill.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Starts<'a> {
    /// It starts this one.
    Skill(StartedSkill),
    /// It names one of the project's that the person has to say yes to
    /// first.
    Asks(&'a ProjectSkill),
}

impl SkillRegistry {
    /// Every skill there is, by name, with those of the project that wait
    /// for the person's word.
    ///
    /// `is_command` says whether the application has a command of its own
    /// by a name. It keeps that name, and the skill is
    /// [called](OfferedSkill::call) as one.
    #[must_use]
    pub fn all(&self, is_command: impl Fn(&str) -> bool) -> Vec<OfferedSkill<'_>> {
        let waiting = self.waiting().map(|theirs| (&theirs.skill, Some(theirs)));
        let used = self.iter().map(|skill| {
            let mut project = self.of_project();
            let theirs = project.find(|theirs| theirs.skill.name() == skill.name());
            (skill, theirs)
        });
        let mut all: Vec<_> = used
            .chain(waiting)
            .map(|(skill, project)| {
                let name = skill.name();
                let before = if is_command(name) { BY_KIND } else { "/" };
                OfferedSkill {
                    skill,
                    source: self.source(name).unwrap_or_default(),
                    project,
                    call: format!("{before}{name}"),
                }
            })
            .collect();
        all.sort_by(|one, other| one.skill.name().cmp(other.skill.name()));
        all
    }

    /// The skills whose name the person may be typing, by name. None once
    /// the name is over. Letters fit in either case, though the line that
    /// [starts](Self::starts) a skill has its name exactly.
    ///
    /// When the person has begun with `/skill:`, each is
    /// [called](OfferedSkill::call) that way. For `is_command` see
    /// [`all`](Self::all).
    #[must_use]
    pub fn offered(&self, typed: &str, is_command: impl Fn(&str) -> bool) -> Vec<OfferedSkill<'_>> {
        if !typed.starts_with('/') || typed.contains(char::is_whitespace) {
            return Vec::new();
        }
        let typed = typed.to_lowercase();
        let by_kind = typed.strip_prefix(BY_KIND);
        let begun = by_kind.unwrap_or(&typed[1..]);
        let mut fits = self.all(|name| by_kind.is_some() || is_command(name));
        fits.retain(|offered| {
            let name = offered.skill.name();
            can_be_typed(name)
                && (name.to_lowercase().starts_with(begun)
                    || offered.call.to_lowercase().starts_with(&typed))
        });
        fits
    }

    /// What `typed` does with a skill, as `/name` or `/skill:name` with
    /// what is said to it behind. `None` for a message, for a command of the
    /// application's own, and for a name nobody knows: a path that begins
    /// with a `/` is one. For `is_command` see [`all`](Self::all).
    ///
    /// Only for what a person typed, never for a text that a model or a tool
    /// wrote.
    #[must_use]
    pub fn starts(&self, typed: &str, is_command: impl Fn(&str) -> bool) -> Option<Starts<'_>> {
        let call = called(typed).filter(|call| call.is_skill || !is_command(call.name))?;
        if let Some(skill) = self.get(call.name) {
            return Some(Starts::Skill(StartedSkill::new(skill, call.arguments)));
        }
        let mut waiting = self.waiting();
        let theirs = waiting.find(|theirs| theirs.skill.name() == call.name)?;
        Some(Starts::Asks(theirs))
    }
}

/// Whether a line can name the skill. A skill's file cannot hold another
/// name, and an application that makes its own skill can.
fn can_be_typed(name: &str) -> bool {
    called(&format!("{BY_KIND}{name}")).is_some_and(|call| call.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agreements::{Answer, FileShown};
    use crate::instructions::Standing;
    use crate::skills::SkillInfo;

    fn skill(name: &str) -> LoadedSkill {
        LoadedSkill {
            info: SkillInfo {
                name: name.to_string(),
                description: format!("What {name} does"),
                path: format!("/skills/{name}/SKILL.md").into(),
                tags: Vec::new(),
            },
            content: "Write $0.".to_string(),
            triggers: Vec::new(),
            enabled_by_default: false,
        }
    }

    fn of_project(name: &str, standing: Standing) -> ProjectSkill {
        ProjectSkill {
            skill: skill(name),
            shown: FileShown::new(format!("/shop/{name}/SKILL.md"), name),
            text: name.into(),
            standing,
        }
    }

    fn registry() -> SkillRegistry {
        let mut registry = SkillRegistry::new();
        for name in ["notes", "clear", "two words", "two\nlines"] {
            registry.add(skill(name));
        }
        registry.take(skill("new-post"), SkillSource::Personal);
        registry.take_from_project(of_project("nightly", Standing::New));
        registry.take_from_project(of_project("deploy", Standing::Answered(Answer::Use)));
        registry
    }

    fn is_command(name: &str) -> bool {
        name == "clear"
    }

    fn calls(typed: &str) -> Vec<String> {
        let registry = registry();
        let offered = registry.offered(typed, is_command).into_iter();
        offered.map(|offered| offered.call).collect()
    }

    #[test]
    fn a_list_says_where_each_comes_from_and_which_asks_first() {
        let registry = registry();
        let offered = registry.offered("/", is_command);
        let said: Vec<_> = offered
            .iter()
            .map(|one| (one.call.as_str(), one.source, one.asks_first()))
            .collect();
        assert_eq!(
            said,
            [
                ("/skill:clear", SkillSource::Configured, false),
                ("/deploy", SkillSource::Project, false),
                ("/new-post", SkillSource::Personal, false),
                ("/nightly", SkillSource::Project, true),
                ("/notes", SkillSource::Configured, false),
            ]
        );
        assert!(offered[1].project.is_some() && offered[4].project.is_none());
        // Those that nobody can type are there too, and are not offered.
        assert_eq!(registry.all(is_command).len(), 7);
    }

    #[test]
    fn names_are_offered_until_the_name_is_over() {
        assert_eq!(calls("/n"), ["/new-post", "/nightly", "/notes"]);
        assert_eq!(calls("/NO"), ["/notes"]);
        assert_eq!(calls("/skill:no"), ["/skill:notes"]);
        // By the skill's name, and by what has to be typed for it.
        assert_eq!(calls("/cl"), ["/skill:clear"]);
        assert_eq!(calls("/sk"), ["/skill:clear"]);
        assert_eq!(calls("/skill:").len(), 5);
        for typed in ["", "n", "/x", "/notes ", "/notes v1", "see /n", " /n"] {
            assert!(calls(typed).is_empty(), "{typed:?}");
        }
    }

    #[test]
    fn a_line_starts_the_skill_it_names() {
        let registry = registry();
        let started = |typed| match registry.starts(typed, is_command) {
            Some(Starts::Skill(started)) => Some(started.text.to_string()),
            _ => None,
        };
        for typed in ["/notes v1", "/skill:notes v1", "  /notes v1 ", "/deploy v1"] {
            assert_eq!(started(typed).as_deref(), Some("Write v1."), "{typed:?}");
        }
        assert!(started("/skill:clear").is_some());
        for typed in [
            "/clear",
            "notes",
            "/Notes",
            "/usr/notes",
            "/",
            "!/notes",
            "",
        ] {
            assert!(registry.starts(typed, is_command).is_none(), "{typed:?}");
        }
    }

    #[test]
    fn a_skill_that_waits_is_asked_about_and_not_started() {
        let registry = registry();
        let Some(Starts::Asks(theirs)) = registry.starts("/nightly now", is_command) else {
            panic!("it asks first");
        };
        assert_eq!(theirs.skill.name(), "nightly");
    }
}
