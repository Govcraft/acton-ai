//! The skills a person can start in the chat by typing their names.
//!
//! A command of the chat's own keeps its name. A skill that is called the
//! same is started with `/skill:name`, which works for every skill.

use std::path::Path;
use std::sync::Arc;

use tokio::sync::watch;

use super::agents_md::{FileQuestion, Said};
use super::slash::{self, SlashAction};
use super::text::{count, Line, Tone};
use crate::agreements::{Answer, FileShown};
use crate::approval::make_safe;
use crate::cli::settings::tilde;
use crate::facade::ActonAI;
use crate::skills::{called, SkillRegistry, SkillSource, SkillsError, StartedSkill};

/// The most skills the list under the box shows.
pub(crate) const SKILLS_SHOWN: usize = 8;

/// The most files that `/help` says were passed over.
const PASSED_OVER_SHOWN: usize = 5;

/// The skills of this chat, as they are when it is asked. Cheap to clone.
#[derive(Clone, Default)]
pub(crate) struct Skills {
    now: Option<watch::Receiver<Arc<SkillRegistry>>>,
    /// Takes the person's word about a skill of the project.
    ai: Option<ActonAI>,
}

impl std::fmt::Debug for Skills {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Skills").field(&self.now).finish()
    }
}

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
        Self {
            now: ai.watch_skills(),
            ai: Some(ai.clone()),
        }
    }

    fn now(&self) -> Option<Arc<SkillRegistry>> {
        self.now.as_ref().map(|now| Arc::clone(&now.borrow()))
    }

    /// The skill that `typed` starts. `None` for a message, for a command of
    /// the chat's own, and for a name nobody knows.
    pub(crate) fn started(&self, typed: &str) -> Option<StartedSkill> {
        let call = called(typed).filter(|call| call.is_skill || !is_own(call.name))?;
        let now = self.now()?;
        Some(StartedSkill::new(now.get(call.name)?, call.arguments))
    }

    /// The question to ask before the skill of the project that `typed`
    /// names can start. `None` when it names none, or one that was agreed
    /// to.
    pub(crate) fn waits(&self, typed: &str) -> Option<(FileShown, FileQuestion)> {
        let call = called(typed).filter(|call| call.is_skill || !is_own(call.name))?;
        let now = self.now()?;
        let mut waiting = now.waiting();
        let theirs = waiting.find(|theirs| theirs.skill.name() == call.name)?;
        Some((theirs.shown.clone(), FileQuestion::about_skill(theirs)))
    }

    /// All of the project's skills, for a person who wants to look at their
    /// answers again.
    pub(crate) fn of_project(&self) -> Vec<(FileShown, FileQuestion)> {
        let now = self.now().unwrap_or_default();
        now.of_project()
            .map(|theirs| (theirs.shown.clone(), FileQuestion::about_skill(theirs)))
            .collect()
    }

    /// Passes on what the person said. Returns why it did not take.
    pub(crate) async fn answered(&self, shown: FileShown, said: Said) -> Option<String> {
        let answer = match said {
            Said::Use => Answer::Use,
            Said::LeaveOut => Answer::LeaveOut,
            Said::Later => return None,
        };
        let taken = self.ai.as_ref()?.answer_about_skill(shown, answer).await;
        taken
            .err()
            .map(|error| super::printable(&error.to_string()))
    }

    /// What the person should know about the skill that `typed` starts,
    /// which they may expect to do more than it does here.
    pub(crate) fn caution(&self, typed: &str) -> Option<&'static str> {
        let now = self.now()?;
        let skill = now.get(called(typed)?.name)?;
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
        let now = self.now().unwrap_or_default();
        let used = now.iter().map(|skill| (skill, false));
        let waiting = now.waiting().map(|theirs| (&theirs.skill, true));
        let mut offered: Vec<Offered> = used
            .chain(waiting)
            // One that an application made can have a name nobody can type.
            .filter(|(skill, _)| {
                let typed = format!("/skill:{}", skill.name());
                called(&typed).is_some_and(|call| call.name == skill.name())
            })
            .map(|(skill, waits)| {
                let name = skill.name();
                let from = match now.source(name) {
                    Some(SkillSource::Project) if waits => "project, asks first",
                    Some(SkillSource::Project) => "project",
                    Some(SkillSource::Personal) => "yours",
                    _ => "config",
                };
                let by_kind = is_own(name) || typed.starts_with("/skill:");
                let kind = if by_kind { "skill:" } else { "" };
                let what = skill.description();
                let what = what.split_whitespace().collect::<Vec<_>>().join(" ");
                Offered {
                    name: format!("/{kind}{name}"),
                    what: format!("{from} · {}", make_safe(&what)),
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
        let passed_over = self.passed_over();
        if offered.is_empty() && passed_over.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![Line::new(), Line::of(Tone::Strong, "  Skills")];
        lines.extend(offered.into_iter().map(|skill| {
            Line::plain("    ")
                .with(Tone::Accent, format!("{:<20}", skill.name))
                .with(Tone::Plain, format!(" {}", skill.what))
        }));
        lines.extend(passed_over);
        lines.push(Line::dim(
            "    What you type after a name goes with it. A changed skill counts from the next start.",
        ));
        lines
    }

    /// The skills that were found and are not here, with the reason.
    fn passed_over(&self) -> Vec<Line> {
        let now = self.now().unwrap_or_default();
        // A note beside somebody's skills is no news.
        let is_skill = |path: &Path| path.ends_with("SKILL.md");
        let mut skipped = now.skipped().iter().filter(|file| is_skill(&file.path));
        let first = skipped.by_ref().take(PASSED_OVER_SHOWN).map(|file| {
            let why = match &file.error {
                SkillsError::NameTaken { by, .. } => {
                    format!("the skill in {} has the same name", tilde(by))
                }
                SkillsError::LeftOut { reason, .. } => reason.to_string(),
                SkillsError::InvalidFormat { reason, .. } => reason.clone(),
                other => other.to_string(),
            };
            let said = format!("{}: {why}", tilde(&file.path));
            Line::dim(format!("    Not used: {}", super::printable(&said)))
        });
        let mut lines: Vec<Line> = first.collect();
        let more = skipped.count();
        if more > 0 {
            lines.push(Line::dim(format!("    Not used: {more} more")));
        }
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
        let (_, now) = watch::channel(Arc::new(registry));
        Skills {
            now: Some(now),
            ai: None,
        }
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
        // Nobody can type these. A skill's file cannot hold them, and an
        // application that makes its own skill can.
        let odd = super::tests::skills(&[("two words", ""), ("two\nlines", ""), ("one", "")]);
        assert_eq!(names(&odd, "/"), ["/one"]);
        assert_eq!(skills.offered("/no")[0].what, "config · What notes does");
    }

    #[test]
    fn a_skill_with_commands_says_that_nobody_runs_them() {
        let skills = skills(&[("diff", "See !`git diff`"), ("notes", "Write.")]);
        assert!(skills.caution("/diff").is_some());
        assert!(skills.caution("/notes").is_none());
    }
}
