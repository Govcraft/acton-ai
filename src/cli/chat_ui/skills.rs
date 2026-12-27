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
use crate::skills::{
    called, OfferedSkill, SkillRegistry, SkillSource, SkillsError, SkillsTold, StartedSkill, Starts,
};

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

impl From<OfferedSkill<'_>> for Offered {
    fn from(offered: OfferedSkill<'_>) -> Self {
        let from = match offered.source {
            SkillSource::Project if offered.asks_first() => "project, asks first",
            SkillSource::Project => "project",
            SkillSource::Personal => "yours",
            _ => "config",
        };
        let what = offered.skill.description();
        let what = what.split_whitespace().collect::<Vec<_>>().join(" ");
        Self {
            name: offered.call,
            what: format!("{from} · {}", make_safe(&what)),
        }
    }
}

/// What the person is told when skills changed and the model hears of it.
pub(crate) fn told(changes: &SkillsTold) -> String {
    let again = &changes.to_agree_again;
    let gone = changes.gone.iter().filter(|name| !again.contains(name));
    let gone = gone.cloned().collect();
    let named = [
        ("new", &changes.added),
        ("changed", &changes.changed),
        // A chat that was opened again can't tell those that only wait.
        ("no longer in use", &gone),
    ];
    let named = named.into_iter().filter(|(_, names)| !names.is_empty());
    let mut what: Vec<String> = named
        .map(|(what, names)| format!("{what}: {}", make_safe(&names.join(", "))))
        .collect();
    what.extend(again.iter().map(|name| {
        let kind = if is_own(name) { "skill:" } else { "" };
        let name = make_safe(name);
        format!("changed: {name}, type /{kind}{name} to look at it again")
    }));
    if changes.not_shown > 0 {
        what.push(format!("{} more", changes.not_shown));
    }
    format!(
        "Skills have changed ({}). The model is told with your message.",
        what.join("; ")
    )
}

impl Skills {
    pub(crate) fn of(ai: &ActonAI) -> Self {
        Self {
            now: ai.watch_skills(),
            ai: Some(ai.clone()),
        }
    }

    /// Looks at the skill folders again. What was known stays when nobody
    /// could look in time.
    pub(crate) async fn look(&self) {
        let Some(ai) = &self.ai else { return };
        if let Err(error) = ai.look_at_skills().await {
            tracing::warn!(%error, "the skills are the ones known so far");
        }
    }

    fn now(&self) -> Option<Arc<SkillRegistry>> {
        self.now.as_ref().map(|now| Arc::clone(&now.borrow()))
    }

    /// The skill that `typed` starts. `None` for a message, for a command of
    /// the chat's own, for a skill that asks first, and for a name nobody
    /// knows.
    pub(crate) fn started(&self, typed: &str) -> Option<StartedSkill> {
        match self.now()?.starts(typed, is_own) {
            Some(Starts::Skill(started)) => Some(started),
            _ => None,
        }
    }

    /// The question to ask before the skill of the project that `typed`
    /// names can start. `None` when it names none, or one that was agreed
    /// to.
    pub(crate) fn waits(&self, typed: &str) -> Option<(FileShown, FileQuestion)> {
        match self.now()?.starts(typed, is_own) {
            Some(Starts::Asks(theirs)) => {
                Some((theirs.shown.clone(), FileQuestion::about_skill(theirs)))
            }
            _ => None,
        }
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
        let now = self.now().unwrap_or_default();
        let offered = now.offered(typed, is_own).into_iter();
        offered.map(Offered::from).collect()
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
            "    What you type after a name goes with it. A skill marked config that you change \
             counts from the next start.",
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
                SkillsError::NextStart { .. } => {
                    "it is a new link to another place, and counts from the next start".to_string()
                }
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

    /// A skill whose new text waits for a yes is not gone, and says how to
    /// look at it, also when a command of the chat has its name.
    #[test]
    fn a_skill_to_agree_to_again_is_said_to_have_changed() {
        let mut changes = SkillsTold::read("- gone: `deploy`\n- gone: `help`\n- gone: `old`");
        changes.to_agree_again = vec!["deploy".into(), "help".into()];
        assert_eq!(
            told(&changes),
            "Skills have changed (no longer in use: old; changed: deploy, type /deploy to look at \
             it again; changed: help, type /skill:help to look at it again). The model is told \
             with your message."
        );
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
        assert_eq!(names(&skills, "/"), ["/skill:clear", "/new-post", "/notes"]);
        assert_eq!(names(&skills, "/n"), ["/new-post", "/notes"]);
        assert_eq!(
            names(&skills, "/skill:n"),
            ["/skill:new-post", "/skill:notes"]
        );
        assert_eq!(names(&skills, "/cl"), ["/skill:clear"]);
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
