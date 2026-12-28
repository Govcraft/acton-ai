//! Which files are in force and which ones the person is asked about, as a
//! pure state machine.
//!
//! A look at the files and an answer that is being kept are both under way
//! somewhere else and come back as events. Each look has a number. One that
//! comes back after a later one says nothing new and is dropped, and whoever
//! asks waits for a look at least as late as the question.
//!
//! Answers are kept one at a time, in the order they were given. Each has a
//! ticket, by which the actor knows whom to tell what became of it.

use super::{AgentInstructions, InstructionLayer, InstructionScope, LeftOutInstructions};
use crate::agreements::{AgreementState, Answer, FileShown};
use crate::audit::ContextSource;
use std::collections::VecDeque;
use std::sync::Arc;

/// Where a file stands with the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Standing {
    /// It is the person's own, so there is nothing to ask.
    Own,
    /// Nothing was ever answered about a file at this path.
    New,
    /// It is not what the person answered about.
    Changed {
        /// What they said then.
        was: Answer,
    },
    /// What they said could not be read.
    Unread,
    /// They left it out and want to look at it again.
    Again,
    /// This is what they said.
    Answered(Answer),
}

impl Standing {
    /// Where a file of the project stands by the answers about it, or by
    /// none when they could not be read.
    pub(crate) const fn by(said: Option<&AgreementState>) -> Self {
        match said {
            Some(AgreementState::Answered(answer)) => Self::Answered(*answer),
            Some(AgreementState::ChangedSince { answer, .. }) => Self::Changed { was: *answer },
            Some(AgreementState::NeverAsked) => Self::New,
            None => Self::Unread,
        }
    }

    /// Whether the person is to be asked about the file.
    #[must_use]
    pub const fn asks(self) -> bool {
        match self {
            Self::New | Self::Changed { .. } | Self::Unread | Self::Again => true,
            Self::Own | Self::Answered(_) => false,
        }
    }

    /// Whether the model is given the file.
    #[must_use]
    pub const fn in_force(self) -> bool {
        matches!(self, Self::Own | Self::Answered(Answer::Use))
    }
}

/// A file as the person is shown it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct InstructionFile {
    /// The file with its text and where it leads, for the answer to it.
    pub shown: FileShown,
    /// What it says: the text that was read, and the text the model gets.
    pub text: Arc<str>,
    /// Where it stands.
    pub standing: Standing,
    /// Whether the person wants to decide about it later. This chat then
    /// does not ask about it, unless it changes or they
    /// [want to be asked](super::AskAgain).
    pub put_off: bool,
}

impl InstructionFile {
    /// Whether the person is to be asked about it now.
    #[must_use]
    pub const fn asks(&self) -> bool {
        self.standing.asks() && !self.put_off
    }
}

/// What the person has not been told yet of files that are there and cannot
/// be used. Say it, and then send it back in a
/// [`LeftOutTold`](super::LeftOutTold). Until then it is news each time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LeftOutNews {
    /// The files, each with the reason.
    pub files: Vec<LeftOutInstructions>,
    /// Why no file could be looked at, when that is so.
    pub trouble: Option<Arc<str>>,
}

impl LeftOutNews {
    /// Whether there is nothing to say.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.trouble.is_none()
    }
}

/// What a front end is shown of the files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct InstructionsView {
    /// Whether the files were looked at yet.
    pub looked: bool,
    /// The files, from the least to the most weight.
    pub files: Arc<[InstructionFile]>,
    /// The files that are there and cannot be used.
    pub left_out: Arc<[LeftOutInstructions]>,
    /// What of that the person was not told yet.
    pub news: LeftOutNews,
    /// What went wrong.
    pub trouble: Option<Arc<str>>,
    /// Whether an answer is being kept just now.
    pub keeping: bool,
}

impl InstructionsView {
    /// The files the person is asked about. Those they put off are not among
    /// them.
    pub fn asking(&self) -> impl Iterator<Item = &InstructionFile> {
        self.files.iter().filter(|file| file.asks())
    }

    /// The file to ask about now: one the person wants to look at again,
    /// since they just said so, and otherwise the first that waits.
    #[must_use]
    pub fn next(&self) -> Option<&InstructionFile> {
        self.asking()
            .find(|file| file.standing == Standing::Again)
            .or_else(|| self.asking().next())
    }
}

/// What the model is given with a message: the files that need no answer and
/// those the person agreed to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct InForce {
    /// The text of the files in force, for a prompt. Empty when there is
    /// none.
    pub fragment: Arc<str>,
    /// Their names and fingerprints, for
    /// [`TurnOptions::context_sources`](crate::conversation::TurnOptions::context_sources).
    pub sources: Vec<ContextSource>,
    /// The files that are not in it because the person is yet to be asked.
    /// Those they put off are not in it either, and are not named here.
    pub waiting: Vec<FileShown>,
    /// What the person was not told yet of files that cannot be used.
    pub news: LeftOutNews,
}

impl InForce {
    /// Every file in `found`, for a program that has agreed to them all.
    #[must_use]
    pub fn of(found: &AgentInstructions) -> Self {
        Self {
            fragment: Arc::from(found.context_fragment()),
            sources: found.context_sources(),
            ..Self::default()
        }
    }

    /// `prompt` with the files in force after it.
    #[must_use]
    pub fn after(&self, prompt: &str) -> String {
        if self.fragment.is_empty() {
            prompt.to_string()
        } else if prompt.trim().is_empty() {
            self.fragment.to_string()
        } else {
            format!("{prompt}\n\n{}", self.fragment)
        }
    }
}

/// What a look at the files found.
#[derive(Clone, Debug, Default)]
pub(super) struct Found {
    /// The files, as the engine read them.
    pub read: Option<AgentInstructions>,
    /// What the person said about each project file that was read.
    pub said: Vec<(FileShown, Result<AgreementState, Arc<str>>)>,
}

impl Found {
    fn layers(&self) -> &[InstructionLayer] {
        self.read.as_ref().map_or(&[], AgentInstructions::layers)
    }

    /// Where `layer` stands. A file nobody asked the answers about counts
    /// as one nobody agreed to.
    fn standing(&self, layer: &InstructionLayer) -> Standing {
        if layer.scope == InstructionScope::User {
            return Standing::Own;
        }
        let shown = FileShown::from(layer);
        let said = self.said.iter().find(|(file, _)| *file == shown);
        Standing::by(said.and_then(|(_, said)| said.as_ref().ok()))
    }
}

/// Something that happened.
#[derive(Clone, Debug)]
pub(super) enum Event {
    /// Somebody wants the files looked at.
    LookWanted,
    /// A look came back.
    Looked {
        /// Its number.
        look: u64,
        /// What it found, or why it found nothing.
        found: Result<Found, Arc<str>>,
    },
    /// The person answered about a file they were shown.
    Answered {
        /// Who is to be told what became of the answer.
        ticket: u64,
        /// The file, as they were shown it.
        shown: FileShown,
        /// What they said.
        answer: Answer,
    },
    /// The answer is kept, or why it is not.
    Kept(Result<(), Arc<str>>),
    /// The person wants to be asked again about a file they left out or put
    /// off.
    AskAgain(FileShown),
    /// The person wants to decide about a file later.
    PutOff(FileShown),
    /// The person was told this.
    Told(LeftOutNews),
}

/// Why an answer is not kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NotKept {
    /// No file is there as the person was shown it.
    NotAsShown,
    /// Keeping it failed.
    Failed(Arc<str>),
}

/// An answer on its way to be kept.
#[derive(Clone, Debug)]
struct Given {
    shown: FileShown,
    answer: Answer,
    /// More than one when the same was said twice.
    tickets: Vec<u64>,
}

/// Something to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Effect {
    /// Look at the files, under this number.
    Look(u64),
    /// Keep what the person said.
    Keep {
        /// The file, as they were shown it.
        shown: FileShown,
        /// What they said.
        answer: Answer,
    },
    /// These answers are kept. The look with this number shows them.
    ToldKept {
        /// Whom to tell.
        tickets: Vec<u64>,
        /// The first look that shows it.
        from: u64,
    },
    /// These answers are not kept, for this reason.
    ToldNotKept {
        /// Whom to tell.
        tickets: Vec<u64>,
        /// Why not.
        why: NotKept,
    },
}

/// The files and what was said about them.
#[derive(Clone, Debug, Default)]
pub(super) struct InstructionsState {
    found: Found,
    /// The files the person wants to look at again.
    again: Vec<FileShown>,
    /// The files the person wants to decide about later.
    put_off: Vec<FileShown>,
    /// What the person was told of files that cannot be used, as far as it
    /// is still so.
    told: LeftOutNews,
    /// The number of the latest look that was asked for.
    asked: u64,
    /// The number of the latest look that came back.
    taken: u64,
    /// The answers yet to be kept. The first is being kept now.
    answers: VecDeque<Given>,
    /// The answers given before the first look, as after a restart: the
    /// person was shown the files by the one before. They wait for that
    /// look.
    early: Vec<Event>,
    /// Why the files could not be looked at.
    unseen: Option<Arc<str>>,
    /// Why the last answer was not kept.
    unkept: Option<Arc<str>>,
}

impl InstructionsState {
    /// Takes in what happened and says what to do about it.
    pub fn apply(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::LookWanted => {
                self.asked += 1;
                // What is being kept has to be in the answers before they
                // are read, so the look waits for it.
                if self.answers.is_empty() {
                    vec![Effect::Look(self.asked)]
                } else {
                    Vec::new()
                }
            }
            Event::Looked { look, found } => {
                if look > self.taken {
                    self.taken = look;
                    self.take(found);
                }
                let early = std::mem::take(&mut self.early);
                early
                    .into_iter()
                    .flat_map(|said| self.apply(said))
                    .collect()
            }
            said @ Event::Answered { .. } if self.taken == 0 => {
                self.early.push(said);
                Vec::new()
            }
            Event::Answered {
                ticket,
                shown,
                answer,
            } => {
                let last = self.answers.back_mut();
                // Said twice, as with a second click.
                if let Some(given) = last.filter(|g| g.shown == shown && g.answer == answer) {
                    given.tickets.push(ticket);
                    return Vec::new();
                }
                self.answers.push_back(Given {
                    shown,
                    answer,
                    tickets: vec![ticket],
                });
                if self.answers.len() == 1 {
                    self.keep_next()
                } else {
                    Vec::new()
                }
            }
            Event::Kept(kept) => {
                let Some(given) = self.answers.pop_front() else {
                    return Vec::new();
                };
                let told = match kept {
                    Ok(()) => {
                        self.again.retain(|shown| *shown != given.shown);
                        self.put_off.retain(|shown| *shown != given.shown);
                        self.unkept = None;
                        // The look that follows shows the answer.
                        Effect::ToldKept {
                            tickets: given.tickets,
                            from: self.asked + 1,
                        }
                    }
                    Err(why) => {
                        self.unkept = Some(why.clone());
                        Effect::ToldNotKept {
                            tickets: given.tickets,
                            why: NotKept::Failed(why),
                        }
                    }
                };
                self.asked += 1;
                let mut effects = vec![told];
                effects.extend(self.keep_next());
                if self.answers.is_empty() {
                    effects.push(Effect::Look(self.asked));
                }
                effects
            }
            Event::AskAgain(shown) => {
                self.put_off.retain(|file| *file != shown);
                if !self.again.contains(&shown) {
                    self.again.push(shown);
                }
                Vec::new()
            }
            Event::PutOff(shown) => {
                // One they had left out is left out as before.
                self.again.retain(|file| *file != shown);
                if !self.put_off.contains(&shown) {
                    self.put_off.push(shown);
                }
                Vec::new()
            }
            Event::Told(news) => {
                self.told.files.extend(news.files);
                self.told.trouble = news.trouble.or_else(|| self.told.trouble.take());
                self.forget_what_is_over();
                Vec::new()
            }
        }
    }

    /// Has the next answer kept, passing over any about a file that is not
    /// there as the person was shown it.
    fn keep_next(&mut self) -> Vec<Effect> {
        let mut effects = Vec::new();
        while let Some(given) = self.answers.front() {
            if self.is_there(&given.shown) {
                effects.push(Effect::Keep {
                    shown: given.shown.clone(),
                    answer: given.answer,
                });
                break;
            }
            if let Some(given) = self.answers.pop_front() {
                effects.push(Effect::ToldNotKept {
                    tickets: given.tickets,
                    why: NotKept::NotAsShown,
                });
            }
        }
        effects
    }

    /// Whether a project's file reads now as it does in `shown`.
    fn is_there(&self, shown: &FileShown) -> bool {
        self.found
            .layers()
            .iter()
            .filter(|layer| layer.scope == InstructionScope::Project)
            .any(|layer| FileShown::from(layer) == *shown)
    }

    fn take(&mut self, found: Result<Found, Arc<str>>) {
        match found {
            Ok(found) => {
                self.found = found;
                self.unseen = None;
            }
            // Files that cannot be looked at are not used as they were.
            Err(why) => {
                self.found = Found::default();
                self.unseen = Some(why);
            }
        }
        let layers = self.found.layers();
        self.again
            .retain(|shown| layers.iter().any(|layer| FileShown::from(layer) == *shown));
        self.forget_what_is_over();
    }

    /// The files that are there and cannot be used.
    fn left_out(&self) -> &[LeftOutInstructions] {
        let read = self.found.read.as_ref();
        read.map_or(&[], AgentInstructions::left_out)
    }

    /// What the person was told counts for as long as it is so. When it
    /// comes back, it is news.
    fn forget_what_is_over(&mut self) {
        let mut told = std::mem::take(&mut self.told);
        told.trouble = told.trouble.filter(|why| Some(why) == self.unseen.as_ref());
        // With no look at the files, nobody knows whether it is over.
        if self.unseen.is_none() {
            let now = self.left_out();
            told.files = now
                .iter()
                .filter(|file| told.files.contains(file))
                .cloned()
                .collect();
        }
        self.told = told;
    }

    /// What the person was not told yet.
    fn news(&self) -> LeftOutNews {
        let untold = |file: &&LeftOutInstructions| !self.told.files.contains(file);
        LeftOutNews {
            files: self.left_out().iter().filter(untold).cloned().collect(),
            trouble: self
                .unseen
                .clone()
                .filter(|why| Some(why) != self.told.trouble.as_ref()),
        }
    }

    /// The number a look has to have for somebody who wants one now.
    #[must_use]
    pub const fn latest_asked(&self) -> u64 {
        self.asked
    }

    /// The number of the latest look that came back.
    #[must_use]
    pub const fn latest_taken(&self) -> u64 {
        self.taken
    }

    /// What the model is given with a question asked now.
    #[must_use]
    pub fn in_force(&self) -> InForce {
        let Some(read) = self.found.read.clone() else {
            return InForce {
                news: self.news(),
                ..InForce::default()
            };
        };
        let kept = read.keeping(|layer| self.found.standing(layer).in_force());
        InForce {
            waiting: self
                .view()
                .asking()
                .map(|file| file.shown.clone())
                .collect(),
            news: self.news(),
            ..InForce::of(&kept)
        }
    }

    /// What a front end is shown.
    #[must_use]
    pub fn view(&self) -> InstructionsView {
        let files = self.found.layers().iter().map(|layer| {
            let shown = FileShown::from(layer);
            let standing = match self.found.standing(layer) {
                Standing::Answered(Answer::LeaveOut) if self.again.contains(&shown) => {
                    Standing::Again
                }
                standing => standing,
            };
            InstructionFile {
                put_off: standing.asks() && self.put_off.contains(&shown),
                shown,
                text: Arc::from(layer.content.as_str()),
                standing,
            }
        });
        let unread = self
            .found
            .said
            .iter()
            .find_map(|(_, said)| said.clone().err());
        InstructionsView {
            looked: self.taken > 0,
            files: files.collect(),
            left_out: self.left_out().into(),
            news: self.news(),
            trouble: self
                .unkept
                .clone()
                .or_else(|| self.unseen.clone())
                .or(unread),
            keeping: !self.answers.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    type Outcome = Result<(), Box<dyn std::error::Error>>;

    /// A project with `text` in its file, as the engine reads it, and the
    /// person's own file.
    fn project(folder: &Path, text: &str) -> Result<AgentInstructions, Box<dyn std::error::Error>> {
        let inside = folder.join("project");
        std::fs::create_dir_all(&inside)?;
        std::fs::write(inside.join("AGENTS.md"), text)?;
        let own = folder.join("own.md");
        std::fs::write(&own, "Mine.")?;
        Ok(AgentInstructions::discover_with_root(
            &inside,
            &inside,
            Some(&own),
        )?)
    }

    fn found(read: AgentInstructions, said: Result<AgreementState, Arc<str>>) -> Found {
        let said = read
            .layers()
            .iter()
            .filter(|layer| layer.scope == InstructionScope::Project)
            .map(|layer| (FileShown::from(layer), said.clone()))
            .collect();
        Found {
            read: Some(read),
            said,
        }
    }

    fn looked(look: u64, found: Found) -> Event {
        Event::Looked {
            look,
            found: Ok(found),
        }
    }

    fn standings(state: &InstructionsState) -> Vec<Standing> {
        state
            .view()
            .files
            .iter()
            .map(|file| file.standing)
            .collect()
    }

    #[test]
    fn a_project_file_is_used_only_once_the_person_said_so() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = project(folder.path(), "Theirs.")?;
        let changed = |answer| AgreementState::ChangedSince {
            answer,
            at: "2026-01-01T00:00:00Z".to_owned(),
        };
        let cases = [
            (Ok(AgreementState::NeverAsked), Standing::New, false),
            (
                Ok(AgreementState::Answered(Answer::Use)),
                Standing::Answered(Answer::Use),
                true,
            ),
            (
                Ok(AgreementState::Answered(Answer::LeaveOut)),
                Standing::Answered(Answer::LeaveOut),
                false,
            ),
            // A yes to what the file said before is no yes to what it
            // says now.
            (
                Ok(changed(Answer::Use)),
                Standing::Changed { was: Answer::Use },
                false,
            ),
            (Err(Arc::from("out of reach")), Standing::Unread, false),
        ];
        for (said, standing, used) in cases {
            let mut state = InstructionsState::default();
            assert_eq!(state.apply(Event::LookWanted), [Effect::Look(1)]);
            state.apply(looked(1, found(read.clone(), said)));

            assert_eq!(standings(&state), [standing, Standing::Own]);
            let given = state.in_force();
            assert_eq!(given.fragment.contains("Theirs."), used, "{standing:?}");
            assert!(given.fragment.contains("Mine."));
            assert_eq!(given.sources.len(), if used { 2 } else { 1 });
            assert_eq!(state.view().asking().count(), usize::from(standing.asks()));
        }
        Ok(())
    }

    #[test]
    fn a_file_whose_answer_was_not_asked_for_is_not_used() -> Outcome {
        let folder = tempfile::tempdir()?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(
            1,
            Found {
                read: Some(project(folder.path(), "Theirs.")?),
                said: Vec::new(),
            },
        ));

        assert_eq!(standings(&state), [Standing::Unread, Standing::Own]);
        assert!(!state.in_force().fragment.contains("Theirs."));
        Ok(())
    }

    #[test]
    fn a_look_that_comes_back_late_changes_nothing() -> Outcome {
        let folder = tempfile::tempdir()?;
        let before = project(folder.path(), "Before.")?;
        let after = project(folder.path(), "After.")?;
        let agreed = || Ok(AgreementState::Answered(Answer::Use));
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(Event::LookWanted);

        state.apply(looked(2, found(after, agreed())));
        state.apply(looked(1, found(before, agreed())));

        assert!(state.in_force().fragment.contains("After."));
        Ok(())
    }

    #[test]
    fn a_look_waits_for_the_answer_that_is_being_kept() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = project(folder.path(), "Theirs.")?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(
            1,
            found(read.clone(), Ok(AgreementState::NeverAsked)),
        ));
        let shown = state.view().files[0].shown.clone();
        let answered = Event::Answered {
            ticket: 1,
            shown: shown.clone(),
            answer: Answer::Use,
        };

        assert_eq!(
            state.apply(answered),
            [Effect::Keep {
                shown,
                answer: Answer::Use
            }]
        );
        assert!(state.view().keeping);
        // A second click says nothing new, and is told the same.
        let again = Event::Answered {
            ticket: 2,
            shown: state.view().files[0].shown.clone(),
            answer: Answer::Use,
        };
        assert!(state.apply(again).is_empty());
        // A question sent right after the click waits for the answer.
        assert!(state.apply(Event::LookWanted).is_empty());
        let waits_for = state.latest_asked();
        let effects = state.apply(Event::Kept(Ok(())));
        let look = waits_for + 1;
        let told = Effect::ToldKept {
            tickets: vec![1, 2],
            from: look,
        };
        assert_eq!(effects, [told, Effect::Look(look)]);
        Ok(())
    }

    #[test]
    fn an_answer_that_was_not_kept_is_said_and_not_used() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = project(folder.path(), "Theirs.")?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(
            1,
            found(read.clone(), Ok(AgreementState::NeverAsked)),
        ));
        let shown = state.view().files[0].shown.clone();
        state.apply(Event::Answered {
            ticket: 1,
            shown,
            answer: Answer::Use,
        });

        state.apply(Event::Kept(Err(Arc::from("the disk is full"))));
        state.apply(looked(2, found(read, Ok(AgreementState::NeverAsked))));

        assert_eq!(state.view().trouble.as_deref(), Some("the disk is full"));
        assert_eq!(state.view().asking().count(), 1);
        assert!(!state.in_force().fragment.contains("Theirs."));
        Ok(())
    }

    #[test]
    fn an_answer_before_the_first_look_waits_for_it() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = project(folder.path(), "Now.")?;
        let mut before = InstructionsState::default();
        before.apply(Event::LookWanted);
        before.apply(looked(
            1,
            found(read.clone(), Ok(AgreementState::NeverAsked)),
        ));
        let shown = before.view().files[0].shown.clone();

        // Started again, and answered about what the one before showed.
        let mut state = InstructionsState::default();
        assert_eq!(state.apply(Event::LookWanted), [Effect::Look(1)]);
        let answer = Answer::Use;
        let said = Event::Answered {
            ticket: 1,
            shown: shown.clone(),
            answer,
        };
        assert_eq!(state.apply(said), []);
        let effects = state.apply(looked(1, found(read, Ok(AgreementState::NeverAsked))));
        assert_eq!(effects, [Effect::Keep { shown, answer }]);
        Ok(())
    }

    #[test]
    fn only_a_file_the_person_was_shown_takes_an_answer() -> Outcome {
        let folder = tempfile::tempdir()?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(
            1,
            found(
                project(folder.path(), "Now.")?,
                Ok(AgreementState::NeverAsked),
            ),
        ));
        let path = state.view().files[0].shown.path.clone();

        let effects = state.apply(Event::Answered {
            ticket: 1,
            shown: FileShown::new(path, "Before."),
            answer: Answer::Use,
        });

        let told = Effect::ToldNotKept {
            tickets: vec![1],
            why: NotKept::NotAsShown,
        };
        assert_eq!(effects, [told]);
        // Nothing is left to wait for.
        assert_eq!(state.apply(Event::LookWanted), [Effect::Look(2)]);
        Ok(())
    }

    #[test]
    fn a_file_that_was_left_out_can_be_looked_at_again() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = project(folder.path(), "Theirs.")?;
        let left_out = found(read, Ok(AgreementState::Answered(Answer::LeaveOut)));
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(1, left_out.clone()));
        let shown = state.view().files[0].shown.clone();

        state.apply(Event::AskAgain(shown.clone()));

        assert_eq!(standings(&state), [Standing::Again, Standing::Own]);
        // It comes before a file that only happens to wait.
        let mut view = state.view();
        let mut waits = view.files[0].clone();
        waits.standing = Standing::New;
        view.files = std::iter::once(waits)
            .chain(view.files.iter().cloned())
            .collect();
        assert_eq!(view.next().map(|file| file.standing), Some(Standing::Again));
        // Asking is no yes.
        assert!(!state.in_force().fragment.contains("Theirs."));
        // Left out once more, it is no longer asked about.
        state.apply(Event::Answered {
            ticket: 1,
            shown,
            answer: Answer::LeaveOut,
        });
        state.apply(Event::Kept(Ok(())));
        state.apply(looked(2, left_out));
        assert_eq!(state.view().asking().count(), 0);
        Ok(())
    }

    #[test]
    fn an_answer_about_one_file_leaves_the_wish_to_see_another() -> Outcome {
        let folder = tempfile::tempdir()?;
        let inside = folder.path().join("app");
        std::fs::create_dir_all(&inside)?;
        std::fs::write(folder.path().join("AGENTS.md"), "Outer.")?;
        std::fs::write(inside.join("AGENTS.md"), "Inner.")?;
        let read = AgentInstructions::discover_with_root(&inside, folder.path(), None)?;
        let left_out = found(read, Ok(AgreementState::Answered(Answer::LeaveOut)));
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(1, left_out.clone()));
        let files = state.view().files;
        for file in files.iter() {
            state.apply(Event::AskAgain(file.shown.clone()));
        }

        state.apply(Event::Answered {
            ticket: 1,
            shown: files[0].shown.clone(),
            answer: Answer::LeaveOut,
        });
        state.apply(Event::Kept(Ok(())));
        state.apply(looked(2, left_out));

        assert_eq!(
            standings(&state),
            [Standing::Answered(Answer::LeaveOut), Standing::Again]
        );
        Ok(())
    }

    #[test]
    fn answers_wait_their_turn_and_the_look_waits_for_the_last() -> Outcome {
        let folder = tempfile::tempdir()?;
        let inside = folder.path().join("app");
        std::fs::create_dir_all(&inside)?;
        std::fs::write(folder.path().join("AGENTS.md"), "Outer.")?;
        std::fs::write(inside.join("AGENTS.md"), "Inner.")?;
        let read = AgentInstructions::discover_with_root(&inside, folder.path(), None)?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(1, found(read, Ok(AgreementState::NeverAsked))));
        assert_eq!(state.in_force().waiting.len(), 2);
        let files = state.view().files;
        let answered = |ticket: u64, file: usize| Event::Answered {
            ticket,
            shown: files[file].shown.clone(),
            answer: Answer::Use,
        };
        let keep = |file: usize| Effect::Keep {
            shown: files[file].shown.clone(),
            answer: Answer::Use,
        };

        assert_eq!(state.apply(answered(1, 0)), [keep(0)]);
        assert!(state.apply(answered(2, 1)).is_empty());

        let first = Effect::ToldKept {
            tickets: vec![1],
            from: 2,
        };
        assert_eq!(state.apply(Event::Kept(Ok(()))), [first, keep(1)]);
        let second = Effect::ToldKept {
            tickets: vec![2],
            from: 3,
        };
        assert_eq!(state.apply(Event::Kept(Ok(()))), [second, Effect::Look(3)]);
        Ok(())
    }

    #[test]
    fn files_that_cannot_be_looked_at_are_no_longer_used() -> Outcome {
        let folder = tempfile::tempdir()?;
        let mut state = InstructionsState::default();
        state.apply(Event::LookWanted);
        state.apply(looked(
            1,
            found(
                project(folder.path(), "Theirs.")?,
                Ok(AgreementState::Answered(Answer::Use)),
            ),
        ));

        state.apply(Event::LookWanted);
        state.apply(Event::Looked {
            look: 2,
            found: Err(Arc::from("the folder is gone")),
        });

        let given = state.in_force();
        assert!(given.fragment.is_empty() && given.sources.is_empty());
        assert_eq!(given.news.trouble.as_deref(), Some("the folder is gone"));
        assert_eq!(state.view().trouble.as_deref(), Some("the folder is gone"));
        Ok(())
    }

    #[test]
    fn a_file_put_off_is_asked_about_again_once_it_changes_or_the_person_wants_to() -> Outcome {
        let folder = tempfile::tempdir()?;
        let never = || Ok(AgreementState::NeverAsked);
        let look_at = |state: &mut InstructionsState, text: &str, said| -> Outcome {
            let Some(Effect::Look(look)) = state.apply(Event::LookWanted).pop() else {
                return Err("no look".into());
            };
            state.apply(looked(look, found(project(folder.path(), text)?, said)));
            Ok(())
        };
        let mut state = InstructionsState::default();
        look_at(&mut state, "Theirs.", never())?;
        let shown = state.view().files[0].shown.clone();

        state.apply(Event::PutOff(shown.clone()));
        look_at(&mut state, "Theirs.", never())?;
        let file = state.view().files[0].clone();
        assert!(file.put_off && file.standing == Standing::New);
        assert_eq!(state.view().next(), None);
        assert!(state.in_force().waiting.is_empty());
        assert!(!state.in_force().fragment.contains("Theirs."));

        look_at(&mut state, "Theirs, and more.", never())?;
        assert!(state.view().next().is_some());
        look_at(&mut state, "Theirs.", never())?;
        assert_eq!(state.view().next(), None);
        state.apply(Event::AskAgain(shown.clone()));
        assert!(state.view().next().is_some());

        // One they had answered about stays as they answered.
        look_at(
            &mut state,
            "Theirs.",
            Ok(AgreementState::Answered(Answer::LeaveOut)),
        )?;
        assert_eq!(standings(&state)[0], Standing::Again);
        state.apply(Event::PutOff(shown));
        let file = state.view().files[0].clone();
        assert_eq!(file.standing, Standing::Answered(Answer::LeaveOut));
        assert!(!file.put_off);
        Ok(())
    }

    #[test]
    fn a_file_that_cannot_be_used_is_news_until_told_and_when_it_comes_back() -> Outcome {
        let folder = tempfile::tempdir()?;
        let read = |text: &str| -> Result<Found, Box<dyn std::error::Error>> {
            let read = project(folder.path(), text)?;
            Ok(found(read, Ok(AgreementState::NeverAsked)))
        };
        let too_large = "x".repeat(usize::try_from(super::super::MAX_INSTRUCTION_FILE_BYTES)? + 1);
        let mut state = InstructionsState::default();
        state.apply(looked(1, read(&too_large)?));

        let news = state.in_force().news;
        assert_eq!(news.files.len(), 1);
        assert_eq!(state.view().news, news);
        state.apply(Event::Told(news.clone()));
        assert!(state.in_force().news.is_empty());

        // A look that fails is news of its own, and no word on the file.
        let failed = |look| Event::Looked {
            look,
            found: Err(Arc::from("no such folder")),
        };
        state.apply(failed(2));
        let trouble = state.in_force().news;
        assert_eq!(trouble.trouble.as_deref(), Some("no such folder"));
        assert!(trouble.files.is_empty());
        state.apply(Event::Told(trouble));
        state.apply(failed(3));
        assert!(state.in_force().news.is_empty());

        state.apply(looked(4, read(&too_large)?));
        assert!(state.in_force().news.is_empty());
        assert_eq!(state.view().left_out.len(), 1);
        state.apply(looked(5, read("Fine.")?));
        state.apply(looked(6, read(&too_large)?));
        assert_eq!(state.in_force().news, news);
        Ok(())
    }
}
