//! The rules, with the time given to them, so that a test needs no clock.

use std::time::{Duration, Instant};

/// How long work has to take before its end is worth telling. The end of
/// anything shorter comes while the person is still there.
pub const LONG_WORK: Duration = Duration::from_secs(10);

/// How long the keyboard has to be still before the person counts as away,
/// where the front end cannot tell whether its window is in use.
pub const STILL: Duration = Duration::from_secs(10);

/// How long a question is up before it is told, and how long someone has
/// to be there with it to have seen it.
pub(super) const SEEN: Duration = Duration::from_secs(3);

/// How long after its end work is told, in case more follows at once.
const MORE: Duration = Duration::from_secs(1);

/// Whether the person is at the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Presence {
    /// Its window is the one in use.
    Here,
    /// They are in the application, and at something else in it, such as
    /// another conversation. It shows how this one stands, so nothing is
    /// told. What is still asked when they leave the application is.
    Elsewhere,
    /// Another window is.
    Away,
    /// The front end cannot tell. The keyboard says it instead.
    #[default]
    Unknown,
}

/// How work ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WorkEnd {
    /// It is done.
    Finished,
    /// It failed.
    Failed,
    /// The person stopped it.
    Stopped,
}

/// Something that happened in a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Happened {
    /// The person came or left. Say [`Presence::Here`] or
    /// [`Presence::Away`] each time the window gains or loses the focus.
    /// In an application with several conversations, the ones that are not
    /// shown are told [`Presence::Elsewhere`] while it has the focus.
    Presence(Presence),
    /// The person used the keyboard.
    Typed,
    /// A turn began, or a command of the person's own. Several may run side
    /// by side: say this for each.
    WorkBegan,
    /// One of them ended. The person is called when the last one has, and
    /// hears of a failure if any of them failed. An end with no beginning
    /// is passed over.
    WorkEnded(WorkEnd),
    /// A question waits for the person's answer, by a number that names
    /// it, such as its ticket.
    Asked(u64),
    /// That question was answered or taken down.
    Answered(u64),
}

/// How a conversation stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Standing {
    /// Nothing runs, and there is nothing the person has not seen.
    #[default]
    Quiet,
    /// The model works, or a command of the person's own.
    Working,
    /// A question waits for the person.
    NeedsAnswer,
    /// Work finished, and the person has not been there since.
    Finished,
    /// Work failed, and the person has not been there since.
    Failed,
}

/// What a notice is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum About {
    /// A question waits for the person.
    Question,
    /// Long work finished.
    Finished,
    /// Long work failed.
    Failed,
}

#[derive(Debug, Clone)]
struct Asked {
    id: u64,
    at: Instant,
    told: bool,
}

/// Work that goes on, one piece or several side by side.
#[derive(Debug, Clone)]
struct Working {
    /// When the first piece began.
    since: Instant,
    pieces: usize,
    /// Whether one that has ended failed.
    failed: bool,
}

#[derive(Debug, Clone)]
struct Over {
    at: Instant,
    failed: bool,
    /// Whether it took long enough to be told, and has not been.
    to_tell: bool,
}

/// One conversation: what goes on in it, and whether the person is there.
///
/// A plain value for a front end that has its own actor and timer. Others
/// start [`Attention`](super::Attention), which holds one for each
/// conversation.
#[derive(Debug, Clone)]
pub struct Watch {
    presence: Presence,
    /// Since when `presence` holds.
    since: Instant,
    typed: Instant,
    working: Option<Working>,
    asked: Vec<Asked>,
    over: Option<Over>,
}

impl Watch {
    /// A conversation the person has just opened.
    #[must_use]
    pub const fn new(now: Instant) -> Self {
        Self {
            presence: Presence::Unknown,
            since: now,
            typed: now,
            working: None,
            asked: Vec::new(),
            over: None,
        }
    }

    /// Takes in what happened at `now`.
    pub fn happened(&mut self, what: Happened, now: Instant) {
        match what {
            Happened::Presence(presence) => {
                if presence == self.presence {
                    return;
                }
                if self.presence == Presence::Here {
                    let since = self.since;
                    for asked in &mut self.asked {
                        // They have had the time to see it.
                        if now.saturating_duration_since(asked.at.max(since)) >= SEEN {
                            asked.told = true;
                        }
                    }
                }
                self.presence = presence;
                self.since = now;
                match (presence, &mut self.over) {
                    (Presence::Here, over) => *over = None,
                    // They are back, and see how it stands.
                    (Presence::Elsewhere, Some(over)) => over.to_tell = false,
                    _ => {}
                }
            }
            Happened::Typed => {
                self.typed = now;
                self.over = None;
            }
            Happened::WorkBegan => {
                let working = self.working.get_or_insert(Working {
                    since: now,
                    pieces: 0,
                    failed: false,
                });
                working.pieces += 1;
                self.over = None;
            }
            Happened::WorkEnded(end) => {
                let Some(working) = self.working.as_mut() else {
                    return;
                };
                working.failed |= end == WorkEnd::Failed;
                working.pieces -= 1;
                if working.pieces > 0 {
                    return;
                }
                let Working { since, failed, .. } = working.clone();
                self.working = None;
                if end == WorkEnd::Stopped || self.presence == Presence::Here {
                    return;
                }
                self.over = Some(Over {
                    at: now,
                    failed,
                    to_tell: self.presence != Presence::Elsewhere
                        && now.saturating_duration_since(since) >= LONG_WORK,
                });
            }
            Happened::Asked(id) => self.asked.push(Asked {
                id,
                at: now,
                told: false,
            }),
            Happened::Answered(id) => self.asked.retain(|asked| asked.id != id),
        }
    }

    /// How the conversation stands.
    #[must_use]
    pub fn standing(&self) -> Standing {
        if !self.asked.is_empty() {
            Standing::NeedsAnswer
        } else if self.working.is_some() {
            Standing::Working
        } else {
            match &self.over {
                Some(over) if over.failed => Standing::Failed,
                Some(_) => Standing::Finished,
                None => Standing::Quiet,
            }
        }
    }

    /// From when on the person counts as away. `None` while they are in the
    /// application.
    fn away_from(&self) -> Option<Instant> {
        match self.presence {
            Presence::Here | Presence::Elsewhere => None,
            Presence::Away => Some(self.since),
            Presence::Unknown => Some(self.typed + STILL),
        }
    }

    /// When there will be something to tell, if nothing else happens.
    #[must_use]
    pub fn due(&self) -> Option<Instant> {
        let away = self.away_from()?;
        let question = self
            .asked
            .iter()
            .filter(|asked| !asked.told)
            .map(|asked| asked.at + SEEN)
            .min();
        let over = self
            .over
            .as_ref()
            .filter(|over| over.to_tell)
            .map(|over| over.at + MORE);
        question
            .into_iter()
            .chain(over)
            .min()
            .map(|due| due.max(away))
    }

    /// What to tell the person at `now`, once. Everything that is due goes
    /// with it: two questions are one reason to come back.
    pub fn take_notice(&mut self, now: Instant) -> Option<About> {
        if self.due()? > now {
            return None;
        }
        if self.asked.iter().any(|asked| !asked.told) {
            for asked in &mut self.asked {
                asked.told = true;
            }
            return Some(About::Question);
        }
        let over = self.over.as_mut()?;
        over.to_tell = false;
        Some(if over.failed {
            About::Failed
        } else {
            About::Finished
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation opened at zero, and what happens in it by the second.
    struct Story {
        zero: Instant,
        watch: Watch,
    }

    impl Story {
        fn new(presence: Presence) -> Self {
            let zero = Instant::now();
            let mut watch = Watch::new(zero);
            watch.happened(Happened::Presence(presence), zero);
            Self { zero, watch }
        }

        fn at(&mut self, second: u64, what: Happened) -> &mut Self {
            self.watch
                .happened(what, self.zero + Duration::from_secs(second));
            self
        }

        /// The next notice, and the second it comes at.
        fn next(&mut self) -> Option<(About, u64)> {
            let due = self.watch.due()?;
            let about = self.watch.take_notice(due).expect("it is due");
            Some((about, due.duration_since(self.zero).as_secs()))
        }
    }

    const FINISHED: Happened = Happened::WorkEnded(WorkEnd::Finished);

    #[test]
    fn long_work_is_told_to_someone_who_is_away_and_to_nobody_else() {
        let mut away = Story::new(Presence::Away);
        away.at(0, Happened::WorkBegan).at(10, FINISHED);
        assert_eq!(away.next(), Some((About::Finished, 11)));
        assert_eq!(away.next(), None);
        assert_eq!(away.watch.standing(), Standing::Finished);
        away.at(20, Happened::Presence(Presence::Here));
        assert_eq!(away.watch.standing(), Standing::Quiet);

        let mut here = Story::new(Presence::Here);
        here.at(0, Happened::WorkBegan).at(60, FINISHED);
        assert_eq!(here.next(), None);
        // They saw it end, so leaving afterwards brings nothing.
        here.at(61, Happened::Presence(Presence::Away));
        assert_eq!(here.next(), None);
        assert_eq!(here.watch.standing(), Standing::Quiet);
    }

    #[test]
    fn short_work_and_work_that_was_stopped_are_not_told() {
        let mut short = Story::new(Presence::Away);
        short.at(0, Happened::WorkBegan).at(9, FINISHED);
        assert_eq!(short.next(), None);
        assert_eq!(short.watch.standing(), Standing::Finished);

        let mut stopped = Story::new(Presence::Away);
        stopped
            .at(0, Happened::WorkBegan)
            .at(60, Happened::WorkEnded(WorkEnd::Stopped));
        assert_eq!(stopped.next(), None);
        assert_eq!(stopped.watch.standing(), Standing::Quiet);
    }

    #[test]
    fn a_failure_is_told_as_one() {
        let mut story = Story::new(Presence::Away);
        story
            .at(0, Happened::WorkBegan)
            .at(30, Happened::WorkEnded(WorkEnd::Failed));
        assert_eq!(story.watch.standing(), Standing::Failed);
        assert_eq!(story.next(), Some((About::Failed, 31)));
    }

    #[test]
    fn work_that_is_followed_by_more_is_told_at_the_end_of_the_last() {
        let mut story = Story::new(Presence::Away);
        story
            .at(0, Happened::WorkBegan)
            .at(30, FINISHED)
            .at(30, Happened::WorkBegan);
        assert_eq!(story.next(), None);
        assert_eq!(story.watch.standing(), Standing::Working);
        story.at(50, FINISHED);
        assert_eq!(story.next(), Some((About::Finished, 51)));
    }

    #[test]
    fn a_command_run_beside_a_turn_does_not_end_the_turn() {
        let mut story = Story::new(Presence::Away);
        story
            .at(0, Happened::WorkBegan)
            .at(5, Happened::WorkBegan)
            .at(6, Happened::WorkEnded(WorkEnd::Failed));
        assert_eq!(story.next(), None);
        assert_eq!(story.watch.standing(), Standing::Working);
        story.at(20, FINISHED);
        assert_eq!(story.next(), Some((About::Failed, 21)));
        // An end too many changes nothing.
        story.at(22, FINISHED);
        assert_eq!(story.watch.standing(), Standing::Failed);
    }

    #[test]
    fn a_question_is_told_when_nobody_has_seen_it() {
        let mut away = Story::new(Presence::Away);
        away.at(5, Happened::Asked(1));
        assert_eq!(away.next(), Some((About::Question, 8)));
        assert_eq!(away.next(), None);
        assert_eq!(away.watch.standing(), Standing::NeedsAnswer);

        // They turned away just as it went up.
        let mut turned = Story::new(Presence::Here);
        turned
            .at(5, Happened::Asked(1))
            .at(6, Happened::Presence(Presence::Away));
        assert_eq!(turned.next(), Some((About::Question, 8)));

        // They looked at it, and went to find out what to answer.
        let mut seen = Story::new(Presence::Here);
        seen.at(5, Happened::Asked(1))
            .at(9, Happened::Presence(Presence::Away));
        assert_eq!(seen.next(), None);
        assert_eq!(seen.watch.standing(), Standing::NeedsAnswer);
    }

    #[test]
    fn someone_elsewhere_in_the_application_sees_how_it_stands_and_is_not_told() {
        let mut story = Story::new(Presence::Elsewhere);
        story.at(0, Happened::WorkBegan).at(60, FINISHED);
        assert_eq!(story.next(), None);
        assert_eq!(story.watch.standing(), Standing::Finished);
        // It was there to see, so leaving brings nothing.
        story.at(70, Happened::Presence(Presence::Away));
        assert_eq!(story.next(), None);
        assert_eq!(story.watch.standing(), Standing::Finished);
        story.at(80, Happened::Presence(Presence::Here));
        assert_eq!(story.watch.standing(), Standing::Quiet);

        // Whoever comes back to the application sees it there too.
        let mut back = Story::new(Presence::Away);
        back.at(0, Happened::WorkBegan)
            .at(60, FINISHED)
            .at(60, Happened::Presence(Presence::Elsewhere))
            .at(90, Happened::Presence(Presence::Away));
        assert_eq!(back.next(), None);
        assert_eq!(back.watch.standing(), Standing::Finished);
    }

    #[test]
    fn a_question_still_open_when_they_leave_the_application_is_told() {
        let mut story = Story::new(Presence::Elsewhere);
        story.at(5, Happened::Asked(1));
        assert_eq!(story.next(), None);
        assert_eq!(story.watch.standing(), Standing::NeedsAnswer);
        story.at(60, Happened::Presence(Presence::Away));
        assert_eq!(story.next(), Some((About::Question, 60)));
        assert_eq!(story.next(), None);

        // They had read it before they went to another conversation.
        let mut read = Story::new(Presence::Here);
        read.at(5, Happened::Asked(1))
            .at(9, Happened::Presence(Presence::Elsewhere))
            .at(20, Happened::Presence(Presence::Away));
        assert_eq!(read.next(), None);
    }

    #[test]
    fn an_answered_question_is_not_told_and_the_next_one_is() {
        let mut story = Story::new(Presence::Away);
        story.at(0, Happened::Asked(1)).at(1, Happened::Answered(1));
        assert_eq!(story.next(), None);
        story.at(2, Happened::Asked(2));
        assert_eq!(story.next(), Some((About::Question, 5)));
        // One more while the person is still away is news of its own.
        story.at(20, Happened::Asked(3));
        assert_eq!(story.next(), Some((About::Question, 23)));
    }

    #[test]
    fn questions_and_work_that_are_due_together_are_one_notice_each() {
        let mut story = Story::new(Presence::Away);
        story.at(0, Happened::Asked(1)).at(1, Happened::Asked(2));
        assert_eq!(story.next(), Some((About::Question, 3)));
        assert_eq!(story.next(), None);
    }

    #[test]
    fn a_still_keyboard_stands_in_for_a_window_that_says_nothing() {
        let mut story = Story::new(Presence::Unknown);
        story.at(0, Happened::Typed).at(0, Happened::WorkBegan);
        story.at(12, Happened::Asked(1));
        assert_eq!(story.next(), Some((About::Question, 15)));
        story.at(20, Happened::Typed).at(21, Happened::Answered(1));
        story.at(25, FINISHED);
        // Ten seconds after the last key, not at once.
        assert_eq!(story.next(), Some((About::Finished, 30)));

        // Whoever types after the end has seen it.
        let mut typing = Story::new(Presence::Unknown);
        typing
            .at(0, Happened::WorkBegan)
            .at(15, Happened::Typed)
            .at(16, FINISHED)
            .at(17, Happened::Typed);
        assert_eq!(typing.next(), None);
        assert_eq!(typing.watch.standing(), Standing::Quiet);
    }
}
