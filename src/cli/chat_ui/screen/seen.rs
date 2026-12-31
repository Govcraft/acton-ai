//! The open chat as the library's session shows it, drawn as it changes.
//!
//! The session publishes the whole chat each time. A terminal prints a line
//! once and never takes it back, so what is kept here is what of the chat is
//! drawn already.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use super::{Ended, Line, Screen, Step as Shows};
use crate::cli::chat_ui::agents_md;
use crate::cli::chat_ui::receipt::{Brief, Plans, Spends};
use crate::cli::chat_ui::skills;
use crate::cli::chat_ui::task_news;
use crate::cli::chat_ui::turn_news::Drawn;
use crate::cli::project_memory;
use crate::config::tool::ProposeSetting;
use crate::messages::Image;
use crate::session::note::Ending as AnswerEnding;
use crate::session::row::{Answer, AskedBy, Row, RowId, What};
use crate::session::view::{RunningTurn, Step, View, Without};
use crate::shell::{Ending, Shared, MARK};
use crate::types::TurnId;

/// What of the open chat is drawn.
#[derive(Debug, Default)]
pub(super) struct Chat {
    /// What is over and was drawn, or was there before.
    rows: HashSet<RowId>,
    /// The turn that runs, by the row its answer will be.
    turn: Option<(RowId, Drawn)>,
    /// The command of the person's own that runs, or whose end the screen
    /// has not heard of. What it prints does not come with the chat.
    command: Option<RowId>,
    /// Whether the last of what it printed is drawn.
    command_ended: bool,
    errand: Option<RowId>,
    /// The questions about calls that were put to the person.
    asked: Vec<u64>,
    /// The changes the model proposes that were put to them.
    proposed: Arc<[ProposeSetting]>,
    /// The turn whose missing companions were spoken of.
    went_without: Option<RowId>,
    /// What there is to say of the pictures of a message, until it is drawn.
    pictures: Vec<(Sent, Vec<Line>)>,
    /// Why something is not saved, as long as it is not.
    unsaved: Option<Arc<str>>,
    /// The name of the agent that the chat runs as.
    agent: Option<String>,
    /// The message the person took back last, and the pictures that came
    /// with it. It may have gone all the same.
    taken_back: Option<(Sent, Vec<Image>)>,
}

/// A message on its way. A turn that takes it in shows only its words.
#[derive(Clone, Debug)]
struct Sent {
    row: RowId,
    text: Arc<str>,
}

impl Sent {
    /// Whether it is this one, which is a row of its own or went into a turn.
    fn is(&self, row: Option<&RowId>, text: &str) -> bool {
        row.map_or_else(|| self.text.trim() == text.trim(), |row| self.row == *row)
    }
}

impl Chat {
    pub(super) fn taken_back(&mut self, row: RowId, text: Arc<str>, pictures: Vec<Image>) {
        self.taken_back = Some((Sent { row, text }, pictures));
    }

    pub(super) fn agent(&self) -> Option<&str> {
        self.agent.as_deref()
    }

    pub(super) fn unsaved(&self) -> Option<&str> {
        self.unsaved.as_deref()
    }
}

/// What is said under a turn that ended, besides what the session shows.
#[derive(Clone, Debug)]
pub(crate) struct Over {
    /// The answer it is about.
    pub row: RowId,
    /// Why the turn failed, when it did.
    pub failure: Vec<Line>,
    /// The tokens it was sent and wrote, when its answer says so.
    pub used: Option<(u64, u64)>,
    /// Whether it used more than anybody counted.
    pub incomplete: bool,
    /// What the turn's record adds to the line under it, when the turn was
    /// recorded.
    pub brief: Option<Brief>,
    /// What has been spent, now that the turn has been paid for.
    pub spend: Spends,
    /// What each ChatGPT plan has used, now that the turn is counted.
    pub plans: Plans,
    /// The setup the turn was made with, in its short form, when the turn
    /// asked a model.
    pub setup: Option<String>,
    /// What to say under the turn: that its setup changed, that another
    /// provider took over, or that it is not on record.
    pub notes: Vec<Line>,
    /// The web pages the turn drew on, listed between the answer and the
    /// line on what the turn took.
    pub sources: Vec<Line>,
}

/// The chat as it is now, with what the terminal says besides it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Latest {
    pub view: View,
    /// Lines for under the question that was sent last.
    pub said: Vec<Line>,
    /// What goes under a turn that ended.
    pub over: Option<Over>,
}

/// What happened in the chat since the screen last looked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Happened {
    /// A turn began.
    TurnBegan,
    /// A turn ended so.
    TurnEnded(Ended),
    /// A call waits for the person's yes.
    Asked(u64),
    /// A command of the person's own began.
    CommandBegan,
    /// It is the turn of a command of the chat's own.
    ErrandBegan {
        /// Its name.
        row: RowId,
        /// What the person wrote.
        text: Arc<str>,
    },
    /// That is over. Whether the person had stopped it.
    ErrandOver(bool),
}

/// What the person is told that the turn has to do without.
pub(crate) fn went_without(view: &View) -> impl Iterator<Item = String> + '_ {
    view.went_without.iter().filter_map(|without| {
        Some(match without {
            Without::KeptFiles(why) => format!(
                "The files this turn changes are not kept as they were: {}",
                super::on_one_line(why)
            ),
            Without::Instructions(why) => agents_md::not_looked_at(why),
            Without::MemoryNews(why) => format!(
                "Memory could not be checked for changes: {}",
                super::on_one_line(why)
            ),
            Without::Skills(why) => format!(
                "The skill folders could not be checked for changes: {}",
                super::on_one_line(why)
            ),
            Without::Reports(why) => format!(
                "The project could not be asked for news of its tasks: {}",
                super::on_one_line(why)
            ),
            // Said when the turn is over.
            Without::Record(_) => return None,
        })
    })
}

impl Screen {
    /// These are on the terminal already, or are not to be drawn.
    #[must_use]
    pub(crate) fn knowing(mut self, rows: &[Row]) -> Self {
        self.chat.rows = rows.iter().map(|row| row.id.clone()).collect();
        self
    }

    /// Whether the input box is `/settings`' own, so that what waits must
    /// not go.
    pub(crate) fn holds_the_box(&self) -> bool {
        self.settings.holds_the_box() || self.back.holds_the_box() || self.chats.holds_the_box()
    }

    /// The chat has what the person entered first of what it did not have.
    pub(crate) fn arrived(&mut self) {
        self.entered.pop_front();
        self.one_arrived();
    }

    /// There is something to say of the pictures that a message on its way
    /// names. It is said where the message is shown.
    pub(crate) fn about_pictures(&mut self, row: RowId, text: Arc<str>, lines: Vec<Line>) {
        self.chat.pictures.push((Sent { row, text }, lines));
    }

    /// The chat did not take what was entered, for the reason that `lines`
    /// give. The pictures that went with it are beside the box again.
    pub(crate) fn not_taken(
        &mut self,
        row: Option<&RowId>,
        lines: Vec<Line>,
        copied: Vec<Image>,
        now: Instant,
    ) {
        self.beside.put_back(copied, now);
        let pictures = &mut self.chat.pictures;
        pictures.retain(|(sent, _)| Some(&sent.row) != row);
        self.say(lines);
    }

    /// Whether what a command prints can be shown: the chat has come to it,
    /// and its end was not heard of yet.
    pub(crate) const fn takes_output(&self) -> bool {
        self.chat.command.is_some() && !self.chat.command_ended
    }

    /// The command that prints is over, as whoever runs it says.
    pub(crate) fn output_ended(&mut self, ending: &Ending, shared: Shared, now: Instant) {
        self.chat.command_ended = true;
        self.command_ended(ending, shared, now);
    }

    /// The row that can be stopped, as the session names it.
    pub(crate) fn stoppable(&self) -> Option<&RowId> {
        let turn = self.chat.turn.as_ref().map(|(row, _)| row);
        turn.or(self.chat.command.as_ref())
    }

    /// Draws what is new in the chat, and adds what happened to `did`.
    /// Returns `false` when a command is over whose output is still on its
    /// way. The rest is drawn when this is called again after it.
    pub(crate) fn seen(
        &mut self,
        latest: &mut Latest,
        now: Instant,
        did: &mut Vec<Happened>,
    ) -> bool {
        let Latest { view, said, over } = latest;
        self.chats.seen(view);
        self.seen_plan(view);
        self.context(view.room);
        self.stand_in.clone_from(&view.stand_in);
        let agent = view.settings.own.agent();
        self.chat.agent = agent.map(|agent| agent.name.clone());
        self.seen_errand_over(view, did);
        if !self.seen_command_over(view, now) {
            return false;
        }
        for row in view.rows.iter() {
            if self.chat.rows.contains(&row.id) {
                continue;
            }
            match &row.what {
                What::Question(asked) if asked.by != AskedBy::ThePerson => {}
                What::Question(asked) => {
                    self.flush_partial();
                    self.show_question(asked);
                    self.goes_with(Some(&row.id), &asked.text);
                }
                What::Answer(answer) => {
                    if !self.is_at(&row.id) {
                        self.begins(&row.id, answer.turn.clone(), now, did);
                    }
                    self.say(std::mem::take(said));
                    self.missed(&row.id, view);
                    let over = over.take_if(|over| over.row == row.id);
                    self.answered(answer, over, now, did);
                }
                What::Command(ran) => {
                    self.begins_command(&row.id, &ran.command, did);
                    if !self.seen_command_over(view, now) {
                        return false;
                    }
                }
                What::MemoryChanged(changes) => {
                    let line = Line::dim(format!("  {}", project_memory::changed(changes)));
                    self.say(vec![line]);
                }
                What::SkillsChanged(changes) => {
                    let line = Line::dim(format!("  {}", skills::told(changes)));
                    self.say(vec![line]);
                }
                What::Reported(news) => {
                    let line = Line::dim(format!("  {}", task_news::told(news)));
                    self.say(vec![line]);
                }
                // The status row says that a plan comes first, and the app
                // says no other notes in this chat.
                What::Noted(_) => {}
            }
            self.chat.rows.insert(row.id.clone());
        }
        let still: HashSet<&RowId> = view.rows.iter().map(|row| &row.id).collect();
        self.chat.rows.retain(|row| still.contains(row));
        match &view.turn {
            Some(turn) => {
                if !self.is_at(&turn.row) {
                    self.begins(&turn.row, Some(turn.turn.clone()), now, did);
                }
                self.say(std::mem::take(said));
                if turn.step != Step::Sending {
                    self.missed(&turn.row, view);
                }
                self.goes_on(turn, now);
            }
            // It left no answer. That it is over has to be shown all the
            // same.
            None if self.chat.turn.is_some() => self.ends(Ended::Stopped, now, did),
            None => {}
        }
        self.say(std::mem::take(said));
        if let Some(running) = &view.command {
            self.begins_command(&running.row, &running.command, did);
        }
        self.seen_errand(view, did);
        self.seen_questions(view, now, did);
        self.queued = view.queue.clone();
        self.chat.unsaved.clone_from(&view.unsaved.why);
        self.busy = view.turn.is_some() || view.command.is_some() || view.errand.is_some();
        true
    }

    fn begins_command(&mut self, row: &RowId, command: &str, did: &mut Vec<Happened>) {
        if self.chat.command.as_ref() == Some(row) || self.chat.rows.contains(row) {
            return;
        }
        self.chat.command = Some(row.clone());
        self.chat.command_ended = false;
        self.show_message(&format!("{MARK}{command}"));
        self.sent_after_all(Some(row), &format!("{MARK}{command}"));
        did.push(Happened::CommandBegan);
    }

    /// Whether the command that was at hand is done with, or still runs.
    /// It is not while the last of what it printed is on its way.
    fn seen_command_over(&mut self, view: &View, now: Instant) -> bool {
        let Some(at_hand) = self.chat.command.clone() else {
            return true;
        };
        if view.command.as_ref().is_some_and(|one| one.row == at_hand) {
            return true;
        }
        let row = view.rows.iter().find(|row| row.id == at_hand);
        // Nothing comes any more of one whose end nobody knows.
        let lost = row.is_none_or(|row| match &row.what {
            What::Command(ran) => ran.ending.is_none(),
            _ => false,
        });
        if !self.chat.command_ended {
            if !lost {
                return false;
            }
            let ending = Ending::Failed("it was lost".to_string());
            self.command_ended(&ending, Shared::default(), now);
        }
        self.chat.command = None;
        self.chat.rows.insert(at_hand);
        true
    }

    fn is_at(&self, row: &RowId) -> bool {
        self.chat.turn.as_ref().is_some_and(|(at, _)| at == row)
    }

    fn begins(&mut self, row: &RowId, turn: Option<TurnId>, now: Instant, did: &mut Vec<Happened>) {
        self.chat.turn = Some((row.clone(), Drawn::default()));
        self.turn_began(turn, now);
        did.push(Happened::TurnBegan);
    }

    fn goes_on(&mut self, turn: &RunningTurn, now: Instant) {
        let Some((_, drawn)) = &mut self.chat.turn else {
            return;
        };
        let news = drawn.running(turn);
        self.turn_went_on(&news, now);
        if turn.step == Step::WaitingForRoom {
            self.step(Shows::Room, now);
        } else if self.turn.as_ref().is_some_and(|it| it.step == Shows::Room) {
            // The request goes out next.
            self.step(Shows::Waiting, now);
        }
        if let Some(shown) = self.turn.as_mut() {
            shown.stopping |= turn.step == Step::Stopping;
            shown.agents_waiting = turn.agents_waiting_for_room;
        }
    }

    fn answered(
        &mut self,
        answer: &Answer,
        over: Option<Over>,
        now: Instant,
        did: &mut Vec<Happened>,
    ) {
        if let Some((_, drawn)) = &mut self.chat.turn {
            let news = drawn.over(answer);
            self.turn_went_on(&news, now);
        }
        if let Some(over) = over {
            self.used(over.used, over.incomplete);
            self.failed_because(over.failure);
            if let Some(brief) = over.brief {
                self.recorded(brief);
            }
            self.spent(over.spend);
            self.plans(over.plans);
            if over.setup.is_some() {
                self.set_up(over.setup);
            }
            self.noted(over.notes);
            self.sourced(over.sources);
        }
        let ended = match answer.ending {
            AnswerEnding::Complete => Ended::Completed,
            AnswerEnding::Failed => Ended::Failed,
            _ => Ended::Stopped,
        };
        self.ends(ended, now, did);
    }

    /// What the turn used, when none of its rounds were heard of, and
    /// whether that is all.
    fn used(&mut self, used: Option<(u64, u64)>, incomplete: bool) {
        if let Some(turn) = self.turn.as_mut() {
            turn.incomplete = incomplete;
        }
        let turn = self.turn.as_mut();
        let turn = turn.filter(|turn| turn.tokens_in + turn.tokens_out == 0);
        if let (Some(turn), Some(used)) = (turn, used) {
            (turn.tokens_in, turn.tokens_out) = used;
        }
    }

    fn ends(&mut self, ended: Ended, now: Instant, did: &mut Vec<Happened>) {
        self.chat.turn = None;
        self.turn_over(ended, now);
        did.push(Happened::TurnEnded(ended));
    }

    /// What the turn has to do without, once.
    fn missed(&mut self, row: &RowId, view: &View) {
        if view.went_without.is_empty() || self.chat.went_without.as_ref() == Some(row) {
            return;
        }
        self.chat.went_without = Some(row.clone());
        let lines = went_without(view);
        let lines = lines.map(|said| Line::dim(format!("  {said}"))).collect();
        self.say(lines);
    }

    /// A command of the chat's own that is done, before anything that comes
    /// after it.
    fn seen_errand_over(&mut self, view: &View, did: &mut Vec<Happened>) {
        let now = view.errand.as_ref().map(|errand| &errand.row);
        if self.chat.errand.is_some() && self.chat.errand.as_ref() != now {
            self.chat.errand = None;
            did.push(Happened::ErrandOver(self.work_was_stopped()));
            self.working = None;
        }
    }

    fn seen_errand(&mut self, view: &View, did: &mut Vec<Happened>) {
        let Some(errand) = view.errand.as_ref().filter(|_| self.chat.errand.is_none()) else {
            return;
        };
        self.chat.errand = Some(errand.row.clone());
        self.show_message(&errand.text);
        self.sent_after_all(Some(&errand.row), &errand.text);
        let (row, text) = (errand.row.clone(), Arc::clone(&errand.text));
        did.push(Happened::ErrandBegan { row, text });
    }

    fn seen_questions(&mut self, view: &View, now: Instant, did: &mut Vec<Happened>) {
        let open: Vec<u64> = view.asked_calls.iter().map(|call| call.ticket).collect();
        let before = std::mem::replace(&mut self.chat.asked, open.clone());
        for gone in before.iter().filter(|ticket| !open.contains(ticket)) {
            self.withdrawn(*gone, now);
        }
        for call in view.asked_calls.iter() {
            if !before.contains(&call.ticket) {
                self.asked(call, now);
                did.push(Happened::Asked(call.ticket));
            }
        }
        let open = &view.asked_settings;
        let before = std::mem::replace(&mut self.chat.proposed, Arc::clone(open));
        for gone in before.iter().filter(|one| !open.contains(one)) {
            let ticket = self.proposals.iter().find(|(_, id)| *id == gone.id);
            if let Some((ticket, _)) = ticket {
                self.withdrawn(*ticket, now);
            }
        }
        for proposal in open.iter().filter(|one| !before.contains(one)) {
            let ticket = self.asked_setting(proposal, now);
            did.push(Happened::Asked(ticket));
        }
    }

    /// What there is to say under a message that has just been drawn. `row`
    /// is `None` for one that went into the running turn.
    pub(super) fn goes_with(&mut self, row: Option<&RowId>, text: &str) {
        let pictures = &mut self.chat.pictures;
        if let Some(at) = pictures.iter().position(|(sent, _)| sent.is(row, text)) {
            let (_, lines) = pictures.remove(at);
            self.say(lines);
        }
        self.sent_after_all(row, text);
    }

    /// The message went although the person had asked for it back. It is not
    /// left in the box as well, unless they have changed it since.
    fn sent_after_all(&mut self, row: Option<&RowId>, text: &str) {
        let taken = &mut self.chat.taken_back;
        let taken = taken.take_if(|(taken, _)| taken.is(row, text));
        if let Some((taken, pictures)) = taken {
            if self.composer.text() == &*taken.text {
                self.composer.clear();
                self.beside.take_out(&pictures);
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
