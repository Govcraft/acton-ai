//! What the person entered, on its way to the open chat.
//!
//! A message can name pictures, which take a moment to read, and nothing
//! may overtake it meanwhile: not the message after it, and not a command
//! such as `/clear`. This actor takes one thing after the other. The screen
//! goes on with the keys.

use std::sync::Arc;

use acton_reactive::prelude::*;

use super::super::agents_md::Said;
use super::super::pictures;
use super::super::skills::Skills;
use super::super::slash::{self, SlashAction};
use super::super::text::Line;
use super::{refused, room_for_output, word_about, AboutPictures, Arrived, LiveScreen, Refused};
use crate::input::Goes;
use crate::messages::Image;
use crate::session::chat::{Submit, Submitted};
use crate::session::errand::Errand;
use crate::session::row::{Question, RowId};
use crate::session::rules::Refusal;
use crate::session::sessions::Session;
use crate::shell;

/// The person entered this.
#[acton_message]
pub(super) struct Entered {
    pub(super) text: String,
    /// The copied pictures that go with it.
    pub(super) copied: Vec<Image>,
    /// The columns and rows there are for what a command prints.
    pub(super) room: (u16, u16),
}

#[acton_actor]
pub(super) struct Outbox {
    to: Option<Way>,
}

/// Between whom it goes.
#[derive(Clone, Debug)]
struct Way {
    chat: Session,
    screen: ActorHandle,
    /// Reads the pictures.
    files: ActorHandle,
    skills: Skills,
}

impl Outbox {
    pub(super) async fn start(
        runtime: &mut ActorRuntime,
        chat: Session,
        screen: &ActorHandle,
        files: &ActorHandle,
        skills: Skills,
    ) -> ActorHandle {
        let mut outbox = runtime.new_actor::<Self>();
        outbox.model.to = Some(Way {
            chat,
            screen: screen.clone(),
            files: files.clone(),
            skills,
        });
        outbox.mutate_on::<Entered>(|actor, ctx| {
            let entered = ctx.message().clone();
            let way = actor.model.to.clone();
            Reply::pending(async move {
                if let Some(way) = way {
                    way.send(entered).await;
                    way.screen.send(Arrived).await;
                }
            })
        });
        outbox.start().await
    }
}

impl Way {
    async fn send(&self, entered: Entered) {
        let Entered { text, copied, room } = entered;
        // What reaches this point was entered in the input box, by keys or
        // by a paste. Nothing the model or a tool wrote, and nothing read
        // back from a stored session, is ever looked at for a command to
        // run.
        let command = shell::command_in(&text);
        if command.is_some_and(str::is_empty) {
            let why = "  Type the command after the !, as in !git status.";
            return self.say_why(None, Line::dim(why), copied).await;
        }
        // One may have been added or changed since the last look.
        if text.trim_start().starts_with('/') {
            self.skills.look().await;
        }
        // A skill of the project is read by the person before the model.
        if let Some((shown, question)) = self.skills.waits(text.trim()) {
            let called = question.called.clone();
            let said = word_about(&self.screen, question).await;
            if let Some(note) = self.skills.answered(shown, said).await {
                let why = Line::dim(format!("  Not sent: {note}"));
                return self.say_why(None, why, copied).await;
            }
            if said != Said::Use {
                let why = Line::dim(format!("  Not sent, because {called} is not used."));
                return self.say_why(None, why, copied).await;
            }
        }
        let started = self.skills.started(text.trim());
        let is_message = started.is_some() || slash::parse(text.trim()) == SlashAction::NotSlash;
        if command.is_none() && !is_message {
            let errand = Errand::new(text.trim(), &self.screen);
            let row = errand.row().clone();
            let answer = match self.chat.running().await {
                Some(chat) => chat.ask(errand).await.ok(),
                None => None,
            };
            return self.heard(row, answer, copied).await;
        }
        let (mut said, mut about) = if command.is_some() {
            let asked = Question::new(text.as_str());
            (asked.with_images(copied.clone()), Vec::new())
        } else {
            pictures::prepared(Some(&self.files), text.trim(), &copied).await
        };
        if started.is_some() {
            let caution = self.skills.caution(text.trim());
            about.extend(caution.map(|caution| Line::dim(format!("  {caution}"))));
        }
        said.skill = started.map(Arc::new);
        // A command is for the shell, and the model cannot take it in.
        let goes = if command.is_some() {
            Goes::AfterTheTurn
        } else {
            Goes::AtTheNextPause
        };
        let words = said.text.clone();
        let submit = Submit::new(said)
            .going(goes)
            .printing_to(&self.screen, room);
        let row = submit.row().clone();
        if !about.is_empty() {
            let about = AboutPictures {
                row: row.clone(),
                text: words,
                lines: about,
            };
            self.screen.send(about).await;
        }
        let answer = match self.chat.running().await {
            Some(chat) => chat.ask(submit).await.ok(),
            None => None,
        };
        self.heard(row, answer, copied).await;
    }

    /// Says why the chat did not take it. It is among what was typed, one
    /// key away.
    async fn heard(&self, row: RowId, answer: Option<Submitted>, copied: Vec<Image>) {
        let why = match answer.map(|answer| answer.refused) {
            Some(None | Some(Refusal::Empty)) => return,
            Some(Some(Refusal::Image(why))) => why.to_string(),
            Some(Some(Refusal::GoingBack)) => "the chat is going back".to_string(),
            Some(Some(_)) => "the chat is closing".to_string(),
            None => "the chat did not answer".to_string(),
        };
        self.say_why(Some(row), refused(format!("Not sent: {why}.")), copied)
            .await;
    }

    /// The copied pictures go back beside the box: they are nowhere else.
    async fn say_why(&self, row: Option<RowId>, why: Line, copied: Vec<Image>) {
        let lines = vec![why];
        self.screen.send(Refused { row, lines, copied }).await;
    }
}

impl LiveScreen {
    /// Where a command's output is laid out for: the window as it is now.
    pub(super) fn entered(text: String, copied: Vec<Image>) -> Entered {
        let room = room_for_output();
        Entered { text, copied, room }
    }
}
