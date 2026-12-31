//! What the next question of an open chat is sent with.
//!
//! For whoever compares it with an earlier one, or shows it. It is read from
//! where the next question itself gets it, at the moment of asking: the
//! chat's own choices, the prompt, the instruction files as they are on disk
//! and the facts the chat was opened with.

use super::chat::{Chat, ChatSession};
use super::companions::Companions;
use super::view::View;
use crate::again::SentWith;
use crate::config::conversation::OpensOn;
use crate::conversation::Conversation;
use crate::instructions::InForce;
use acton_reactive::prelude::*;
use std::fmt;
use std::sync::Arc;

/// To the session: what would the next question be sent with?
///
/// The person is asked nothing. An instruction file that waits for their
/// answer is left out, and [`SentWith::waiting`] names it.
#[acton_message]
pub struct NextIsSentWith;

/// Reply to [`NextIsSentWith`].
#[acton_message]
pub struct NextSentWith {
    /// It, or why nobody can say.
    pub result: Result<SentWith, NotSaid>,
}

impl Request for NextIsSentWith {
    type Response = NextSentWith;
}

/// Why a chat can't say what its next question is sent with.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotSaid {
    /// Something runs or waits in the chat, or it closes. That may change
    /// what comes after it. An [errand](super::errand) at hand is no such
    /// thing: its front end can ask while it does it.
    Busy,
    /// The person has yet to choose who answers.
    NobodyToAsk,
    /// Somebody the chat asks did not answer.
    NoAnswer(Arc<str>),
}

impl fmt::Display for NotSaid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => f.write_str("the chat is busy; ask again when it is at rest"),
            Self::NobodyToAsk => f.write_str("no provider is chosen for the chat yet"),
            Self::NoAnswer(why) => write!(f, "the chat did not learn it: {why}"),
        }
    }
}

impl std::error::Error for NotSaid {}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.act_on::<NextIsSentWith>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let refused = refused(actor);
        let setup = actor.model.setup();
        let agent = actor.model.choices.runs_as();
        let as_agent = move |said| SentWith { agent, ..said };
        // Beside the mailbox: the instruction files are read for it.
        actor.handle().tracker().spawn(async move {
            let result = match refused {
                Some(why) => Err(why),
                None => next(&setup.conversation, &setup.companions)
                    .await
                    .map(as_agent),
            };
            asker.send(NextSentWith { result }).await;
        });
        Reply::ready()
    });
}

fn refused(actor: &Chat) -> Option<NotSaid> {
    let setup = actor.model.setup();
    let View { settings, .. } = &*setup.view.borrow();
    // A front end asks in the middle of its own errand, and nothing else
    // begins before that is over.
    let rules = &actor.model.rules;
    let may_say = rules.is_at_rest() || rules.is_on_an_errand();
    if !setup.stage.borrow().is_open() || !may_say || settings.choosing {
        return Some(NotSaid::Busy);
    }
    match settings.provider {
        OpensOn::AskFirst { .. } => Some(NotSaid::NobodyToAsk),
        // The model is about to be there again.
        OpensOn::ToAdd { .. } => Some(NotSaid::Busy),
        _ => None,
    }
}

async fn next(chat: &Conversation, companions: &Companions) -> Result<SentWith, NotSaid> {
    let given = companions.in_force().await.map_err(no_answer)?;
    let prompt = companions.prompt_with(given.as_ref());
    let sent = chat.sent_beside(prompt).await;
    let sent = sent.map_err(|error| no_answer(error.to_string()))?;
    let InForce {
        fragment, waiting, ..
    } = given.unwrap_or_default();
    let mut said = SentWith::new(sent.provider, sent.sampling, sent.max_tool_rounds);
    if let Some(system) = sent.system {
        said = said.with_system_of(system, &fragment, companions.facts());
    }
    said.waiting = waiting;
    Ok(said)
}

fn no_answer(why: String) -> NotSaid {
    NotSaid::NoAnswer(why.into())
}
