//! One message to a saved chat, answered on the way out: `chat -m`, and a
//! message on standard input.
//!
//! The library's [`ChatSession`](crate::session::chat::ChatSession) asks,
//! saves and records. Here is what only the command knows: what is written
//! to which stream, and which error ends the program.

use super::arriving::Arriving;
use super::ChatResponse;
use crate::cli::chat_changes::ChatChanges;
use crate::cli::chat_records::ChatRecords;
use crate::cli::error::SENT_NOTHING;
use crate::cli::error::{CliError, CliErrorKind};
use crate::cli::output::{OutputMode, OutputWriter, ResponseMetadata};
use crate::cli::runtime::show_failed_requests;
use crate::cli::setup::said_of_stand_in;
use crate::cli::stopping::{answer_ends, CHAT_SAVES_WITHIN};
use crate::config::conversation::ConversationSettings;
use crate::conversation::Conversation;
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::memory::MemoryTold;
use crate::session::chat::{Submit, TryAgain, CLOSE_LIMIT};
use crate::session::open::OpenedChat;
use crate::session::row::{Answer, Question, Row, What};
use crate::session::rules::Refusal;
use crate::session::sessions::{OpenSession, Session, Sessions};
use crate::session::view::{EndedTurn, Retry, View, Without};
use acton_reactive::prelude::{ActorHandle, ActorHandleInterface as _};
use std::io::{Stdout, Write};
use std::sync::Arc;

/// The chat a message goes to.
pub(super) struct Chat<'a> {
    pub(super) ai: &'a ActonAI,
    pub(super) store: &'a ActorHandle,
    pub(super) opened: &'a OpenedChat,
    /// Built with the chat's own prompt and the project's instructions.
    pub(super) conversation: &'a Conversation,
    /// The files those instructions were read from.
    pub(super) sources: Vec<crate::audit::ContextSource>,
    pub(super) settings: ConversationSettings,
    pub(super) memory: Option<(ActorHandle, MemoryTold)>,
    pub(super) changes: Option<ChatChanges>,
    pub(super) records: Option<ChatRecords>,
}

impl Chat<'_> {
    /// Sends `asked`, writes the answer, and closes the chat.
    ///
    /// The answer is written once it is saved, and before the last of its
    /// record is, which can wait on a slow disk. A person at a terminal
    /// reads it as it arrives. A signal stops it, and what there is of it is
    /// saved.
    ///
    /// # Errors
    ///
    /// The turn's own error first. Then that its work could not be saved,
    /// or that the answer could not be written.
    pub(super) async fn answer(
        self,
        asked: Question,
        output: &OutputWriter,
    ) -> Result<(), CliError> {
        let session = self.open().await?;
        let is_read = output.mode() == OutputMode::Plain && OutputWriter::stdout_is_tty();
        let mut arriving = is_read.then(|| {
            let aside = || Box::new(std::io::stderr()) as Box<dyn Write + Send>;
            Arriving::on(std::io::stdout(), (!output.is_quiet()).then(aside))
        });
        let stopped = answer_ends();
        let ended = tokio::select! {
            biased;
            () = stopped.token.cancelled() => None,
            ended = ask(&session, asked, arriving.as_mut()) => Some(ended),
        };
        let Some(ended) = ended else {
            let left = session.cut_off(CHAT_SAVES_WITHIN).await;
            if let Some(arriving) = &mut arriving {
                arriving.end_line()?;
            }
            if output.mode() == OutputMode::Json {
                return Err(stopped.error());
            }
            if !output.is_quiet() {
                output.status(&stopped_as(&left, &self.opened.session.name))?;
            }
            return Ok(());
        };
        let written = match &ended {
            Ok((last, view)) => self.write(last, view, arriving, output),
            Err(_) => Ok(()),
        };
        if let Ok((last, view)) = &ended {
            // Nothing about the record fails the command.
            let said = match &self.records {
                Some(records) => about_the_record(records, last, view).await,
                None => None,
            };
            if let Some(said) = said.filter(|_| !output.is_quiet()) {
                let _ = output.status(&said);
            }
        }
        session.close(CLOSE_LIMIT).await;
        let (last, _) = ended?;
        if last.result.is_err() {
            show_failed_requests();
        }
        if !output.is_quiet() {
            for news in &last.news_of_stand_ins {
                let _ = output.status(&said_of_stand_in(news));
            }
            if last.result.as_ref().is_err_and(ActonAIError::sent_nothing) {
                let _ = output.status(SENT_NOTHING);
            }
        }
        // A failed turn ends the command with its own error.
        if let Err(error) = &last.result {
            return Err(error.clone().into());
        }
        written
    }

    async fn open(&self) -> Result<Session, CliError> {
        let rows = crate::cli::chat_session::rows(self.opened, self.store).await?;
        let sessions = Sessions::start(self.ai).await;
        let mut open = OpenSession::new(self.ai, self.conversation)
            .saved_as(self.opened, self.store)
            .with_rows(rows)
            .with_settings(self.settings.clone())
            .with_sources(self.sources.clone())
            // Nobody may see that the answer is about less than was sent.
            .needing_every_image();
        if let Some((memory, told)) = &self.memory {
            open = open.with_memory(memory, told.clone());
        }
        if let Some(changes) = &self.changes {
            open = open.keeping_files(changes.handle());
        }
        if let Some(records) = &self.records {
            open = open.with_records(records.handle());
        }
        let opened = open.ask(&sessions).await;
        opened.map_err(|error| CliError::request(error.to_string()))
    }

    /// Writes the answer. That it could not be saved comes before it: a
    /// script that reads an answer can count on the chat holding it.
    fn write(
        &self,
        last: &EndedTurn,
        view: &View,
        arriving: Option<Arriving<Stdout>>,
        output: &OutputWriter,
    ) -> Result<(), CliError> {
        let unsaved = view.unsaved.why.as_deref();
        let answer = answer_in(view, last).filter(|_| last.result.is_ok() && unsaved.is_none());
        let is_written = match (arriving, answer) {
            (Some(mut arriving), Some(answer)) => {
                arriving.end(answer)?;
                true
            }
            (Some(mut arriving), None) => {
                arriving.end_line()?;
                false
            }
            (None, _) => false,
        };
        match &last.result {
            Ok(response) => {
                if let Some(why) = unsaved {
                    return Err(not_saved(why));
                }
                let written = match output.mode() {
                    OutputMode::Json => output.write_json(&ChatResponse {
                        metadata: ResponseMetadata::from(response),
                        session: self.opened.session.name.clone(),
                        role: "assistant".to_string(),
                        text: response.text.clone(),
                        token_count: response.token_count,
                    }),
                    OutputMode::Plain if is_written => output.say_if_cut_off(response),
                    OutputMode::Plain => output.write_answer(response),
                };
                written.map_err(CliError::from)
            }
            // The turn's own error ends the command. That its work could
            // not be saved comes second to it.
            Err(_) => {
                if let Some(error) = unsaved {
                    tracing::warn!(%error, "the failed turn was not saved");
                }
                Ok(())
            }
        }
    }
}

/// Puts `asked` to the model, and waits until its answer is saved or can't
/// be. Meanwhile what there is of it is written to `arriving`.
///
/// A question whose turn failed stands in the chat with no answer. The same
/// one again is answered where it stands.
async fn ask(
    session: &Session,
    asked: Question,
    arriving: Option<&mut Arriving<Stdout>>,
) -> Result<(Arc<EndedTurn>, View), CliError> {
    let Some(chat) = session.running().await else {
        return Err(gone());
    };
    let before = session.view();
    let stands =
        before.retry() == Some(Retry::TryAgain) && last_question(&before.rows) == Some(&asked);
    if stands {
        chat.send(TryAgain).await;
    } else {
        let submitted = chat.ask(Submit::new(asked)).await;
        let submitted = submitted.map_err(|_| gone())?;
        if let Some(refused) = submitted.refused {
            return Err(not_taken(&refused));
        }
    }
    until_answered(session, arriving).await
}

/// Waits until the turn that was asked for in `session` has ended, and what
/// it did is saved or can't be. Meanwhile what there is of its answer is
/// written to `arriving`. No turn may have ended there before.
pub(in crate::cli) async fn until_answered(
    session: &Session,
    mut arriving: Option<&mut Arriving<Stdout>>,
) -> Result<(Arc<EndedTurn>, View), CliError> {
    let mut views = session.watch();
    let ended = |view: &View| {
        let kept = view.unsaved.rows.is_empty() || view.unsaved.why.is_some();
        view.last_turn.is_some() && view.turn.is_none() && kept
    };
    let view = loop {
        let view = views.borrow_and_update().clone();
        if ended(&view) {
            break view;
        }
        if let (Some(arriving), Some(turn)) = (&mut arriving, &view.turn) {
            arriving.show(turn)?;
        }
        views.changed().await.map_err(|_| gone())?;
    };
    let last = view.last_turn.clone().ok_or_else(gone)?;
    Ok((last, view))
}

fn last_question(rows: &[Row]) -> Option<&Question> {
    rows.iter().rev().find_map(|row| match &row.what {
        What::Question(asked) => Some(asked),
        _ => None,
    })
}

/// The answer that the turn `last` ended with.
pub(in crate::cli) fn answer_in<'a>(view: &'a View, last: &EndedTurn) -> Option<&'a Answer> {
    view.rows.iter().rev().find_map(|row| match &row.what {
        What::Answer(answer) if row.id == last.row => Some(&**answer),
        _ => None,
    })
}

/// What to say of a message that a signal stopped, in the session `name`
/// that was `left` like this.
fn stopped_as(left: &View, name: &str) -> String {
    if let Some(why) = &left.unsaved.why {
        return format!("Stopped. What there was of the answer was not saved: {why}");
    }
    let answer = left.last_turn.as_ref();
    match answer.and_then(|last| answer_in(left, last)) {
        Some(answer) if !answer.text.trim().is_empty() => {
            format!("Stopped. The answer so far is saved in session '{name}'.")
        }
        _ => "Stopped before there was an answer.".to_string(),
    }
}

/// What there is to tell the person of the turn's record: that it could not
/// be kept, or that older ones were removed for it. A record that was kept
/// says nothing.
async fn about_the_record(records: &ChatRecords, last: &EndedTurn, view: &View) -> Option<String> {
    let without = view.went_without.iter().find_map(|without| match without {
        Without::Record(why) => Some(why.to_string()),
        _ => None,
    });
    let ended = match (&last.record, without) {
        (_, Some(why)) => Err(why),
        (Some(Err(why)), None) => Err(why.to_string()),
        _ => records.kept(&last.turn).await,
    };
    ended.unwrap_or_else(|why| Some(format!("This turn's record was not kept: {why}")))
}

fn not_saved(why: &str) -> CliError {
    CliError {
        kind: CliErrorKind::Persistence(why.to_string()),
    }
}

pub(in crate::cli) fn not_taken(refused: &Refusal) -> CliError {
    CliError::request(match refused {
        Refusal::Empty => "there is no message to send".to_string(),
        Refusal::Image(why) => why.to_string(),
        _ => "the chat is closing".to_string(),
    })
}

fn gone() -> CliError {
    CliError::request("the chat closed before the message was answered")
}
