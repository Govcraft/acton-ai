//! The chats that are open in a runtime, each run by a
//! [`ChatSession`] of its own.
//!
//! ```rust,ignore
//! let sessions = Sessions::start(&ai).await;
//!
//! let opened = OpenChat::named("main").or_create().ask(&store).await?;
//! let conversation = opened.conversation(&ai).build().await;
//! let session = OpenSession::new(&ai, &conversation)
//!     .saved_as(&opened, &store)
//!     .with_rows(opened.rows(&store).await?)
//!     .with_commands(ShellOptions::new().dir(&workspace))
//!     .ask(&sessions)
//!     .await?;
//!
//! let mut view = session.watch();
//! if let Some(chat) = session.running().await {
//!     chat.ask(Submit::new(Question::new("What is in here?"))).await?;
//! }
//! while view.changed().await.is_ok() {
//!     draw(&view.borrow_and_update());
//! }
//! ```
//!
//! A second front end asks for the same chat with [`FindSession`] and gets
//! the session that runs.

use super::asked::{Attend, Presence};
use super::beside::{AtWork, Beside, ChatWorks};
use super::chat::{configure, Carried, ChatSession, Close, Opening, Setup, Stage, CLOSE_LIMIT};
use super::choices::ChatSettings;
use super::companions::Companions;
use super::ledger::{Ledger, Place};
use super::open::OpenedChat;
use super::row::{Row, RowId};
use super::turn::Saved;
use super::view::{StillOpen, View};
use super::when_done::{CloseWhenDone, HeldOpen, HoldOpen, StayOpen};
use crate::approval::desk::Guard;
use crate::audit::ContextSource;
use crate::config::conversation::{ConversationSettings, OpensOn};
use crate::config::tool::{Asker, StartedSettingsTool};
use crate::conversation::Conversation;
use crate::facade::ActonAI;
use crate::input::MessageQueue;
use crate::kept_files::KeepFilesOf;
use crate::memory::MemoryTold;
use crate::prompt::BackgroundTurn;
use crate::shell::{Shell, ShellOptions};
use crate::types::ConversationId;
use crate::worktrees::Fitted;
use acton_reactive::prelude::*;
use runtime::sync::watch;
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

/// How long a session gets to say that it has closed, over the time it may
/// take to do so.
const ANSWERING: Duration = Duration::from_secs(5);

/// How often a session is asked that does not answer. Each time may find it
/// starting again.
const TRIES: usize = 3;

/// Supervises the open chats of a runtime. See the
/// [module documentation](self).
#[acton_actor]
pub struct Sessions {
    started: usize,
    open: HashMap<ConversationId, Session>,
    /// The sessions that are being let go of, by their number. The same chat
    /// can be open again meanwhile, and closing again.
    leaving: HashMap<usize, BackgroundTurn>,
    /// Who waits until a session is gone, by its number.
    waiting: Vec<(usize, OutboundEnvelope)>,
    /// What each open chat holds, by its number, for when its actor cannot
    /// let go of it.
    held: HashMap<usize, Held>,
    /// The chats that work, which every open one listens to.
    at_work: tokio::sync::watch::Sender<AtWork>,
}

/// What there is to let go of when a chat's actor failed too often to be
/// started again.
#[derive(Debug)]
struct Held {
    setup: Arc<Setup>,
    /// Waits until that happens.
    _fails: BackgroundTurn,
}

/// A chat that is open.
///
/// It is the same chat for everybody who holds one. Dropping it closes
/// nothing: [`close`](Self::close) does.
#[derive(Clone, Debug)]
pub struct Session {
    /// Which of the sessions there were it is. A chat that is opened again
    /// has another.
    number: usize,
    conversation: ConversationId,
    name: Option<String>,
    chat: SupervisedChild,
    /// Who lets go of it once it has closed.
    sessions: ActorHandle,
    view: watch::Receiver<View>,
    stage: watch::Receiver<Stage>,
    /// Each [`Presence`] listens to it, which is how they are counted.
    people: tokio::sync::watch::Sender<()>,
    /// The same for each [`HeldOpen`].
    holders: tokio::sync::watch::Sender<()>,
    shell: Option<ActorHandle>,
    proposals: Option<ActorHandle>,
}

impl Session {
    /// The conversation. Of a saved chat it is the ID in the store, each
    /// time it is opened.
    #[must_use]
    pub const fn conversation(&self) -> &ConversationId {
        &self.conversation
    }

    /// The name it is saved under. `None` when it is not saved.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Where to send what the person does. Ask for it each time: the actor
    /// that runs the chat is another one after it had to start again, and
    /// this waits while it does. `None` once the chat is closed, from before
    /// anybody hears of it.
    pub async fn running(&self) -> Option<ActorHandle> {
        if !self.is_open() {
            return None;
        }
        let chat = self.chat.clone().wait_running().await.ok();
        // It may have closed meanwhile.
        chat.filter(|_| self.is_open())
    }

    fn is_open(&self) -> bool {
        self.stage.borrow().is_open()
    }

    /// The same without waiting. `None` also for the moment in which the
    /// chat's actor starts again.
    #[must_use]
    pub fn handle(&self) -> Option<ActorHandle> {
        self.chat.current().filter(|_| self.is_open())
    }

    /// The chat at this moment.
    #[must_use]
    pub fn view(&self) -> View {
        self.view.borrow().clone()
    }

    /// Says that a person is there who can answer what the chat asks, until
    /// the [`Presence`] is dropped. The questions are in the view:
    /// [`View::asked_calls`].
    ///
    /// They reach the chat from the moment this returns.
    pub async fn attend(&self) -> Presence {
        let presence = Presence::of(&self.people);
        if let Some(chat) = self.running().await {
            // An actor that starts again instead of answering counts the
            // people itself.
            if let Err(error) = chat.ask(Attend).await {
                tracing::debug!(%error, "a session did not answer that somebody is there");
            }
        }
        presence
    }

    /// Has the chat close by itself once its work is over, and stops
    /// nothing. Gives what keeps it open for now, which is
    /// [`View::still_open`] from here on, or `None` when it closes.
    ///
    /// For a chat the person leaves while it works. It stays open for as
    /// long as they are needed in it, and never closes over something the
    /// store did not take. See [`when_done`](super::when_done).
    pub async fn close_when_done(&self) -> Option<StillOpen> {
        match self.heard(CloseWhenDone).await {
            Some(answer) => answer.still_open,
            // It was not heard, so nothing says that it closes.
            None if self.is_open() => Some(self.view().still_open.unwrap_or(StillOpen::Works)),
            None => None,
        }
    }

    /// Takes [`close_when_done`](Self::close_when_done) back, for a person
    /// who returns. Gives whether the chat stays open.
    ///
    /// When it does not, it had begun to close, or [could not go
    /// on](Self::gave_up). This waits until that is over: the chat can be
    /// opened again from the store.
    pub async fn stay_open(&self) -> bool {
        if let Some(answer) = self.heard(StayOpen).await {
            if answer.stays {
                return true;
            }
        } else if self.is_open() {
            // It could not go on, or does not answer.
            self.let_go_if_failed(CLOSE_LIMIT).await;
            return false;
        }
        self.left(CLOSE_LIMIT).await;
        false
    }

    /// Keeps a chat open that is told to [close when it is
    /// done](Self::close_when_done), until what this gives is dropped. For
    /// work on the chat that its session does not know of. `None` when the
    /// chat closes already.
    ///
    /// It is no hindrance to [`close`](Self::close).
    pub async fn hold_open(&self) -> Option<HeldOpen> {
        let held = HeldOpen::of(&self.holders);
        let answer = self.heard(HoldOpen).await?;
        answer.stays.then_some(held)
    }

    /// What the chat's actor answers, also when it has to start again before
    /// it does. `None` when the chat has closed, and when it is still open
    /// and did not answer any of [`TRIES`].
    async fn heard<M: Request + Clone>(&self, message: M) -> Option<M::Response> {
        for _ in 0..TRIES {
            let mut chat = self.chat.clone();
            let next = chat.status().generation().next();
            match self.running().await?.ask(message.clone()).await {
                Ok(answer) => return Some(answer),
                Err(error) => tracing::debug!(%error, "a session is asked once more"),
            }
            let mut stage = self.stage.clone();
            let changes = async {
                tokio::select! {
                    _ = chat.wait_generation(next) => {}
                    _ = stage.wait_for(|stage| !stage.is_open()) => {}
                }
            };
            // It may also have been too busy to answer in time.
            let _ = runtime::time::timeout(ANSWERING, changes).await;
        }
        tracing::warn!("a session does not answer");
        None
    }

    /// Waits until the chat is over. Gives `true` when it cannot go on: its
    /// actor failed too often, and nobody starts it again. Gives `false` when
    /// it was closed, or the runtime stops.
    ///
    /// For whoever shows a chat that nobody is in. What it says of its work
    /// stays as it was when it failed, so the view alone does not tell.
    ///
    /// Such a chat holds on to its place in the store until somebody
    /// [closes](Self::close) it. Until then, whoever opens it again gets this
    /// session, which answers nothing.
    pub async fn gave_up(&self) -> bool {
        self.has_ended().await && self.is_open()
    }

    /// Waits until the chat's actor has ended for good. Gives `false` when
    /// the sessions stop before that.
    async fn has_ended(&self) -> bool {
        let mut chat = self.chat.clone();
        let ended = chat.wait_for(|status| status.state().is_terminal()).await;
        ended.is_ok_and(|status| failed_for_good(&status))
    }

    /// Closes the chat: stops what runs, saves what is not saved, and lets go
    /// of it, within `limit`. Gives the chat as it was left, in which
    /// [`View::unsaved`] names what the store does not have.
    ///
    /// One that [could not go on](Self::gave_up) is let go of as it is, and
    /// can be opened again.
    ///
    /// Anybody who holds the session can do this, and any number of them at
    /// the same time.
    pub async fn close(&self, limit: Duration) -> View {
        self.closed_by(Close::within(limit), limit).await
    }

    /// The same as [`close`](Self::close), for a program that has to end
    /// though the person did not leave the chat: its terminal was closed, or
    /// the system stops it. The answer the model was writing is kept as far
    /// as it got, as [`Ending::CutOff`](super::note::Ending::CutOff).
    pub async fn cut_off(&self, limit: Duration) -> View {
        let close = Close::within(limit).as_the_program_ends();
        self.closed_by(close, limit).await
    }

    /// Waits until the chat has closed, for somebody who leaves that to
    /// another. Gives it as it was left.
    pub async fn closed(&self) -> View {
        let mut stage = self.stage.clone();
        // An error means that nothing is left of the sessions.
        if stage.wait_for(|stage| *stage == Stage::Left).await.is_ok() {
            self.gone().await;
        }
        self.view()
    }

    async fn closed_by(&self, close: Close, limit: Duration) -> View {
        let gone = self.left(limit);
        let Some(chat) = self.running().await else {
            if self.is_open() {
                self.let_go_if_failed(limit).await;
            } else {
                // Somebody else closes it, or has.
                gone.await;
            }
            return self.view();
        };
        let closed = async {
            match chat.ask_with_timeout(close, limit + ANSWERING).await {
                Ok(closed) => Some(closed.view),
                Err(error) => {
                    tracing::debug!(%error, "a session had closed already");
                    None
                }
            }
        };
        // Somebody else may have closed it a moment before, and then nobody
        // answers. Whoever asked in time is answered before the chat is gone,
        // so that is what to wait for.
        tokio::pin!(gone);
        tokio::select! {
            biased;
            Some(view) = closed => {
                gone.await;
                view
            }
            () = &mut gone => self.view(),
        }
    }

    /// Has the sessions let go of a chat whose actor failed too often, and
    /// waits until they have. Does nothing to any other.
    async fn let_go_if_failed(&self, limit: Duration) {
        let failed = Failed {
            conversation: self.conversation.clone(),
            number: self.number,
        };
        let gone = self
            .sessions
            .ask_with_timeout(failed, limit + ANSWERING)
            .await;
        if let Err(error) = gone {
            tracing::warn!(%error, "a chat that could not go on was not let go of");
        }
    }

    /// Waits until the chat has closed, which it does within `limit`.
    ///
    /// Its actors have stopped by then too. A program that ends its runtime
    /// earlier would close the mailbox that hears of it.
    async fn left(&self, limit: Duration) {
        let mut stage = self.stage.clone();
        let left = stage.wait_for(|stage| *stage == Stage::Left);
        match runtime::time::timeout(limit + ANSWERING, left).await {
            Ok(_) => self.gone().await,
            Err(_) => tracing::debug!("a session did not say that it has closed"),
        }
    }

    /// Waits until nothing is left of the session, which has closed.
    async fn gone(&self) {
        let number = self.number;
        let gone = self
            .sessions
            .ask_with_timeout(WhenGone { number }, ANSWERING);
        if let Err(error) = gone.await {
            tracing::debug!(%error, "a session that closed was not seen to go");
        }
    }

    /// The chat at this moment and each time it changes. A reader that is
    /// slower than the chat misses steps between, and never the last.
    #[must_use]
    pub fn watch(&self) -> watch::Receiver<View> {
        self.view.clone()
    }
}

/// Opens a chat as a session.
///
/// The chat was found, claimed and read by
/// [`OpenChat`](super::open::OpenChat), and its
/// [`Conversation`] was built by whoever knows its system prompt and tools.
/// From here on both belong to the session: nobody else sends to that
/// conversation.
#[derive(Clone, Debug)]
pub struct OpenSession {
    ai: ActonAI,
    conversation: Conversation,
    rows: Arc<[Row]>,
    queue: MessageQueue<RowId>,
    saved: Option<(OpenedChat, ActorHandle)>,
    commands: Option<ShellOptions>,
    companions: Companions,
    settings_tool: Option<StartedSettingsTool>,
    settings: Option<ConversationSettings>,
    opening: Opening,
    every_image: bool,
}

impl OpenSession {
    /// A chat that is not saved, with nothing in it to draw, whose person
    /// can run no commands.
    #[must_use]
    pub fn new(ai: &ActonAI, conversation: &Conversation) -> Self {
        Self {
            ai: ai.clone(),
            conversation: conversation.clone(),
            rows: Arc::default(),
            queue: MessageQueue::default(),
            saved: None,
            commands: None,
            companions: Companions::default(),
            settings_tool: None,
            settings: None,
            opening: Opening::default(),
            every_image: false,
        }
    }

    /// Saves the chat in `store`, where it was opened. The session lets go
    /// of the store's claim when it closes.
    #[must_use]
    pub fn saved_as(mut self, opened: &OpenedChat, store: &ActorHandle) -> Self {
        self.saved = Some((opened.clone(), store.clone()));
        self
    }

    /// What was said before, to draw: everything the store holds of the
    /// chat, as [`OpenedChat::rows`] gives it. The notes of later turns
    /// count on from its questions, so a chat that is saved needs it.
    #[must_use]
    pub fn with_rows(mut self, rows: Arc<[Row]>) -> Self {
        self.rows = rows;
        self
    }

    /// Messages that wait from before, as when a chat goes on behind another
    /// runtime. They go with [`Resume`](super::chat::Resume). Before that,
    /// send each [errand](super::errand::Errand::from_queue) among them, or
    /// it is passed over: nobody is there to do it.
    #[must_use]
    pub fn with_queue(mut self, queue: MessageQueue<RowId>) -> Self {
        self.queue = queue;
        self
    }

    /// Lets the person run commands of their own, with
    /// [`MARK`](crate::shell::MARK) before them. They run as the person,
    /// outside the sandbox and without approval, so this is only for a front
    /// end where a person types.
    #[must_use]
    pub fn with_commands(mut self, options: ShellOptions) -> Self {
        self.commands = Some(options);
        self
    }

    /// Has `kept`, a [`KeptFiles`](crate::kept_files::KeptFiles), keep the
    /// files that each turn changes as they were, so that the person can go
    /// back. The session lets go of them when it closes.
    ///
    /// They are kept under the conversation's ID. Where they cannot be kept,
    /// the chat goes on without, and the log says so. To know it beforehand, ask [`KeepFilesOf`] yourself: asking twice is safe.
    #[must_use]
    pub fn keeping_files(mut self, kept: &ActorHandle) -> Self {
        self.companions.files = Some(kept.clone());
        self
    }

    /// Gives the model what `files`, an
    /// [`InstructionFiles`](crate::instructions::InstructionFiles), has in
    /// force, looked at again for each question. The front end shows the
    /// files and answers about them, as that actor describes. While somebody
    /// [attends](Session::attend), a question waits for those answers: see
    /// [`View::asked_files`].
    ///
    /// The session writes the system prompt from here on: the one the
    /// conversation was built with, then the instructions. Build it with
    /// your own text alone.
    ///
    /// Give it the `SupervisedChild` when a supervisor of yours starts the
    /// actor. The session then goes on with the one that runs after a
    /// restart, also with a question that is waiting for the person.
    #[must_use]
    pub fn with_instructions(mut self, files: impl Into<Asker>) -> Self {
        self.companions.instructions = Some(files.into());
        self
    }

    /// Fails a turn when the provider refuses an image, as is right where
    /// nobody sees that the model answered about one it was not shown.
    /// Without this the turn [goes on without
    /// it](crate::conversation::TurnOptions::leave_out_refused_images).
    #[must_use]
    pub const fn needing_every_image(mut self) -> Self {
        self.every_image = true;
        self
    }

    /// Names the files that the prompt the conversation was built with was
    /// made from, when its front end read them itself. The audit trail and
    /// the record of each turn name them.
    #[must_use]
    pub fn with_sources(mut self, sources: Vec<ContextSource>) -> Self {
        self.companions.sources = sources;
        self
    }

    /// Tells the model of the project's facts, and before each question of
    /// what others changed since. `memory` is the chat's
    /// [`ProjectMemory`](crate::memory::ProjectMemory), and `told` what it
    /// answered to [`WhatWasTold`](crate::memory::WhatWasTold). News is a
    /// row of its own, [`What::MemoryChanged`](super::row::What::MemoryChanged).
    ///
    /// The facts follow the prompt the conversation was built with, and the
    /// instructions. For a chat that goes on, build the conversation with
    /// the history that [`MemoryTold::resume`] gives.
    ///
    /// A question about a tool call that forgets or corrects a fact shows
    /// what the fact says.
    #[must_use]
    pub fn with_memory(mut self, memory: &ActorHandle, told: MemoryTold) -> Self {
        self.companions.memory = Some((memory.clone(), Arc::new(told)));
        self
    }

    /// Has the chat's model hear when its copy of the files has another
    /// version of its change than the one it knows.
    #[must_use]
    pub(crate) fn with_versions(
        mut self,
        fitted: tokio::sync::watch::Receiver<Option<Fitted>>,
    ) -> Self {
        self.companions.fitted = Some(fitted);
        self
    }

    /// Has the chat's model hear from `work`, a
    /// [`ProjectWork`](crate::projects::work::ProjectWork), what became of
    /// the tasks, and `work` when the person writes.
    #[must_use]
    pub(crate) fn with_reports(mut self, work: &ActorHandle) -> Self {
        self.companions.reports = Some(work.clone());
        self
    }

    /// Has `records`, a [`TurnRecords`](crate::record::TurnRecords), record
    /// each turn. Ask it first to
    /// [keep](crate::record::KeepConversation) the conversation, which says
    /// where its tools work and who hears of each record.
    ///
    /// The session begins and ends the records, and lets go of the
    /// conversation when it closes. Its last record is written before
    /// anybody else can open the chat, unless closing takes too long.
    #[must_use]
    pub fn with_records(mut self, records: &ActorHandle) -> Self {
        self.companions.records = Some(records.clone());
        self
    }

    /// Lets the model look up and propose settings with `tool`, which was
    /// installed in the conversation. Start it with
    /// [`Asker::of_the_chat`](crate::config::tool::Asker::of_the_chat):
    /// proposals are then in [`View::asked_settings`], for whoever is there
    /// to answer.
    ///
    /// The tool is the chat's own from here on, and stops with it.
    #[must_use]
    pub fn with_settings_tool(mut self, tool: &StartedSettingsTool) -> Self {
        self.settings_tool = Some(tool.clone());
        self
    }

    /// Sends the chat with these settings. Without this they are what is
    /// saved with it, [`OpenedChat::settings`]. Lay what your front end was
    /// asked for over those, with
    /// [`asked_for`](ConversationSettings::asked_for).
    ///
    /// From here on they decide about the provider and the sampling. What
    /// the builder of the conversation was given for them does not count.
    #[must_use]
    pub fn with_settings(mut self, settings: ConversationSettings) -> Self {
        self.settings = Some(settings);
        self
    }

    /// Has `provider` answer while the chat has no provider of its own, or
    /// that one is gone. Without this it is the configuration's default. The
    /// chat keeps what answers its first question.
    ///
    /// It is for a front end that starts new chats on, say, the model that
    /// was picked last.
    #[must_use]
    pub fn standing_in(mut self, provider: impl Into<String>) -> Self {
        self.opening.standing_in = Some(provider.into());
        self
    }

    /// Every model the front end uses is among the runtime's providers, so
    /// one that is not was taken out. Without this the session
    /// [adds](OpensOn::ToAdd) a further model again when its provider is
    /// there.
    #[must_use]
    pub fn with_every_model_listed(mut self) -> Self {
        self.opening.every_model_listed = true;
        self
    }

    /// Opens it under `sessions`. A conversation that has a session already
    /// keeps that one, and this gives it back.
    ///
    /// # Errors
    ///
    /// When the chat is saved under another ID than the conversation has,
    /// when the runtime has no provider of the name that was asked for,
    /// when `sessions` does not answer, or when the session did not start.
    pub async fn ask(self, sessions: &ActorHandle) -> Result<Session, SessionError> {
        let conversation = self.conversation.id().clone();
        if let Some((opened, _)) = &self.saved {
            let saved = &opened.session.conversation_id;
            if *saved != conversation {
                return Err(SessionError::AnotherConversation {
                    saved: Box::new(saved.clone()),
                    given: Box::new(conversation),
                });
            }
        }
        let kept = self
            .saved
            .as_ref()
            .map(|(opened, _)| opened.settings.clone())
            .unwrap_or_default();
        let opened = self.saved.as_ref().map(|(opened, _)| opened);
        let written = opened.and_then(|opened| opened.stored_settings().written());
        let settings = self.settings.unwrap_or(kept);
        let stands_in = self.opening.standing_in.as_ref();
        if let Some(name) = stands_in.filter(|name| !self.ai.has_provider(name)) {
            let name = name.clone();
            return Err(SessionError::NoProvider { name });
        }
        let opening = Opening {
            began_empty: self.conversation.history().is_empty(),
            ..self.opening
        };
        let provider = settings.opens_on(&opening.finds(&self.ai.providers(), opening.began_empty));
        if let OpensOn::Chosen(name) = &provider {
            if !self.ai.has_provider(name) {
                let name = name.clone();
                return Err(SessionError::NoProvider { name });
            }
        }
        let found = sessions
            .ask(FindSession::of(conversation.clone()))
            .await
            .map_err(SessionError::no_answer)?;
        if let Some(session) = found.session {
            stop(self.settings_tool.map(|tool| tool.proposals().clone())).await;
            return Ok(session);
        }
        let mut runtime = self.ai.runtime().clone();
        let shell = match self.commands {
            Some(options) => Some(Shell::start(&mut runtime, options).await),
            None => None,
        };
        let (saved, place) = match self.saved {
            Some((opened, store)) => (
                opened.saved(),
                Some(Place {
                    store,
                    session: opened.session.name,
                    conversation: opened.session.conversation_id,
                    secrets: self.ai.secret_source(),
                }),
            ),
            None => (Saved::all_of(&self.conversation.history()), None),
        };
        let mut companions = self.companions;
        if let Some(kept) = companions.files.take() {
            companions.files = keep_files(kept, conversation).await;
        }
        companions.skills = self.ai.skills_from_folders();
        companions.prompt = self.conversation.system_prompt().unwrap_or_default();
        // A chat that went back is held to what it was held to before.
        let guard = match self.ai.approvals() {
            Some(desk) => desk.held_to(self.conversation.id()).await,
            None => Guard::Nothing,
        };
        let carried = watch::Sender::new(Carried::new(Ledger::new(saved, &self.rows), written));
        let setup = Setup {
            ai: self.ai,
            conversation: self.conversation,
            shell,
            place,
            opening,
            companions,
            every_image: self.every_image,
            proposals: self.settings_tool.map(|tool| tool.proposals().clone()),
            people: tokio::sync::watch::Sender::new(()),
            holders: tokio::sync::watch::Sender::new(()),
            sessions: sessions.clone(),
            carried,
            stage: watch::Sender::new(Stage::Open),
            view: watch::Sender::new(View {
                rows: self.rows,
                queue: self.queue,
                settings: ChatSettings::of(settings, provider),
                guard,
                ..View::default()
            }),
        };
        let started = sessions
            .ask(StartSession(Arc::new(setup)))
            .await
            .map_err(SessionError::no_answer)?;
        let mut session = started.session.map_err(SessionError::not_started)?;
        session
            .chat
            .wait_running()
            .await
            .map_err(SessionError::not_started)?;
        Ok(session)
    }
}

/// Has the files of a conversation kept, if they can be.
async fn keep_files(kept: ActorHandle, conversation: ConversationId) -> Option<ActorHandle> {
    let asked = kept.ask(KeepFilesOf::new(conversation)).await;
    let failed = match asked.map(|opened| opened.result) {
        Ok(Ok(())) => return Some(kept),
        Ok(Err(error)) => error.to_string(),
        Err(error) => error.to_string(),
    };
    tracing::warn!(error = %failed, "files this chat changes are not kept");
    None
}

/// Why a session was not opened.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionError {
    /// The [`Sessions`] did not answer, as when the runtime has stopped.
    NoAnswer {
        /// Why.
        why: String,
    },
    /// The conversation is not the one that is saved. Build it with
    /// [`OpenedChat::conversation`].
    AnotherConversation {
        /// The one that is saved.
        saved: Box<ConversationId>,
        /// The one that was given.
        given: Box<ConversationId>,
    },
    /// The runtime has no provider of the name the front end asked for.
    NoProvider {
        /// The name.
        name: String,
    },
    /// The session did not start.
    NotStarted {
        /// Why.
        why: String,
    },
}

impl SessionError {
    fn no_answer(why: impl std::fmt::Display) -> Self {
        Self::NoAnswer {
            why: why.to_string(),
        }
    }

    fn not_started(why: impl std::fmt::Display) -> Self {
        Self::NotStarted {
            why: why.to_string(),
        }
    }
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAnswer { why } => write!(f, "the open sessions did not answer: {why}"),
            Self::AnotherConversation { saved, given } => write!(
                f,
                "the chat is saved as {saved}, and the conversation given for it is {given}"
            ),
            Self::NoProvider { name } => write!(f, "no provider is named '{name}'"),
            Self::NotStarted { why } => write!(f, "the session did not start: {why}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// To the [`Sessions`]: is this chat open in this runtime?
#[acton_message]
pub struct FindSession {
    which: Which,
}

#[derive(Clone, Debug)]
enum Which {
    Named(String),
    Of(ConversationId),
}

impl FindSession {
    /// The chat that is saved under this name.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            which: Which::Named(name.into()),
        }
    }

    /// The chat of this conversation.
    #[must_use]
    pub const fn of(conversation: ConversationId) -> Self {
        Self {
            which: Which::Of(conversation),
        }
    }
}

/// Reply to [`FindSession`].
#[acton_message]
pub struct SessionFound {
    /// The session that runs, if one does.
    pub session: Option<Session>,
}

impl Request for FindSession {
    type Response = SessionFound;
}

/// Broadcast: a chat was opened.
#[acton_message]
pub struct SessionOpened {
    /// The conversation.
    pub conversation: ConversationId,
    /// The name it is saved under.
    pub name: Option<String>,
}

#[acton_message]
struct StartSession(Arc<Setup>);

#[acton_message]
struct SessionStarted {
    session: Result<Session, Arc<str>>,
}

impl Request for StartSession {
    type Response = SessionStarted;
}

/// From a session: it has closed.
#[acton_message]
pub(super) struct SessionOver {
    pub(super) conversation: ConversationId,
    /// Which of its sessions.
    pub(super) number: usize,
}

/// The actor of a closed session has stopped, and so has its shell.
#[acton_message]
struct Left {
    number: usize,
}

/// To the [`Sessions`]: say when nothing is left of this session.
#[acton_message]
struct WhenGone {
    number: usize,
}

/// To the [`Sessions`]: let go of this session if its actor failed too often
/// to do that itself, and say when nothing is left of it.
#[acton_message]
struct Failed {
    conversation: ConversationId,
    /// Which of its sessions.
    number: usize,
}

impl Request for Failed {
    type Response = Gone;
}

/// Reply to [`WhenGone`] and [`Failed`].
#[acton_message]
struct Gone;

impl Request for WhenGone {
    type Response = Gone;
}

impl Sessions {
    fn is_gone(&self, number: usize) -> bool {
        let mut open = self.open.values();
        !self.leaving.contains_key(&number) && !open.any(|session| session.number == number)
    }

    /// Notes whether a chat works, for all the others.
    fn works(&self, chat: &ConversationId, works: bool) {
        self.at_work.send_if_modified(|at_work| {
            if at_work.contains(chat) == works {
                return false;
            }
            let others = at_work.iter().filter(|other| *other != chat);
            *at_work = others.chain(works.then_some(chat)).cloned().collect();
            true
        });
    }

    /// Starts it, with no chat open. It stops with the runtime, and every
    /// session with it: [close](Session::close) them first, or what is
    /// not saved is lost.
    pub async fn start(ai: &ActonAI) -> ActorHandle {
        let mut runtime = ai.runtime().clone();
        let mut sessions = runtime.new_supervisor::<Self>(SupervisionStrategy::OneForOne);

        sessions.mutate_on::<FindSession>(|actor, ctx| {
            let session = match &ctx.message().which {
                Which::Of(conversation) => actor.model.open.get(conversation),
                Which::Named(name) => {
                    let mut open = actor.model.open.values();
                    open.find(|session| session.name() == Some(name))
                }
            }
            .cloned();
            let asker = ctx.reply_envelope();
            Reply::pending(async move { asker.send(SessionFound { session }).await })
        });
        sessions.mutate_on::<StartSession>(|actor, ctx| {
            let StartSession(setup) = ctx.message().clone();
            let conversation = setup.conversation.id().clone();
            let asker = ctx.reply_envelope();
            if let Some(session) = actor.model.open.get(&conversation).cloned() {
                // Somebody else opened it a moment before.
                let (shell, proposals) = (setup.shell.clone(), setup.proposals.clone());
                return Reply::pending(async move {
                    asker
                        .send(SessionStarted {
                            session: Ok(session),
                        })
                        .await;
                    stop(shell).await;
                    stop(proposals).await;
                });
            }
            let name = setup.place.as_ref().map(|place| place.session.clone());
            let (view, shell) = (setup.view.subscribe(), setup.shell.clone());
            let stage = setup.stage.subscribe();
            let (people, holders) = (setup.people.clone(), setup.holders.clone());
            let (proposals, held) = (setup.proposals.clone(), Arc::clone(&setup));
            actor.model.started += 1;
            let number = actor.model.started;
            let at_work = actor.model.at_work.subscribe();
            let config = ActorConfig::for_supervised_child(
                format!("chat-{number}"),
                actor.handle().clone(),
                Some(actor.broker().clone()),
            );
            let chat = config
                .map_err(|error| error.to_string())
                .and_then(|config| {
                    actor
                        .supervise_deferred::<ChatSession, _>(config, move |chat| {
                            configure(chat, &setup, number);
                            chat.model.beside = Beside::of(at_work.clone());
                        })
                        .map_err(|error| error.to_string())
                });
            let chat = match chat {
                Ok(chat) => chat,
                Err(why) => {
                    let session = Err(Arc::from(why));
                    return Reply::pending(async move {
                        asker.send(SessionStarted { session }).await;
                        stop(shell).await;
                        stop(proposals).await;
                    });
                }
            };
            let session = Session {
                number,
                conversation: conversation.clone(),
                name: name.clone(),
                chat,
                sessions: actor.handle().clone(),
                view,
                stage,
                people,
                holders,
                shell,
                proposals,
            };
            let given_up = given_up(session.clone());
            let held = Held {
                setup: held,
                _fails: BackgroundTurn::start(actor.handle(), given_up),
            };
            actor.model.held.insert(number, held);
            actor
                .model
                .open
                .insert(conversation.clone(), session.clone());
            let broker = actor.broker().clone();
            Reply::pending(async move {
                asker
                    .send(SessionStarted {
                        session: Ok(session),
                    })
                    .await;
                broker.broadcast(SessionOpened { conversation, name }).await;
            })
        });
        sessions.mutate_on_sync::<SessionOver>(|actor, ctx| {
            let SessionOver {
                conversation,
                number,
            } = ctx.message();
            leave(actor, conversation, *number, async {});
        });
        sessions.mutate_on::<Failed>(|actor, ctx| {
            let Failed {
                conversation,
                number,
            } = ctx.message();
            let (number, asker) = (*number, ctx.reply_envelope());
            let open = actor.model.open.get(conversation);
            let ended = open.is_some_and(|session| {
                session.number == number
                    && session.is_open()
                    && failed_for_good(&session.chat.status())
            });
            if let Some(held) = actor.model.held.get(&number).filter(|_| ended) {
                let setup = Arc::clone(&held.setup);
                // Whoever asks from here on is not given it any more.
                setup.stage.send_replace(Stage::Leaving);
                let broker = actor.broker().clone();
                let lets_go = async move { setup.let_go_of_failed(&broker).await };
                leave(actor, conversation, number, lets_go);
            }
            if actor.model.leaving.contains_key(&number) {
                actor.model.waiting.push((number, asker));
                return Reply::ready();
            }
            Reply::pending(async move { asker.send(Gone).await })
        });
        sessions.mutate_on_sync::<ChatWorks>(|actor, ctx| {
            let told = ctx.message();
            let open = actor.model.open.get(&told.conversation);
            // One that has closed says nothing about the chat any more.
            if open.is_some_and(|session| session.number == told.number) {
                actor.model.works(&told.conversation, told.works);
            }
        });
        sessions.mutate_on::<Left>(|actor, ctx| {
            let number = ctx.message().number;
            actor.model.leaving.remove(&number);
            let waiting = actor.model.waiting.extract_if(.., |(of, _)| *of == number);
            let waiting: Vec<_> = waiting.map(|(_, asker)| asker).collect();
            Reply::pending(async move {
                for asker in waiting {
                    asker.send(Gone).await;
                }
            })
        });
        sessions.mutate_on::<WhenGone>(|actor, ctx| {
            let number = ctx.message().number;
            let asker = ctx.reply_envelope();
            if actor.model.is_gone(number) {
                return Reply::pending(async move { asker.send(Gone).await });
            }
            actor.model.waiting.push((number, asker));
            Reply::ready()
        });
        sessions.start().await.into()
    }
}

/// Takes a session that is over out of the open ones, and lets go of what is
/// left of it, once `first` is done.
fn leave(
    actor: &mut ManagedActor<Started, Sessions, Supervising>,
    conversation: &ConversationId,
    number: usize,
    first: impl Future<Output = ()> + Send + 'static,
) {
    let open = actor.model.open.get(conversation);
    if !open.is_some_and(|session| session.number == number) {
        return;
    }
    let Some(session) = actor.model.open.remove(conversation) else {
        return;
    };
    actor.model.works(conversation, false);
    actor.model.held.remove(&number);
    // Letting go of a child waits for this actor's mailbox, so it is done
    // beside it.
    let me = actor.handle().clone();
    let leaving = async move {
        first.await;
        if let Err(error) = me.unsupervise(session.chat.ern()).await {
            tracing::warn!(%error, "a session that closed was gone already");
        }
        stop(session.shell).await;
        stop(session.proposals).await;
        Left { number }
    };
    let leaving = BackgroundTurn::start(actor.handle(), leaving);
    actor.model.leaving.insert(number, leaving);
}

/// Whether a chat's actor is not started again because of itself. One that
/// was to start again when the sessions stopped has ended as well, but it did
/// not fail.
fn failed_for_good(chat: &SupervisionStatus) -> bool {
    let sessions_stopped = matches!(
        chat.failure(),
        Some(SupervisionError::SupervisorStopped { .. })
    );
    chat.state().is_terminal() && !sessions_stopped
}

/// Waits until the session's actor has failed too often to be started again,
/// and says for it that the chat does not work any more.
async fn given_up(session: Session) -> ChatWorks {
    if !session.has_ended().await {
        // The sessions stop, and this with them.
        std::future::pending::<()>().await;
    }
    ChatWorks {
        conversation: session.conversation,
        number: session.number,
        works: false,
    }
}

/// Stops an actor that is one session's own.
async fn stop(its: Option<ActorHandle>) {
    if let Some(its) = its {
        if let Err(error) = its.stop().await {
            tracing::warn!(%error, "an actor of a closed session did not stop");
        }
    }
}
