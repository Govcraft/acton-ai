//! The chat with its input box kept at the bottom of the terminal.
//!
//! One actor, the screen, owns the terminal and everything shown on it. The
//! keyboard, the model's stream, the tools, the approval desk and a clock
//! all reach it as messages, so nothing is drawn by two writers and a key
//! pressed while the model is answering is handled between two tokens like
//! any other event. What each message changes is decided by the plain
//! [`Screen`](super::screen::Screen) the actor holds; the handlers here
//! only pass the message in and carry out what it asks for.
//!
//! The chat itself is the library's [`ChatSession`]. What it shows of the
//! chat reaches the screen by way of [`telling`], and what the person enters
//! goes to it by way of [`outbox`]. The loop here only does the commands of
//! the chat's own, such as `/case`, when the session says it is their turn.
//!
//! [`ChatSession`]: crate::session::chat::ChatSession

mod outbox;
mod project;
mod telling;

use std::collections::{HashMap, VecDeque};
use std::io::{Stdout, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use acton_reactive::prelude::*;
use crossterm::event::{Event, KeyModifiers};
use tokio::sync::{mpsc, watch};

use crate::again::{
    AgainErrorKind, CasesFile, PlanTurn, RunPlan, RunsAgain, RunsConfig, RunsFinished, RunsStarted,
    SentWith, StartRuns, StopRuns, MOST_RUNS, USUAL_RUNS,
};
use crate::approval::desk::Guard;
use crate::approval::make_safe;
use crate::attention::{
    Attention, Happened, Happening, Notice, Presence, Standing, StandingChanged, WorkEnd,
};
use crate::case::suggest::SuggestionErrorKind;
use crate::case::{
    size, CaseError, CaseErrorKind, Cases, CasesConfig, CasesError, CasesErrorKind, EarlierCalls,
    Expect, KeepCheck, KeepWritten, Proposal, ProposeCheck, SkipCheck,
};
use crate::cli::chat_records::ChatRecords;
use crate::cli::commands::eval::case::{notes, replaced, told_besides};
use crate::cli::error::{CliError, SENT_NOTHING};
use crate::cli::stopping::chat_is_ended;
use crate::cli::turn_shelf;
use crate::conversation::{Conversation, DEFAULT_SYSTEM_PROMPT};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::input::{SavedUnsent, Unsent};
use crate::memory::{
    note,
    note::{BrokeOff, Noted},
};
use crate::mention::{
    FilesFound, FindFiles, Looking, PasteRead, ProjectFiles, ReadPaste, StopFinding,
};
use crate::messages::{
    Image, LLMStreamEnd, LLMStreamStart, LLMStreamToolResult, Message, PlanUpdated, TurnLifecycle,
};
use crate::record::{StoredRecord, WhichTurn};
use crate::remedy::Remedy;
use crate::session::asked::{AnswerCall, AnswerSetting, ChatGuarded, GuardChat};
use crate::session::back::{GoBack, NotBack, Places, PlacesFound, WentBack, WhereTo};
use crate::session::broke_off::Unfinished;
use crate::session::chat::{Clear, Hold, Pause, Resume, SendNext, Stop, TakeBack, TryAgain};
use crate::session::errand::{ErrandOver, YourTurn};
use crate::session::next::NextIsSentWith;
use crate::session::row::{LastExchange, Row, RowId};
use crate::session::sessions::Session;
use crate::session::view::View;
use crate::shell::{self, CommandEnded, CommandPrinted, CommandStarted, Ending, OutputShown};
use crate::skills::{SkillsChanged, StartedSkill};
use crate::types::{CheckId, TurnId};

use super::again::{Ear, Report};
use super::ansi::line_of;
use super::calling::{Calling, KEEP_TITLE, RESTORE_TITLE};
use super::chats::{
    Agree, Agreed, AgreedTo, AnotherReady, ChatsFound, LetGoOfAnother, ListThem, OpenAnother,
    OtherChats, OthersTyped, ReadOthers,
};
use super::clipboard::{Clipboard, CopiedRead, NoPicture, ReadCopied};
use super::keyboard::{read_terminal, Wanted};
use super::painter::Painter;
use super::project::ForProject;
use super::receipt::{Plans, Spends};
use super::screen::{
    Effect, Ended, Facts, ForChats, Happened as InChat, Latest, Screen, FILES_SHOWN, TICK,
};
use super::settings_view::{self, Ask, Offer};
use super::skills::Skills;
use super::text::{Line, Tone};
use super::{
    agents_md::{FileQuestion, Said, NOT_USED, NO_FILES},
    question, slash, Left, Place, ProjectSide, RunOptions, SettingsDesk,
};
use crate::cli::settings::keeper::{
    AttachChat, Confirm, FileNews, Look, Outcome, SettingChanged, Withdraw,
};
use crate::cli::settings::Sheet;
use crate::cli::typed::ChatTyped;
use crate::clock::EventTime;
use crate::config::ConfigFileInvalid;
use crate::facade::{ListProviderModels, ProviderModels};
use outbox::{Entered, Outbox};
use project::ProjectIs;
use telling::{tell, Sources};

/// How long a change to the text waits to be kept while pictures are beside
/// it.
const UNSENT_WAIT: Duration = Duration::from_secs(1);

/// How many signals from the screen the loop may have unread. One message
/// is out at a time, so this only bounds repeated presses of a key.
const SIGNALS: usize = 32;

/// How long planning the runs of `/again` may take. It copies the files
/// once, and a large repository takes its time.
const PLANNING: Duration = Duration::from_secs(600);

/// What the screen tells the loop.
#[derive(Debug)]
enum Signal {
    /// It is the turn of this command of the chat's own.
    Errand { row: RowId, text: Arc<str> },
    /// Stop the command of the chat's own that is at work.
    Interrupt,
    /// Leave the chat.
    Quit,
    /// The conversation went back, and the chat has to be opened again.
    WentBack(Box<WentBack>),
}

/// The screen: the terminal's one owner.
#[acton_actor(no_default)]
struct LiveScreen {
    screen: Screen,
    /// The chat that is open.
    chat: Option<Session>,
    /// Who takes what the person enters to it.
    outbox: Option<ActorHandle>,
    /// How the chat stands, as far as it is not drawn: it waits for the end
    /// of what a command prints.
    to_see: VecDeque<Latest>,
    /// The newest turn of the chat as far as it is drawn.
    drawn_to: Option<TurnId>,
    /// What the engine said of a turn that is not drawn yet. It does not
    /// come by way of the chat, and can be here first.
    early: Vec<FromEngine>,
    /// What a command of the person's own printed that is not drawn: the
    /// chat has not come to it.
    to_show: VecDeque<FromShell>,
    /// Whether what waits in the chat is kept there, while `/settings` has
    /// the input box.
    kept_back: bool,
    painter: Painter<Stdout>,
    /// Where signals for the loop go.
    signals: Option<mpsc::Sender<Signal>>,
    /// Told when the terminal can no longer be read.
    lost: watch::Sender<bool>,
    /// Who adds what the person sends to the session's file, when it has
    /// one.
    writer: Option<ChatTyped>,
    /// What was sent that it has not been told yet.
    typed: Vec<String>,
    /// What the input box held when it was last told of that.
    unsent: Unsent,
    /// When it is told of a change that waits.
    unsent_at: Option<Instant>,
    /// Closes when the chat is over, which ends the tasks that watch for
    /// keys and for abandoned calls.
    closed: Option<watch::Receiver<()>>,
    /// What time it is. The times on the status row and the waits around an
    /// approval question are read from here, so a test can move them.
    clock: Arc<dyn Clock>,
    /// The chat's settings: who keeps them, and what the status row needs
    /// to say again when one changes.
    settings: Option<SettingsDesk>,
    /// The setting `/settings NAME` asked to see, until the keeper has
    /// sent the sheet it is found in.
    opening: Option<String>,
    /// What there is for the chat that is not sent yet, and what the person
    /// entered.
    for_chat: Vec<ForChat>,
    entered: Vec<Entered>,
    /// What the screen has for the settings keeper that is not sent yet.
    to_ask: Vec<Ask>,
    /// Where the person wants the chat to go back to, until it was asked.
    to_go_back: Option<GoBack>,
    /// Who finds and opens the other chats, and what there is for them that
    /// is not sent yet.
    others: Option<ActorHandle>,
    for_others: Vec<ForChats>,
    /// A search that wants the messages of the other chats.
    to_search: Option<u64>,
    /// The providers whose services are to be asked for their models.
    to_list: Vec<String>,
    /// Who lists the project's files for `@`.
    files: Option<ActorHandle>,
    /// What the screen has for them that is not sent yet. Only the newest
    /// question matters.
    to_find: Option<Looking>,
    /// Pastes to ask it about.
    to_read: Vec<ReadPaste>,
    /// Who reads the clipboard, and whether it is to be read now.
    clipboard: Option<ActorHandle>,
    /// Has the task that reads the terminal ask it for the picture.
    terminal: Option<mpsc::UnboundedSender<Wanted>>,
    /// Whether it was asked in this chat. An answer may then come at any
    /// time, and only the task that reads the terminal can throw away what
    /// was typed without cutting it.
    asked_terminal: bool,
    /// How often that task was told to throw away what was typed.
    fresh_count: u64,
    /// The last time it was, until it says that it did. Keys that come
    /// before that answer nothing.
    not_fresh: Option<u64>,
    to_paste: bool,
    /// Where somebody waits to hear about each instruction file on screen.
    about_files: HashMap<u64, mpsc::Sender<Said>>,
    /// How many instruction files were asked about.
    files_asked: u64,
    /// Who decides when to call the person back, and how this terminal
    /// does it. `None` when the chat is not to.
    calling: Option<(ActorHandle, Calling)>,
    /// What happened that the first of them has not been told yet.
    happened: Vec<Happened>,
    /// The project, in the chat with its coordinator, the chats of its tasks
    /// that are open, and what there is for them that is not sent yet.
    project: Option<ProjectSide>,
    of_tasks: HashMap<u32, Session>,
    for_project: Vec<ForProject>,
}

/// What the shell says of a command of the person's own.
#[derive(Clone, Debug)]
enum FromShell {
    Started(CommandStarted),
    Printed(CommandPrinted),
    Ended(CommandEnded),
}

/// What the engine says of a turn besides what the chat shows.
#[derive(Clone, Debug)]
enum FromEngine {
    RoundStarted,
    RoundEnded { sent: u64, written: u64 },
    Lifecycle(TurnLifecycle),
    ToolResult(LLMStreamToolResult),
}

/// The turn that runs, or ran last.
fn newest(view: &View) -> Option<&TurnId> {
    let running = view.turn.as_ref().map(|turn| &turn.turn);
    running.or_else(|| view.last_turn.as_ref().map(|last| &last.turn))
}

impl LiveScreen {
    /// Draws what the engine says, once the turn it is about is drawn.
    fn engine_says(&mut self, said: FromEngine) {
        // The chat shows a turn before it asks the model anything.
        let ahead = self.chat.as_ref().is_some_and(|chat| {
            let view = chat.view();
            newest(&view).is_some_and(|turn| self.drawn_to.as_ref() != Some(turn))
        });
        self.early.push(said);
        if !ahead && self.hear_the_engine() {
            self.settle();
        }
    }

    /// Returns whether the screen changed.
    fn hear_the_engine(&mut self) -> bool {
        let now = self.clock.now();
        let mut changed = false;
        for said in std::mem::take(&mut self.early) {
            match said {
                FromEngine::RoundStarted => self.screen.round_began(now),
                FromEngine::RoundEnded { sent, written } => self.screen.round_ended(sent, written),
                FromEngine::Lifecycle(event) => {
                    changed |= self.screen.lifecycle(&event, now);
                    continue;
                }
                FromEngine::ToolResult(result) => self.screen.helper_finished(&result, now),
            }
            changed = true;
        }
        changed
    }

    /// Draws the chat and what commands print, each in its place. The two
    /// come from different actors.
    fn catch_up(&mut self, now: Instant) {
        loop {
            while self.screen.takes_output() {
                let Some(said) = self.to_show.pop_front() else {
                    break;
                };
                self.show(said, now);
            }
            let Some(mut latest) = self.to_see.pop_front() else {
                return;
            };
            let mut did = Vec::new();
            let all = self.screen.seen(&mut latest, now, &mut did);
            for one in did {
                self.did(one);
            }
            if !all {
                self.to_see.push_front(latest);
                if self.to_show.is_empty() {
                    return;
                }
                continue;
            }
            let newest = newest(&latest.view);
            if self.drawn_to.as_ref() != newest {
                self.drawn_to = newest.cloned();
                self.hear_the_engine();
            }
        }
    }

    fn show(&mut self, said: FromShell, now: Instant) {
        match said {
            FromShell::Started(started) => self.screen.command_began(&started.command, now),
            FromShell::Printed(printed) => {
                let lines = printed.lines.into_iter();
                let lines = lines.map(|line| line_of(line, Tone::Plain)).collect();
                let partial = printed.partial.map(|line| line_of(line, Tone::Plain));
                self.screen.command_printed(lines, partial);
            }
            FromShell::Ended(ended) => {
                self.screen.output_ended(&ended.ending, ended.shared, now);
                self.happened
                    .push(Happened::WorkEnded(how_it_ended(&ended.ending)));
                let done = ended.ending == Ending::Exited(Some(0));
                if done && shell::changes_only_its_own_shell(&ended.command) {
                    self.screen.say(vec![Line::dim(
                        "  Each command starts in the chat's working directory, so this does \
                         not carry over to the next one. Put what follows on the same line, as \
                         in !cd docs && ls.",
                    )]);
                }
            }
        }
    }

    /// Throws away what is still unread in the terminal: it was typed before
    /// the question that is up now, and may not answer it.
    fn throw_away_typed(&mut self) {
        match &self.terminal {
            Some(reader) if self.asked_terminal => {
                self.fresh_count += 1;
                self.not_fresh = Some(self.fresh_count);
                // It is gone only when the chat is over.
                let _ = reader.send(Wanted::Fresh(self.fresh_count));
            }
            _ => question::discard_terminal_input(),
        }
    }

    /// Tells those who are not looking at the screen what happened.
    fn did(&mut self, did: InChat) {
        let happened = match did {
            InChat::TurnBegan | InChat::CommandBegan => Happened::WorkBegan,
            InChat::TurnEnded(ended) => Happened::WorkEnded(match ended {
                Ended::Completed => WorkEnd::Finished,
                Ended::Failed => WorkEnd::Failed,
                Ended::Stopped => WorkEnd::Stopped,
            }),
            InChat::Asked(ticket) => {
                // Only a key pressed after the question is up can answer
                // it: what is still unread in the terminal was typed before.
                self.throw_away_typed();
                Happened::Asked(ticket)
            }
            InChat::ErrandBegan { row, text } => {
                return self.signal(Signal::Errand { row, text });
            }
            // Work of the chat's own, such as the runs of `/again`, says
            // that it began and not that it ended.
            InChat::ErrandOver(stopped) => Happened::WorkEnded(if stopped {
                WorkEnd::Stopped
            } else {
                WorkEnd::Finished
            }),
        };
        self.happened.push(happened);
    }
}

impl Default for LiveScreen {
    fn default() -> Self {
        Self {
            screen: Screen::new(80, 24, Facts::default(), Vec::new()),
            chat: None,
            unsent: Unsent::default(),
            unsent_at: None,
            outbox: None,
            to_see: VecDeque::new(),
            drawn_to: None,
            early: Vec::new(),
            to_show: VecDeque::new(),
            kept_back: false,
            painter: Painter::new(std::io::stdout(), (80, 24), 24, false),
            signals: None,
            lost: watch::Sender::new(false),
            writer: None,
            typed: Vec::new(),
            closed: None,
            clock: Arc::new(SystemClock),
            settings: None,
            opening: None,
            for_chat: Vec::new(),
            entered: Vec::new(),
            to_ask: Vec::new(),
            to_go_back: None,
            others: None,
            for_others: Vec::new(),
            to_search: None,
            to_list: Vec::new(),
            files: None,
            to_find: None,
            to_read: Vec::new(),
            clipboard: None,
            terminal: None,
            asked_terminal: false,
            fresh_count: 0,
            not_fresh: None,
            to_paste: false,
            about_files: HashMap::new(),
            files_asked: 0,
            calling: None,
            happened: Vec::new(),
            project: None,
            of_tasks: HashMap::new(),
            for_project: Vec::new(),
        }
    }
}

/// What the person does in the chat, other than write to it.
#[derive(Clone, Debug)]
enum ForChat {
    Stop(RowId),
    TakeBack(RowId),
    SendNext,
    Hold,
    Pause,
    Resume,
    Answer(AnswerCall),
    AnswerSetting(AnswerSetting),
    Guard(Guard),
}

/// What a change to the screen leaves to be sent.
#[derive(Default)]
struct Mail {
    /// What the person does in the chat, in order.
    chat: Option<(Session, Vec<ForChat>)>,
    /// This actor, for what the chat answers to that.
    own: Option<ActorHandle>,
    /// What they entered.
    entered: Option<(ActorHandle, Vec<Entered>)>,
    /// What to ask the settings keeper, and the envelope its answer comes
    /// back to this actor in.
    asks: Vec<(OutboundEnvelope, Ask)>,
    /// Where to go back to, for the chat, and this actor for its answer.
    going_back: Option<(Session, ActorHandle, GoBack)>,
    /// What to ask whoever has the other chats, in the same way.
    others: Option<(OutboundEnvelope, Vec<ForChats>)>,
    /// A search to ask them for their messages for, in the same way.
    search: Option<(OutboundEnvelope, ReadOthers)>,
    /// Which providers' models to ask the registry for, in the same way.
    lists: Vec<(OutboundEnvelope, ListProviderModels)>,
    /// What to ask whoever lists the project's files.
    find: Option<(ActorHandle, Looking)>,
    /// Pastes to ask it about, and the envelope its answers come back in.
    pastes: Option<(OutboundEnvelope, Vec<ReadPaste>)>,
    /// Whom to ask for the picture on the clipboard, in the same way.
    clipboard: Option<OutboundEnvelope>,
    /// What the person sent, for the actor that keeps it.
    typed: Option<(ChatTyped, Vec<String>)>,
    /// What the input box holds, for the same one, when that has changed.
    unsent: Option<(ChatTyped, Unsent)>,
    /// What happened, for the actor that decides when to call the person
    /// back.
    happened: Option<(ActorHandle, Vec<Happened>)>,
    /// What the person does about the project, and this actor, which says
    /// what came of it.
    project: Option<(ProjectSide, ActorHandle, Vec<ForProject>)>,
    /// What they said to calls of the project's tasks, for their chats.
    to_tasks: Vec<(Session, AnswerCall)>,
}

impl Mail {
    /// Sends everything. The keeper's answers arrive as messages of their
    /// own: the screen does not wait for them here.
    async fn send(self) {
        if let Some((chat, all)) = self.chat {
            // It waits while the chat's actor starts again.
            if let Some(chat) = chat.running().await {
                for one in all {
                    match one {
                        ForChat::Stop(row) => chat.send(Stop { row }).await,
                        ForChat::TakeBack(row) => chat.send(TakeBack { row }).await,
                        ForChat::SendNext => chat.send(SendNext).await,
                        ForChat::Hold => chat.send(Hold).await,
                        ForChat::Pause => chat.send(Pause).await,
                        ForChat::Resume => chat.send(Resume).await,
                        ForChat::Answer(answer) => chat.send(answer).await,
                        // Whether it is so comes back as a message.
                        ForChat::Guard(guard) => {
                            if let Some(own) = &self.own {
                                let chat = own.create_envelope(Some(chat.reply_address()));
                                chat.send(GuardChat(guard)).await;
                            }
                        }
                        ForChat::AnswerSetting(answer) => chat.send(answer).await,
                    }
                }
            }
        }
        for (chat, answer) in self.to_tasks {
            // Nobody waits for it any more when the chat is gone.
            if let Some(chat) = chat.running().await {
                chat.send(answer).await;
            }
        }
        if let Some((side, own, all)) = self.project {
            for one in all {
                project::does(&side, &own, one).await;
            }
        }
        if let Some((chat, own, back)) = self.going_back {
            // Its answer comes as a message: files can be on a slow disk.
            match chat.running().await {
                Some(chat) => {
                    let chat = own.create_envelope(Some(chat.reply_address()));
                    chat.send(back).await;
                }
                None => {
                    let result = Err(NotBack::Closing);
                    own.send(WentBack { result }).await;
                }
            }
        }
        if let Some((others, all)) = self.others {
            for one in all {
                match one {
                    ForChats::List(asked) => others.send(ListThem { asked }).await,
                    ForChats::Open(asked, which) => {
                        others.send(OpenAnother { asked, which }).await;
                    }
                    ForChats::Go(asked) => others.send(Agree { asked }).await,
                    ForChats::LetGo => others.send(LetGoOfAnother).await,
                }
            }
        }
        if let Some((others, search)) = self.search {
            others.send(search).await;
        }
        if let Some((outbox, all)) = self.entered {
            for one in all {
                outbox.send(one).await;
            }
        }
        if let Some((writer, typed)) = self.typed {
            for text in typed {
                writer.keep(text).await;
            }
        }
        // After what was sent: a crash in between leaves it twice, not
        // nowhere.
        if let Some((writer, unsent)) = self.unsent {
            writer.keep_unsent(unsent).await;
        }
        if let Some((attention, happened)) = self.happened {
            for what in happened {
                // The program holds one conversation.
                let conversation = None;
                attention.send(Happening { conversation, what }).await;
            }
        }
        if let Some((files, looking)) = self.find {
            match looking {
                Looking::For(typed) => {
                    let at_most = FILES_SHOWN;
                    files.send(FindFiles { typed, at_most }).await;
                }
                Looking::Over => files.send(StopFinding).await,
                _ => {}
            }
        }
        if let Some((files, pastes)) = self.pastes {
            for paste in pastes {
                files.send(paste).await;
            }
        }
        if let Some(clipboard) = self.clipboard {
            clipboard.send(ReadCopied).await;
        }
        for (keeper, ask) in self.asks {
            match ask {
                Ask::Look { .. } => keeper.send(Look).await,
                Ask::Change(change) => keeper.send(change).await,
                Ask::Confirm(ticket) => keeper.send(Confirm { ticket }).await,
                Ask::Withdraw(ticket) => keeper.send(Withdraw { ticket }).await,
                // Kept apart: the registry answers it, not the keeper.
                Ask::Models => {}
            }
        }
        for (registry, wanted) in self.lists {
            registry.send(wanted).await;
        }
    }
}

impl LiveScreen {
    /// Carries out what the last change asked for and brings the terminal
    /// up to date. What there is to send is kept for [`mail`].
    ///
    /// [`mail`]: Self::mail
    fn settle(&mut self) {
        // The pictures of what is submitted after them.
        let mut copied = Vec::new();
        for effect in self.screen.take_effects() {
            match effect {
                Effect::Print { line, hang } => self.painter.print(&line, hang),
                Effect::Attach(pictures) => copied = pictures,
                Effect::Submit(text) => {
                    let copied = std::mem::take(&mut copied);
                    self.entered.push(Self::entered(text, copied));
                }
                Effect::ReadCopied => self.to_paste = true,
                Effect::AskTerminal => {
                    let asked = self.terminal.as_ref();
                    let asked = asked.map(|asks| asks.send(Wanted::Picture));
                    self.asked_terminal = matches!(asked, Some(Ok(())));
                    if !self.asked_terminal {
                        let now = self.clock.now();
                        self.screen.copied_read(&Err(NoPicture::NoClipboard), now);
                    }
                }
                Effect::TakeBack(row) => self.for_chat.push(ForChat::TakeBack(row)),
                Effect::SendNext => self.for_chat.push(ForChat::SendNext),
                // Ahead of the `Resume` that ends the wait for the panel.
                Effect::Hold => self.for_chat.push(ForChat::Hold),
                Effect::Interrupt => match self.screen.stoppable().cloned() {
                    Some(row) => self.for_chat.push(ForChat::Stop(row)),
                    None => self.signal(Signal::Interrupt),
                },
                Effect::Quit => self.signal(Signal::Quit),
                Effect::Remember(text) => self.typed.push(text),
                Effect::Answer {
                    ticket,
                    answer,
                    words,
                } => {
                    self.happened.push(Happened::Answered(ticket));
                    let mut answer = AnswerCall::new(ticket, answer);
                    if let Some(words) = words {
                        answer = answer.saying(words);
                    }
                    self.for_chat.push(ForChat::Answer(answer));
                }
                Effect::AnswerSetting {
                    ticket,
                    id,
                    answer,
                    words,
                } => {
                    self.happened.push(Happened::Answered(ticket));
                    let mut answer = AnswerSetting::new(id, question::setting_answer(answer));
                    if let Some(words) = words {
                        answer = answer.saying(words);
                    }
                    self.for_chat.push(ForChat::AnswerSetting(answer));
                }
                Effect::SaidOfFile { ticket, said } => {
                    self.happened.push(Happened::Answered(ticket));
                    if let Some(loops) = self.about_files.remove(&ticket) {
                        // It has room for one, and one is what it gets. A
                        // loop that no longer waits has left the chat.
                        let _ = loops.try_send(said);
                    }
                }
                Effect::Settings(Ask::Models) => {
                    // Each service is asked once, whatever the number of
                    // its models here. It answers this screen.
                    let ai = self.settings.as_ref().and_then(|desk| desk.ai.as_ref());
                    let services = ai.map(|ai| settings_view::services(&ai.providers()));
                    let services = services.unwrap_or_default();
                    let names = services.iter().map(|(name, _)| name.clone());
                    self.to_list.extend(names);
                    self.screen.models_asked(services);
                }
                Effect::Settings(ask) => {
                    if let Ask::Look { open } = &ask {
                        self.opening.clone_from(open);
                    }
                    self.to_ask.push(ask);
                }
                Effect::GoBack(wanted) => {
                    let now = chrono::Local::now().fixed_offset();
                    self.to_go_back = Some(wanted.asked_of(self.screen.session_name(), now));
                }
                Effect::Chats(wanted) => self.for_others.push(wanted),
                Effect::Guard(guard) => self.for_chat.push(ForChat::Guard(guard)),
                Effect::Search(asked) => self.to_search = Some(asked),
                Effect::UndoGoingBack(turn) => self.to_go_back = Some(GoBack::undoing(turn)),
                Effect::Project(wanted) => self.for_project.push(wanted),
                Effect::Heard(ticket) => self.happened.push(Happened::Answered(ticket)),
                Effect::Files(looking) => self.to_find = Some(looking),
                Effect::ReadPaste(paste) => self.to_read.push(paste),
            }
        }
        // What waits in the chat is not sent under a panel, and goes once
        // the person is done there.
        let keep = self.screen.holds_the_box();
        if std::mem::replace(&mut self.kept_back, keep) != keep {
            let change = if keep {
                ForChat::Pause
            } else {
                ForChat::Resume
            };
            self.for_chat.push(change);
        }
        match self.screen.cover() {
            // An output is open over the whole window. Lines printed
            // meanwhile wait in the painter for the window to come back.
            Some(rows) => self.painter.cover(&rows),
            None => {
                self.painter.uncover();
                self.painter.paint(&self.screen.frame(self.clock.now()));
                self.painter.flush();
            }
        }
    }

    /// As [`settle`](Self::settle), with what the change left for others.
    /// `own` is this actor's handle: the keeper's answers come back to it as
    /// messages.
    fn mail(&mut self, own: &ActorHandle) -> Mail {
        self.settle();
        let asks = std::mem::take(&mut self.to_ask);
        // The loop only passes `/settings` on when there is a keeper.
        let asks = match &self.settings {
            Some(desk) => asks
                .into_iter()
                .map(|ask| {
                    let keeper = own.create_envelope(Some(desk.keeper.reply_address()));
                    (keeper, ask)
                })
                .collect(),
            None => Vec::new(),
        };
        let to_list = std::mem::take(&mut self.to_list);
        let registry = self.settings.as_ref().and_then(|desk| desk.ai.as_ref());
        let lists = registry.map_or_else(Vec::new, |ai| {
            let to = ai.provider_registry().reply_address();
            to_list
                .into_iter()
                .map(|name| {
                    let registry = own.create_envelope(Some(to.clone()));
                    (registry, ListProviderModels::new(name))
                })
                .collect()
        });
        let happened = std::mem::take(&mut self.happened);
        let happened = self
            .calling
            .as_ref()
            .filter(|_| !happened.is_empty())
            .map(|(attention, _)| (attention.clone(), happened));
        let find = self.files.clone().zip(self.to_find.take());
        let pastes = std::mem::take(&mut self.to_read);
        let files = self.files.as_ref().filter(|_| !pastes.is_empty());
        let pastes = files.map(|files| {
            let files = own.create_envelope(Some(files.reply_address()));
            (files, pastes)
        });
        let pasting = std::mem::take(&mut self.to_paste);
        let clipboard = self.clipboard.as_ref().filter(|_| pasting);
        let clipboard =
            clipboard.map(|clipboard| own.create_envelope(Some(clipboard.reply_address())));
        let for_others = std::mem::take(&mut self.for_others);
        let others = self.others.as_ref().filter(|_| !for_others.is_empty());
        let others = others.map(|others| {
            let others = own.create_envelope(Some(others.reply_address()));
            (others, for_others)
        });
        let search = self.others.as_ref().zip(self.to_search.take());
        let search = search.map(|(others, asked)| {
            let others = own.create_envelope(Some(others.reply_address()));
            (others, ReadOthers { asked })
        });
        let typed = std::mem::take(&mut self.typed);
        let unsent = self.changed_unsent(false);
        let for_chat = std::mem::take(&mut self.for_chat);
        let entered = std::mem::take(&mut self.entered);
        let going_back = self.chat.clone().zip(self.to_go_back.take());
        let (mut for_project, mut to_tasks) = (Vec::new(), Vec::new());
        for wanted in std::mem::take(&mut self.for_project) {
            match wanted {
                ForProject::AnswerCall {
                    task,
                    ticket,
                    answer,
                    words,
                } => {
                    let mut answer = AnswerCall::new(ticket, answer);
                    if let Some(words) = words {
                        answer = answer.saying(words);
                    }
                    let chat = self.of_tasks.get(&task).cloned();
                    to_tasks.extend(chat.map(|chat| (chat, answer)));
                }
                wanted => for_project.push(wanted),
            }
        }
        let project = self.project.clone().filter(|_| !for_project.is_empty());
        Mail {
            own: Some(own.clone()),
            project: project.map(|side| (side, own.clone(), for_project)),
            to_tasks,
            going_back: going_back.map(|(chat, back)| (chat, own.clone(), back)),
            chat: self
                .chat
                .clone()
                .filter(|_| !for_chat.is_empty())
                .zip(Some(for_chat)),
            entered: self.outbox.clone().zip(Some(entered)),
            asks,
            others,
            search,
            lists,
            find,
            pastes,
            clipboard,
            typed: self.writer.clone().zip(Some(typed)),
            unsent: self.writer.clone().zip(unsent),
            happened,
        }
    }

    /// What the box holds, when that is to be kept now. Each time writes the
    /// pictures again, so while only the text beside them changes it waits a
    /// moment, unless this is the `last` time.
    fn changed_unsent(&mut self, last: bool) -> Option<Unsent> {
        let unsent = self.screen.unsent();
        if unsent == self.unsent {
            self.unsent_at = None;
            return None;
        }
        if !unsent.pictures.is_empty() && unsent.pictures == self.unsent.pictures && !last {
            let now = self.clock.now();
            if now < *self.unsent_at.get_or_insert(now + UNSENT_WAIT) {
                return None;
            }
        }
        self.unsent_at = None;
        self.unsent.clone_from(&unsent);
        Some(unsent)
    }

    /// Tells the loop something without waiting for it. The loop may be in
    /// the middle of asking this actor a question, so the screen never
    /// waits on the loop. A full queue means the loop already has signals
    /// it has not read, and one more press of the same key says nothing
    /// new; a closed one means the chat is ending.
    fn signal(&self, signal: Signal) {
        if let Some(signals) = &self.signals {
            if let Err(error) = signals.try_send(signal) {
                tracing::debug!(%error, "a signal from the chat screen was not delivered");
            }
        }
    }
}

/// A project's instruction file waits for the person's word, which is heard
/// at `over`.
#[acton_message]
struct AskAboutFile {
    question: FileQuestion,
    over: mpsc::Sender<Said>,
    /// Closes when nobody waits for it any more.
    leash: watch::Receiver<()>,
}

/// Puts a file to the person and waits for their word. The question leaves
/// the screen when this is given up.
async fn word_about(screen: &ActorHandle, question: FileQuestion) -> Said {
    let (over, mut said) = mpsc::channel(1);
    let (_held, leash) = watch::channel(());
    let ask = AskAboutFile {
        question,
        over,
        leash,
    };
    screen.send(ask).await;
    // Closed without a word: the terminal is gone.
    said.recv().await.unwrap_or(Said::Later)
}

/// How the chat stands now.
#[acton_message]
struct Seen(Latest);

/// The outbox has taken what the person entered first.
#[acton_message]
struct Arrived;

/// What is to be said of the pictures of a message that is on its way.
#[acton_message]
struct AboutPictures {
    row: RowId,
    text: Arc<str>,
    lines: Vec<Line>,
}

/// The chat did not take what the person entered.
#[acton_message]
struct Refused {
    /// What it would have been. `None` for what was not sent.
    row: Option<RowId>,
    /// Why, for the person.
    lines: Vec<Line>,
    /// The copied pictures that were to go with it.
    copied: Vec<Image>,
}

/// What the terminal reported since the screen was last told: keys, pastes
/// and changes of size, each with when it was read. They come together so a
/// burst of keys, such as a paste on a terminal that does not mark pastes,
/// is one change to the screen and one redraw, and the screen never falls
/// behind the keyboard.
#[acton_message]
pub(super) struct Input {
    pub(super) events: Vec<(Event, Instant)>,
    /// The row the terminal says its cursor is on, counted from 0. Asked
    /// when the window changed size, because where a terminal puts its
    /// text in a window of another size is its own choice.
    pub(super) cursor_row: Option<u16>,
}

/// What was typed before this was asked for is thrown away.
#[acton_message]
pub(super) struct TypedIsFresh(pub(super) u64);

/// Whether this could answer a question. Ctrl with a key can't, and Ctrl+C
/// has to work at any time.
fn may_answer(event: &Event) -> bool {
    matches!(event, Event::Key(key) if !key.modifiers.contains(KeyModifiers::CONTROL))
}

/// The terminal is to be sent this code, which draws nothing.
#[acton_message]
pub(super) struct ToTerminal(pub(super) String);

/// The terminal can no longer be read.
#[acton_message]
pub(super) struct TerminalLost;

/// Time has passed.
#[acton_message]
struct Tick;

/// A command of the chat's own has started work that can be stopped.
#[acton_message]
struct Working;

/// What has been spent so far.
#[acton_message]
struct Spent {
    spend: Spends,
    /// What each provider that is a ChatGPT plan has used.
    plans: Plans,
}

/// Lines about the chat, such as the outcome of a command.
#[acton_message]
struct Say {
    lines: Vec<Line>,
}

/// The chat was opened again, and stopped here the last time.
#[acton_message]
struct Reopened {
    last: LastExchange,
}

/// `/back` was entered, and this is where the chat can go. The answer means
/// that the panel has the box.
#[acton_message]
struct ShowPlaces {
    places: Places,
}

/// Reply to [`ShowPlaces`].
#[acton_message]
struct PlacesShown;

impl Request for ShowPlaces {
    type Response = PlacesShown;
}

/// The chat was opened again, and this was not sent the last time.
#[acton_message]
struct WasNotSent {
    saved: SavedUnsent,
}

/// The chat was opened again after it went back.
#[acton_message]
struct CameBack {
    went: WentBack,
}

/// `/settings` was entered, with what followed it.
#[acton_message]
struct Settings {
    arguments: String,
}

/// From here what waits in the chat is kept there.
#[acton_message]
struct SettingsAsked;

impl Request for Settings {
    type Response = SettingsAsked;
}

/// The call a question was about has been abandoned.
#[acton_message]
struct Withdrawn {
    ticket: u64,
}

/// The chat is over: give the terminal back.
#[acton_message]
struct Close;

/// The rows at the bottom are gone.
#[acton_message]
struct Closed;

impl Request for Close {
    type Response = Closed;
}

/// Whether this terminal can show the pinned input box.
pub(super) fn usable() -> bool {
    use std::io::IsTerminal as _;

    let classic = std::env::var("ACTON_AI_CHAT_UI").is_ok_and(|ui| ui == "classic");
    let dumb = std::env::var("TERM").is_ok_and(|term| term == "dumb");
    !classic && !dumb && std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// Makes the window empty for the chat to draw on, when the chat is going
/// to show the pinned input box. A piped run, a `--json` run and the line
/// prompt are sent nothing.
pub(super) fn start_on_an_empty_window() {
    use std::io::Write as _;

    if !usable() {
        return;
    }
    let Ok((_, rows)) = crossterm::terminal::size() else {
        return;
    };
    // A terminal that takes nothing is one the chat is about to find out
    // about on its own.
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(emptied(rows).as_bytes());
    let _ = out.flush();
}

/// What empties a window of `rows` rows without losing what is on it.
///
/// Erasing the screen would do it, and on most terminals what was erased
/// is gone. Moving down as many rows as the window has instead scrolls
/// every row down to the cursor's off the top, into the terminal's own
/// scrollback, where it is still a scroll away. The cursor then goes to
/// the top, and what is left under it, if anything was, is erased.
fn emptied(rows: u16) -> String {
    let mut out = "\n".repeat(usize::from(rows));
    out.push_str("\x1b[H\x1b[J");
    out
}

/// Puts the terminal in the mode the chat needs, and back when dropped,
/// whichever way the chat ends.
pub(super) struct TerminalMode {
    /// Whether the title the terminal had is kept.
    title_kept: bool,
}

impl TerminalMode {
    pub(super) fn enter() -> Result<Self, ActonAIError> {
        crossterm::terminal::enable_raw_mode().map_err(|error| {
            ActonAIError::prompt_failed(format!("the terminal could not be set up: {error}"))
        })?;
        let _ = crossterm::execute!(std::io::stdout(), crossterm::event::EnableBracketedPaste);
        Ok(Self { title_kept: false })
    }

    /// Has the terminal say when its window gains or loses the focus, and
    /// keeps its title when `titled`. Codes it does not know it leaves out.
    fn call_the_person(&mut self, titled: bool) {
        let mut out = std::io::stdout();
        let _ = crossterm::execute!(out, crossterm::event::EnableFocusChange);
        if titled {
            self.title_kept = true;
            let _ = out.write_all(KEEP_TITLE.as_bytes());
            let _ = out.flush();
        }
    }
}

impl Drop for TerminalMode {
    fn drop(&mut self) {
        let _ = crossterm::execute!(
            std::io::stdout(),
            crossterm::event::DisableFocusChange,
            crossterm::event::DisableBracketedPaste,
            crossterm::cursor::Show
        );
        if self.title_kept {
            let mut out = std::io::stdout();
            let _ = out.write_all(RESTORE_TITLE.as_bytes());
            let _ = out.flush();
        }
        let _ = crossterm::terminal::disable_raw_mode();
    }
}

/// How many rows there are from the cursor's row to the last row of the
/// window, both counted: the room the chat starts with. The input box is
/// drawn at the end of it, and what is on the terminal already stays where
/// it is.
///
/// A terminal that does not say where its cursor is gets the whole window,
/// so what is on it moves up into the scrollback to make that true.
pub(super) fn rows_below_the_cursor(height: u16) -> usize {
    let Ok((column, row)) = crossterm::cursor::position() else {
        return usize::from(height);
    };
    // The chat's first line starts a row of its own.
    let row = if column > 0 {
        let _ = std::io::stdout().write_all(b"\r\n");
        row.saturating_add(1)
    } else {
        row
    };
    // A console whose buffer is longer than its window counts rows from the
    // top of the buffer. Then the room is not known, and the box starts
    // under the text and reaches the bottom with it.
    usize::from(height.saturating_sub(row)).max(1)
}

/// Runs the chat with the input box pinned at the bottom.
///
/// # Errors
///
/// When the chat could not be opened, when the terminal cannot be set up,
/// and when something of the chat was not saved as it closed.
pub(super) async fn run(
    conv: &Conversation,
    ai: &ActonAI,
    options: RunOptions,
) -> Result<Left, ActonAIError> {
    let RunOptions {
        chat,
        typed,
        // The answer is styled as it streams here, so there is nothing for
        // the option to turn on. It still means what it did at the line
        // prompt.
        render_markdown: _,
        facts,
        settings,
        records,
        agents,
        runs_as,
        cases,
        memory,
        notify,
        last,
        went_back,
        others,
        mut trouble,
        project,
    } = options;

    // A terminal that reports no size is taken to be the usual one.
    let (width, height) = match crossterm::terminal::size() {
        Ok((width, height)) if width > 0 && height > 0 => (width, height),
        _ => (80, 24),
    };
    let (writer, history) = typed.unzip();
    let history = history.unwrap_or_default();
    let unsent = super::not_sent(writer.as_ref(), &mut trouble).await;
    let (signals, mut heard) = mpsc::channel(SIGNALS);
    let (keep_open, closed) = watch::channel(());

    let on_screen = chat.begin(ai).await?;
    let session = on_screen.session.clone();
    // The questions of the chat's calls come here, for as long as this is
    // held.
    let presence = session.attend().await;

    let mut runtime = ai.runtime().clone();
    let mut screen = runtime.new_actor::<LiveScreen>();
    let (workspace, place) = (facts.workspace.clone(), facts.place);
    screen.model.screen = Screen::new(usize::from(width), usize::from(height), facts, history)
        .below_other_output()
        .with_plain_answers(!crate::cli::output::OutputWriter::use_colors_on_stdout())
        .knowing(&session.view().rows);
    screen.model.chat = Some(session.clone());
    screen.model.painter = Painter::new(
        std::io::stdout(),
        (usize::from(width), usize::from(height)),
        rows_below_the_cursor(height),
        crate::cli::output::OutputWriter::use_colors_on_stdout(),
    )
    .with_violet(super::painter::terminal_shows_256_colors());
    screen.model.signals = Some(signals);
    let lost = screen.model.lost.subscribe();
    screen.model.writer = writer.clone();
    screen.model.closed = Some(closed.clone());
    let keeper = settings.as_ref().map(|desk| desk.keeper.clone());
    screen.model.settings = settings;
    // The same files the model's tools can read.
    let files =
        ProjectFiles::start(&mut runtime, ai.project_files().showing_to(screen.handle())).await;
    screen.model.screen.points_at_files();
    screen.model.files = Some(files.clone());
    let clipboard = Clipboard::start(&mut runtime).await;
    screen.model.clipboard = Some(clipboard.clone());
    let (ask_terminal, asks) = mpsc::unbounded_channel();
    if cfg!(all(unix, feature = "pictures")) {
        screen.model.terminal = Some(ask_terminal);
        screen.model.screen.may_ask_the_terminal();
    }
    let skills = Skills::of(ai);
    screen.model.screen.knows_skills(skills.clone());
    let outbox = Outbox::start(
        &mut runtime,
        session.clone(),
        screen.handle(),
        &files,
        skills,
    )
    .await;
    screen.model.outbox = Some(outbox.clone());
    let others = OtherChats::start(&mut runtime, others, writer.clone()).await;
    screen.model.others = Some(others.clone());
    screen.model.project = project.clone();
    handle_messages(&mut screen);
    let attention = if notify {
        let attention = Attention::start(&mut runtime).await;
        let calling = Calling::here(workspace.as_deref());
        attention
            .happened(None, Happened::Presence(calling.presence()))
            .await;
        screen.model.calling = Some((attention.handle().clone(), calling));
        screen.handle().subscribe::<Notice>().await;
        screen.handle().subscribe::<StandingChanged>().await;
        Some(attention)
    } else {
        None
    };

    screen.handle().subscribe::<LLMStreamStart>().await;
    screen.handle().subscribe::<LLMStreamEnd>().await;
    screen.handle().subscribe::<LLMStreamToolResult>().await;
    screen.handle().subscribe::<PlanUpdated>().await;
    screen.handle().subscribe::<TurnLifecycle>().await;
    screen.handle().subscribe::<SettingChanged>().await;
    screen.handle().subscribe::<FileNews>().await;
    screen.handle().subscribe::<SkillsChanged>().await;
    screen.handle().subscribe::<ConfigFileInvalid>().await;

    // From here the terminal belongs to the screen, and log lines written
    // to it would land in the middle of the rows it keeps.
    crate::cli::runtime::divert_logs();
    let mut mode = TerminalMode::enter()?;
    if let Some((_, calling)) = &screen.model.calling {
        mode.call_the_person(calling.is_titled());
        screen
            .model
            .painter
            .send_code(&calling.title(Standing::Quiet));
    }
    let screen = screen.start().await;
    if let Some(last) = last {
        screen.send(Reopened { last }).await;
    }
    if let Some(saved) = unsent {
        screen.send(WasNotSent { saved }).await;
    }
    if let Some(went) = went_back {
        screen.send(CameBack { went }).await;
    }
    if !trouble.is_empty() {
        let lines = trouble.into_iter().map(refused).collect();
        screen.send(Say { lines }).await;
    }
    if let Some(keeper) = &keeper {
        let chat = session.clone();
        keeper.send(AttachChat { chat }).await;
    }
    read_terminal(&screen, closed, asks);
    let ticking =
        Interval::new(TICK).map(|every| screen.send_every(Tick, every, Cadence::FixedDelay));

    // Cases are proposed and kept by an actor of their own, from the
    // records of the chat's turns.
    let keeper_of_cases = match &records {
        Some(records) => {
            let mut how = CasesConfig::new(&cases.dataset);
            if !cases.suggest {
                how = how.without_suggestions();
            }
            Some(Cases::start(ai, records.handle(), how).await)
        }
        None => None,
    };

    // The runs of `/again` are made by an actor of their own, from the
    // records of the chat's turns.
    let again = match (&records, &cases.again) {
        (Some(records), Some(desk)) => {
            let mut how = RunsConfig::new(records.again(), desk.config.clone())
                .with_limit_mb(records.limit_mb());
            if let Some(cases) = &keeper_of_cases {
                how = how.reading(records.handle(), cases);
            }
            if let Some(file) = &desk.config_file {
                how = how.config_file(file);
            }
            Some(RunsAgain::start(ai, how).await)
        }
        _ => None,
    };

    let sources = Arc::new(Sources {
        ai: ai.clone(),
        chat: session.clone(),
        screen: screen.clone(),
        records,
        memory: memory.is_some(),
        agents,
        runs_as,
        place,
        keeper,
        asking: tokio::sync::Mutex::new(()),
    });
    // A cap that outlives the process can be partly spent already.
    screen
        .send(Spent {
            spend: sources.spend().await,
            plans: sources.plans().await,
        })
        .await;
    let (leaving, left) = watch::channel(());
    let watching = project
        .map(|side| project::watch(Arc::clone(&sources), side, left.clone()))
        .map(|watching| screen.tracker().spawn(watching));
    let telling = screen.tracker().spawn(tell(Arc::clone(&sources), left));
    let chat = Chat {
        conv,
        ai,
        cases,
        again: again.as_ref(),
        keeper_of_cases: keeper_of_cases.as_ref(),
        sources: &sources,
    };
    let (went_back, is_ended) = tokio::select! {
        went_back = chat.run(&mut heard) => (went_back, false),
        () = chat_is_ended() => (None, true),
    };
    let is_cut_off = is_ended || *lost.borrow();

    if let Some(ticking) = ticking {
        ticking.cancel();
    }
    let _ = outbox.stop().await;
    // What runs is stopped and saved, and how the chat was left is drawn.
    let last = on_screen.close(is_cut_off).await;
    drop(presence);
    drop(leaving);
    if let Some(watching) = watching {
        if let Err(error) = watching.await {
            tracing::warn!(%error, "how the project was left was not drawn");
        }
    }
    if let Err(error) = telling.await {
        tracing::warn!(%error, "how the chat was left was not all drawn");
    }
    drop(keep_open);
    for helper in [&keeper_of_cases, &again].into_iter().flatten() {
        let _ = helper.stop().await;
    }
    let _ = files.stop().await;
    let _ = clipboard.stop().await;
    // The reply means the rows are off the terminal. A screen that has
    // stopped has nothing on it to take off.
    let _ = screen.ask(Close).await;
    let _ = screen.stop().await;
    // After the screen, which tells it what was sent. It writes what it was
    // told before it stops.
    if let Some(writer) = writer {
        writer.stop().await;
    }
    if let Some(attention) = attention {
        let _ = attention.handle().stop().await;
    }
    drop(mode);
    if is_cut_off {
        return Ok(super::was_cut_off(&others, &last).await);
    }
    let Some(went) = went_back else {
        return super::left(&others, &last).await;
    };
    let _ = others.stop().await;
    if let Some(why) = super::not_saved(&last) {
        return Err(ActonAIError::prompt_failed(why));
    }
    Ok(Left::WentBack {
        went: Box::new(went),
        settings: last.settings.own,
    })
}

/// What the shell says has come. Leaves what there is to send.
fn from_shell(actor: &mut ManagedActor<Started, LiveScreen>, said: FromShell) -> Mail {
    let own = actor.handle().clone();
    let now = actor.model.clock.now();
    actor.model.to_show.push_back(said);
    actor.model.catch_up(now);
    actor.model.mail(&own)
}

fn handle_messages(screen: &mut ManagedActor<Idle, LiveScreen>) {
    screen.mutate_on::<Input>(|actor, ctx| {
        let own = actor.handle().clone();
        let model = &mut actor.model;
        if model.not_fresh.is_some() && model.screen.is_asking() {
            let events = ctx.message().events.iter();
            let events = events.filter(|(event, _)| !may_answer(event));
            model.screen.input(&events.cloned().collect::<Vec<_>>());
        } else {
            model.screen.input(&ctx.message().events);
        }
        let events = ctx.message().events.iter();
        model
            .happened
            .extend(events.filter_map(|(event, _)| said_of_the_person(event)));
        model.painter.resized(
            model.screen.width(),
            model.screen.height(),
            ctx.message().cursor_row.map(usize::from),
        );
        // The list shows what is known, and is drawn again if the look finds
        // something else.
        if let Some(skills) = model.screen.looks_for_skills() {
            own.tracker().spawn(async move { skills.look().await });
        }
        if model.screen.is_asking() {
            // The end of a burst can stay unread in the terminal until the
            // next key arrives, and would then come in with the person's
            // answer. While a question is up nothing typed is kept anyway.
            model.throw_away_typed();
        }
        Reply::pending(model.mail(&own).send())
    });
    // The project's files that match what is typed after an `@`.
    screen.mutate_on::<FilesFound>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.files_found(ctx.message().clone(), now);
        Reply::pending(actor.model.mail(&own).send())
    });
    // What a paste stands for, when it may be a dropped picture.
    screen.mutate_on::<PasteRead>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.paste_read(ctx.message(), now);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<CopiedRead>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.copied_read(&ctx.message().0, now);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on_sync::<TypedIsFresh>(|actor, ctx| {
        if actor.model.not_fresh == Some(ctx.message().0) {
            actor.model.not_fresh = None;
        }
    });
    screen.mutate_on_sync::<ToTerminal>(|actor, ctx| {
        actor.model.painter.send_code(&ctx.message().0);
    });
    screen.mutate_on_sync::<TerminalLost>(|actor, _ctx| {
        // Nobody is left to answer, and the loop is not to wait for it.
        actor.model.about_files.clear();
        actor.model.lost.send_replace(true);
        actor.model.signal(Signal::Quit);
    });
    screen.mutate_on::<Tick>(|actor, _ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        let is_due = actor.model.unsent_at.is_some_and(|at| at <= now);
        let mail = if actor.model.screen.tick(now) || is_due {
            actor.model.mail(&own)
        } else {
            Mail::default()
        };
        Reply::pending(mail.send())
    });

    screen.mutate_on::<Working>(|actor, _ctx| {
        let own = actor.handle().clone();
        actor.model.screen.work_began();
        actor.model.happened.push(Happened::WorkBegan);
        Reply::pending(actor.model.mail(&own).send())
    });
    // How the chat stands, whenever it changes.
    screen.mutate_on::<Seen>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.to_see.push_back(ctx.message().0.clone());
        actor.model.catch_up(now);
        Reply::pending(actor.model.mail(&own).send())
    });
    // The view says the same and is what the screen goes by.
    screen.mutate_on_sync::<YourTurn>(|_, _| {});
    screen.mutate_on::<Arrived>(|actor, _| {
        let own = actor.handle().clone();
        actor.model.screen.arrived();
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on_sync::<AboutPictures>(|actor, ctx| {
        let AboutPictures { row, text, lines } = ctx.message().clone();
        actor.model.screen.about_pictures(row, text, lines);
    });
    screen.mutate_on::<Refused>(|actor, ctx| {
        let own = actor.handle().clone();
        let Refused { row, lines, copied } = ctx.message().clone();
        let now = actor.model.clock.now();
        let screen = &mut actor.model.screen;
        screen.not_taken(row.as_ref(), lines, copied, now);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on_sync::<Spent>(|actor, ctx| {
        let Spent { spend, plans } = ctx.message().clone();
        actor.model.screen.spent(spend);
        actor.model.screen.plans(plans);
        actor.model.settle();
    });
    screen.mutate_on_sync::<Reopened>(|actor, ctx| {
        actor.model.screen.reopened(&ctx.message().last);
        actor.model.settle();
    });
    screen.mutate_on_sync::<Say>(|actor, ctx| {
        actor.model.screen.say(ctx.message().lines.clone());
        actor.model.settle();
    });
    screen.mutate_on::<ShowPlaces>(|actor, ctx| {
        let own = actor.handle().clone();
        actor
            .model
            .screen
            .places_found(ctx.message().places.clone());
        let mail = actor.model.mail(&own);
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            mail.send().await;
            reply.send(PlacesShown).await;
        })
    });
    screen.mutate_on::<WentBack>(|actor, ctx| {
        let own = actor.handle().clone();
        if actor.model.screen.went_back(ctx.message()) {
            actor
                .model
                .signal(Signal::WentBack(Box::new(ctx.message().clone())));
        }
        Reply::pending(actor.model.mail(&own).send())
    });
    // `/sessions` and `/new`: what became of each request comes back in the
    // same way.
    screen.mutate_on::<ChatsFound>(|actor, ctx| {
        let own = actor.handle().clone();
        actor.model.screen.chats_found(ctx.message());
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<ChatGuarded>(|actor, ctx| {
        if ctx.message().held {
            return Reply::ready();
        }
        let own = actor.handle().clone();
        actor.model.screen.not_guarded(Instant::now());
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<OthersTyped>(|actor, ctx| {
        let own = actor.handle().clone();
        actor.model.screen.others_typed(ctx.message());
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<AnotherReady>(|actor, ctx| {
        let own = actor.handle().clone();
        let AnotherReady { asked, result } = ctx.message().clone();
        actor.model.screen.another_ready(asked, result);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<Agreed>(|actor, ctx| {
        let own = actor.handle().clone();
        let Agreed { asked, to } = ctx.message().clone();
        match to {
            // The other chat is taken once this one is closed.
            AgreedTo::It => actor.model.signal(Signal::Quit),
            AgreedTo::Elsewhere(ready) => actor.model.screen.another_ready(asked, Ok(ready)),
            AgreedTo::Nothing(why) => actor.model.screen.another_ready(asked, Err(why)),
        }
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<CameBack>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        actor.model.screen.came_back(&ctx.message().went, now);
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<WasNotSent>(|actor, ctx| {
        let own = actor.handle().clone();
        let model = &mut actor.model;
        let now = model.clock.now();
        model.screen.bring_back(&ctx.message().saved, now);
        // It is on the disk like that.
        model.unsent = model.screen.unsent();
        Reply::pending(model.mail(&own).send())
    });
    // `/settings`: the screen asks the keeper and goes on. The sheet, or
    // what became of a change, comes back as a message of its own.
    screen.mutate_on::<Settings>(|actor, ctx| {
        let own = actor.handle().clone();
        let ask = settings_view::parse(&ctx.message().arguments);
        actor.model.screen.settings_asked(ask);
        let mail = actor.model.mail(&own);
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            mail.send().await;
            reply.send(SettingsAsked).await;
        })
    });
    screen.mutate_on::<Sheet>(|actor, ctx| {
        let own = actor.handle().clone();
        let open = actor.model.opening.take();
        actor
            .model
            .screen
            .settings_shown(ctx.message().clone(), open.as_deref());
        Reply::pending(actor.model.mail(&own).send())
    });
    // What a provider's service has, for the list of providers.
    screen.mutate_on_sync::<ProviderModels>(|actor, ctx| {
        let desk = actor.model.settings.as_ref();
        let Some(ai) = desk.and_then(|desk| desk.ai.as_ref()) else {
            return;
        };
        let offer = Offer::of(ctx.message(), &ai.providers(), EventTime::wall_clock());
        actor.model.screen.models_offered(&offer);
        actor.model.settle();
    });
    screen.mutate_on::<Outcome>(|actor, ctx| {
        let own = actor.handle().clone();
        actor.model.screen.settings_outcome(ctx.message());
        Reply::pending(actor.model.mail(&own).send())
    });
    // The status row says how calls are approved. It follows the setting
    // as announced, whoever changed it.
    screen.mutate_on_sync::<SettingChanged>(|actor, ctx| {
        let changed = ctx.message();
        let Some(desk) = &actor.model.settings else {
            return;
        };
        if changed.in_effect && changed.key == "default_provider" {
            let model = desk
                .ai
                .as_ref()
                .zip(changed.value.as_deref())
                .and_then(|(ai, provider)| super::who_answers(ai, provider));
            // The row names a plan by the provider that answers.
            if let Some(provider) = &changed.value {
                actor.model.screen.provider_changed(provider.clone());
            }
            if let Some(model) = model {
                actor.model.screen.model_changed(model);
            }
            if changed.value.is_some() {
                actor.model.settle();
            }
            return;
        }
        if changed.in_effect && changed.key == "budget.total_usd" {
            let cap = changed.value.as_deref().and_then(|cap| cap.parse().ok());
            actor.model.screen.cap_changed(cap);
            actor.model.settle();
            return;
        }
        if changed.in_effect && changed.key.starts_with("budget.providers.") {
            actor.model.screen.provider_caps_changed();
            actor.model.settle();
            return;
        }
        if !(changed.in_effect && changed.key == "cli.approval") {
            return;
        }
        let Some(Ok(mode)) = changed.value.as_deref().map(str::parse) else {
            return;
        };
        let safety = super::safety_summary(desk.sandboxed, mode, desk.allowlist);
        let short = super::safety_in_short(desk.sandboxed, mode, desk.allowlist);
        actor.model.screen.safety_changed(safety, short);
        actor.model.settle();
    });
    // The screen reads the skills as it draws them.
    screen.mutate_on_sync::<SkillsChanged>(|actor, _| actor.model.settle());
    screen.mutate_on_sync::<FileNews>(|actor, ctx| {
        let lines = settings_view::file_lines(ctx.message());
        actor.model.screen.say(lines);
        actor.model.settle();
    });
    screen.mutate_on_sync::<ConfigFileInvalid>(|actor, ctx| {
        let lines = settings_view::unusable_lines(ctx.message());
        actor.model.screen.say(lines);
        actor.model.settle();
    });
    screen.mutate_on::<Close>(|actor, ctx| {
        actor.model.painter.close();
        actor.model.painter.flush();
        let reply = ctx.reply_envelope();
        let unsent = actor.model.changed_unsent(true);
        let mail = Mail {
            unsent: actor.model.writer.clone().zip(unsent),
            ..Mail::default()
        };
        Reply::pending(async move {
            mail.send().await;
            reply.send(Closed).await;
        })
    });

    screen.mutate_on_sync::<LLMStreamStart>(|actor, _ctx| {
        actor.model.engine_says(FromEngine::RoundStarted);
    });
    screen.mutate_on_sync::<TurnLifecycle>(|actor, ctx| {
        let event = FromEngine::Lifecycle(ctx.message().clone());
        actor.model.engine_says(event);
    });
    screen.mutate_on_sync::<LLMStreamEnd>(|actor, ctx| {
        let usage = &ctx.message().usage;
        let sent = usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens;
        let written = usage.output_tokens;
        let ended = FromEngine::RoundEnded { sent, written };
        actor.model.engine_says(ended);
    });
    screen.mutate_on_sync::<LLMStreamToolResult>(|actor, ctx| {
        let result = FromEngine::ToolResult(ctx.message().clone());
        actor.model.engine_says(result);
    });
    screen.mutate_on_sync::<PlanUpdated>(|actor, ctx| {
        actor.model.screen.plan_updated(&ctx.message().plan);
        actor.model.settle();
    });

    // A command of the person's own, as the shell reports it.
    screen.mutate_on::<CommandStarted>(|actor, ctx| {
        let started = FromShell::Started(ctx.message().clone());
        Reply::pending(from_shell(actor, started).send())
    });
    screen.mutate_on::<CommandPrinted>(|actor, ctx| {
        let shown = OutputShown {
            id: ctx.message().id.clone(),
        };
        let mail = from_shell(actor, FromShell::Printed(ctx.message().clone()));
        // The shell sends no more of the output until it hears that this
        // is shown. A command that prints without end is then read no
        // faster than the terminal takes it, and a key is never far behind
        // its output in this mailbox.
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            mail.send().await;
            reply.send(shown).await;
        })
    });
    screen.mutate_on::<CommandEnded>(|actor, ctx| {
        let ended = FromShell::Ended(ctx.message().clone());
        Reply::pending(from_shell(actor, ended).send())
    });

    // Asked before a turn. No call waits meanwhile.
    screen.mutate_on::<AskAboutFile>(|actor, ctx| {
        let own = actor.handle().clone();
        let AskAboutFile {
            question,
            over,
            leash,
        } = ctx.message().clone();
        actor.model.throw_away_typed();
        actor.model.files_asked += 1;
        // Clear of the approval desk's tickets, which count up from the
        // bottom, and the model's proposals, which count down from the top.
        let ticket = u64::MAX / 2 + actor.model.files_asked;
        actor.model.about_files.insert(ticket, over);
        actor
            .model
            .screen
            .asked_file(ticket, &question, actor.model.clock.now());
        actor.model.happened.push(Happened::Asked(ticket));
        watch_leash(&own, ticket, leash, actor.model.closed.clone());
        Reply::pending(actor.model.mail(&own).send())
    });
    screen.mutate_on::<Withdrawn>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        let ticket = ctx.message().ticket;
        // Nobody waits for this answer any more.
        actor.model.about_files.remove(&ticket);
        actor.model.screen.withdrawn(ticket, now);
        Reply::pending(actor.model.mail(&own).send())
    });

    screen.mutate_on::<ProjectIs>(|actor, ctx| {
        let own = actor.handle().clone();
        let now = actor.model.clock.now();
        let project = ctx.message().0.clone();
        let tasks = project.view.tasks.iter();
        let chats = tasks.filter_map(|one| {
            let runs = one.runs.as_ref()?;
            Some((one.task.number, runs.session.clone()))
        });
        actor.model.of_tasks = chats.collect();
        for ticket in actor.model.screen.project_is(project, now) {
            actor.model.throw_away_typed();
            actor.model.happened.push(Happened::Asked(ticket));
        }
        Reply::pending(actor.model.mail(&own).send())
    });

    // The person is wanted, or the chat stands differently. Neither moves
    // the cursor or changes a row.
    screen.mutate_on_sync::<Notice>(|actor, ctx| {
        let model = &mut actor.model;
        if let Some((_, calling)) = &model.calling {
            model.painter.send_code(&calling.call(ctx.message().about));
        }
    });
    screen.mutate_on_sync::<StandingChanged>(|actor, ctx| {
        let model = &mut actor.model;
        if let Some((_, calling)) = &model.calling {
            let title = calling.title(ctx.message().standing);
            model.painter.send_code(&title);
        }
    });
}

/// What an event from the terminal says about where the person is.
const fn said_of_the_person(event: &Event) -> Option<Happened> {
    match event {
        Event::FocusGained => Some(Happened::Presence(Presence::Here)),
        Event::FocusLost => Some(Happened::Presence(Presence::Away)),
        Event::Key(_) | Event::Paste(_) => Some(Happened::Typed),
        _ => None,
    }
}

/// How a command of the person's own ended.
const fn how_it_ended(ending: &Ending) -> WorkEnd {
    match ending {
        Ending::Exited(Some(0)) => WorkEnd::Finished,
        Ending::Stopped => WorkEnd::Stopped,
        _ => WorkEnd::Failed,
    }
}

/// Takes a question down when the call it is about is abandoned, as a
/// stopped turn does.
fn watch_leash(
    screen: &ActorHandle,
    ticket: u64,
    mut leash: watch::Receiver<()>,
    closed: Option<watch::Receiver<()>>,
) {
    let handle = screen.clone();
    screen.tracker().spawn(async move {
        let abandoned = async {
            let _ = leash.changed().await;
        };
        match closed {
            Some(mut closed) => {
                tokio::select! {
                    () = abandoned => {}
                    _ = closed.changed() => return,
                }
            }
            None => abandoned.await,
        }
        handle.send(Withdrawn { ticket }).await;
    });
}

/// Where the loop goes after a command.
enum Next {
    /// On to the next one.
    Go,
    /// Out of the chat.
    Leave,
}

/// The loop that does the commands of the chat's own.
struct Chat<'a> {
    conv: &'a Conversation,
    ai: &'a ActonAI,
    /// The open chat, and all there is to know around it.
    sources: &'a Sources,
    /// Where `/case` keeps cases, and how.
    cases: super::CaseDesk,
    /// The actor that keeps turns as cases, when turns are recorded.
    keeper_of_cases: Option<&'a ActorHandle>,
    /// The actor that runs a turn again, when turns are recorded.
    again: Option<&'a ActorHandle>,
}

/// What the loop carries from one command to the next.
#[derive(Default)]
struct Carried {
    /// What `/case` last proposed, and for which turn. `/case keep` means
    /// the last turn, so a later turn makes it stale.
    proposed: Option<(TurnId, CheckId)>,
    /// The turn `/context` last showed, which its `earlier` and `later` go
    /// on from, and the last turn there was then: after another one they
    /// start from the last turn again. `None` for the last one.
    looked_at: Option<(TurnId, Option<TurnId>)>,
    /// Runs `/again` has described and not started. `/again go` starts
    /// them.
    again: Option<RunPlan>,
}

/// A check as a person writes it.
fn as_json(expect: &Expect) -> String {
    serde_json::to_string(expect).unwrap_or_default()
}

/// What `plan` would do, with the check as a person writes it. `dataset` is
/// the file the chat adds its cases to.
async fn brief_of(plan: &RunPlan, dataset: &std::path::Path) -> Vec<Line> {
    let check = plan.expect.as_ref().map(as_json);
    let found = plan.cases_file(dataset).await;
    let cases = dataset.file_name().filter(|_| found == CasesFile::There);
    let cases = cases.map(|name| name.to_string_lossy());
    super::again::brief(plan, check.as_deref(), cases.as_deref())
}

/// How many of the tool calls a case carries are listed.
const CALLS_LISTED: usize = 8;

/// A proposed case, with what the person needs to know before they keep it
/// and how to do that.
fn shown(proposal: &Proposal) -> Vec<Line> {
    let mut lines = vec![
        Line::dim("    case     ").with(Tone::Plain, proposal.name.clone()),
        Line::dim("    check    ").with(Tone::Plain, as_json(&proposal.expect)),
    ];
    if proposal.failures.is_empty() {
        lines.push(Line::dim("             this turn's answer passes it"));
    } else {
        lines.push(Line::dim("             this turn's answer fails it:"));
        let failures = proposal.failures.iter();
        lines.extend(failures.map(|failure| Line::dim(format!("             {failure}"))));
    }
    let carries = &proposal.carries;
    if !carries.is_empty() {
        let bytes = carries.iter().map(|call| call.bytes).sum();
        let calls = match carries.len() {
            1 => "1 earlier tool call".to_string(),
            count => format!("{count} earlier tool calls"),
        };
        lines.push(Line::dim("    carries  ").with(
            Tone::Plain,
            format!("{calls} with what they returned, {}", size(bytes)),
        ));
        for call in carries.iter().take(CALLS_LISTED) {
            let what = super::text::truncate(&call.headline.text, 48);
            lines.push(Line::dim(format!(
                "               {}  {what}  {}",
                call.tool,
                size(call.bytes)
            )));
        }
        if let Some(more @ 1..) = carries.len().checked_sub(CALLS_LISTED) {
            lines.push(Line::dim(format!("               and {more} more")));
        }
        if proposal.results_replaced > 0 {
            let said = replaced(proposal.results_replaced);
            lines.push(Line::dim(format!("             {said}")));
        }
        lines.push(Line::dim(
            "             They go into cases.jsonl. Read them there before you share it.",
        ));
    }
    if let Some(told) = told_besides(&proposal.told) {
        lines.push(Line::dim("    holds    ").with(Tone::Plain, format!("{told} too")));
    }
    if proposal.usage != crate::messages::Usage::default() {
        lines.push(Line::dim(format!(
            "    asked    {} · counted in what you have spent",
            super::receipt::tokens(&proposal.usage)
        )));
    }
    let keep = Line::dim("  Keep it with ").with(Tone::Accent, "/case keep");
    if carries.is_empty() {
        lines.push(keep.with(
            Tone::Dim,
            ", or write your own: /case {\"contains\": \"…\"}",
        ));
    } else {
        lines.push(
            keep.with(Tone::Dim, ", or ")
                .with(Tone::Accent, "/case keep calls")
                .with(
                    Tone::Dim,
                    " without the results; what the calls wrote stays in",
                ),
        );
        lines.push(Line::dim(
            "  Or write your own check: /case {\"contains\": \"…\"}",
        ));
    }
    lines
}

/// Why `/case` kept nothing.
fn not_kept(why: &CasesErrorKind) -> String {
    match why {
        CasesErrorKind::NoCase(why) => format!("The last turn makes no case: {why}."),
        CasesErrorKind::BadCheck(
            why @ CaseError {
                kind: CaseErrorKind::NotChecks { .. },
                ..
            },
        ) => format!("The case was not kept: the case is not one `eval` can run: {why}"),
        why => format!("The case was not kept: {why}"),
    }
}

impl Chat<'_> {
    /// Returns what became of going back, when the chat has to be opened
    /// again for it.
    async fn run(&self, heard: &mut mpsc::Receiver<Signal>) -> Option<WentBack> {
        let mut carried = Carried::default();
        loop {
            let (row, text) = match heard.recv().await {
                Some(Signal::Errand { row, text }) => (row, text),
                // Nothing of the chat's own is running to stop.
                Some(Signal::Interrupt) => continue,
                Some(Signal::WentBack(went)) => return Some(*went),
                Some(Signal::Quit) | None => return None,
            };
            let next = self.errand(&text, heard, &mut carried).await;
            if matches!(next, Next::Leave) {
                return None;
            }
            if let Some(chat) = self.sources.chat.running().await {
                chat.send(ErrandOver { row }).await;
            }
        }
    }

    /// Does one command of the chat's own.
    async fn errand(
        &self,
        text: &str,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
    ) -> Next {
        let mut leaving = false;
        let lines = match slash::parse(text.trim()) {
            slash::SlashAction::Retry => self.retry().await,
            slash::SlashAction::Back => self.back().await,
            slash::SlashAction::Help => help(&Skills::of(self.ai), self.sources.place),
            slash::SlashAction::Clear => vec![self.clear().await],
            slash::SlashAction::History => {
                history_lines(&self.sources.chat.view().rows, &self.conv.history())
            }
            action @ (slash::SlashAction::Settings(_) | slash::SlashAction::Model(_)) => {
                if self.sources.keeper.is_some() {
                    let arguments = slash::settings_arguments(&action);
                    // The answer means that what waits stays where it is
                    // until the person is done there.
                    let _ = self.sources.screen.ask(Settings { arguments }).await;
                    Vec::new()
                } else {
                    vec![Line::dim("  This chat has no settings to show.")]
                }
            }
            slash::SlashAction::Receipt => self.receipt().await,
            slash::SlashAction::Case(rest) => self.case(rest, heard, carried, &mut leaving).await,
            slash::SlashAction::Again(rest) => self.again(rest, heard, carried, &mut leaving).await,
            slash::SlashAction::Context(rest) => self.context(rest, carried).await,
            slash::SlashAction::Login => {
                let lines = self.login(heard, &mut leaving).await;
                self.tell_settings_who_is_signed_in().await;
                lines
            }
            slash::SlashAction::Logout => {
                let lines = self.logout().await;
                self.tell_settings_who_is_signed_in().await;
                lines
            }
            slash::SlashAction::TakesNothing(usage) => {
                vec![Line::plain("  ").with(Tone::Dim, usage)]
            }
            slash::SlashAction::Agents => self.agents().await,
            slash::SlashAction::Agent(rest) => self.agent(rest).await,
            slash::SlashAction::Exit => return Next::Leave,
            slash::SlashAction::Unknown(name) if name.starts_with("/skill:") => {
                vec![Line::plain("  ").with(Tone::Bad, "✗").with(
                    Tone::Plain,
                    format!(
                        " There is no skill {}.",
                        make_safe(&name["/skill:".len()..])
                    ),
                )]
            }
            slash::SlashAction::Unknown(name) => vec![Line::plain("  ")
                .with(Tone::Bad, "✗")
                .with(Tone::Plain, format!(" {name} is not a command. "))
                .with(Tone::Dim, "/help lists them.")],
            // Only a command of the chat's own gets here, and the screen does
            // these itself.
            slash::SlashAction::NotSlash
            | slash::SlashAction::Sessions(_)
            | slash::SlashAction::Plan(_)
            | slash::SlashAction::Paste(_)
            | slash::SlashAction::Tasks(_)
            | slash::SlashAction::Stop(_)
            | slash::SlashAction::Limit(_)
            | slash::SlashAction::New => Vec::new(),
        };
        if !lines.is_empty() {
            self.say(lines).await;
        }
        if leaving {
            Next::Leave
        } else {
            Next::Go
        }
    }

    /// `/retry`: puts the last question to the model again. That ends the
    /// command.
    async fn retry(&self) -> Vec<Line> {
        let chat = self.sources.chat.running().await;
        match chat.filter(|_| self.sources.chat.view().retry().is_some()) {
            Some(chat) => {
                chat.send(TryAgain).await;
                Vec::new()
            }
            None => vec![Line::dim("  There is no message to send again.")],
        }
    }

    /// `/back`: shows where the chat can go back to.
    async fn back(&self) -> Vec<Line> {
        let found = match self.sources.chat.running().await {
            Some(chat) => chat.ask(WhereTo).await.ok(),
            None => None,
        };
        let Some(PlacesFound { places }) = found else {
            return vec![refused("The chat did not answer.".to_string())];
        };
        // What waits stays where it is until the person is done there.
        let _ = self.sources.screen.ask(ShowPlaces { places }).await;
        Vec::new()
    }

    /// `/clear`: the model starts from an empty conversation.
    async fn clear(&self) -> Line {
        let cleared = match self.sources.chat.running().await {
            Some(chat) => chat.ask(Clear).await.is_ok_and(|cleared| cleared.done),
            None => false,
        };
        // The database keeps the earlier messages; deleting them would be a
        // surprise. New ones start afresh.
        if cleared {
            Line::dim("  The model starts from an empty conversation. Earlier messages stay saved.")
        } else {
            refused("The chat could not start again. It goes on as it was.".to_string())
        }
    }

    async fn receipt(&self) -> Vec<Line> {
        let sources = self.sources;
        match sources.receipt().await {
            Some(receipt) => receipt.lines(&sources.spend().await, &sources.plans().await),
            None if sources.records.is_some() => {
                vec![Line::dim(
                    "  No turn of this conversation is on record yet.",
                )]
            }
            None => vec![Line::dim(
                "  Turns are not recorded: record_chat is off under [cli] in your config.",
            )],
        }
    }

    /// `/agents`: asks about the project's instruction files again, those
    /// the person has answered about included.
    async fn agents(&self) -> Vec<Line> {
        let skills = Skills::of(self.ai);
        skills.look().await;
        let theirs = skills.of_project();
        let said = match &self.sources.agents {
            None => vec![Line::dim(format!("  {NOT_USED}"))],
            Some(desk) => match desk.all().await {
                Ok(files) if files.is_empty() && theirs.is_empty() => {
                    vec![Line::dim(format!("  {NO_FILES}"))]
                }
                Ok(files) => {
                    self.sources.ask_again(desk, files).await;
                    Vec::new()
                }
                Err(why) => vec![refused(why)],
            },
        };
        self.sources.ask_about_skills(&skills, theirs).await;
        said
    }

    /// `/agent`: who this chat can run as, or another one from here on.
    async fn agent(&self, rest: &str) -> Vec<Line> {
        let sources = self.sources;
        // Another question may be on its way.
        let _one = sources.asking.lock().await;
        let ask = |question| word_about(&sources.screen, question);
        let Some(runs_as) = &sources.runs_as else {
            return Vec::new();
        };
        let said = runs_as.told(rest, &sources.chat, self.ai, ask).await;
        said.into_iter()
            .map(|line| Line::dim(format!("  {line}")))
            .collect()
    }

    async fn say(&self, lines: Vec<Line>) {
        self.sources.say(lines).await;
    }

    /// `/again`: runs the conversation's last recorded turn several more
    /// times beside the chat, each on its own copy of the files, and says
    /// how the runs went. With `now` it also runs as often as this chat is
    /// set now, and the two are compared. Runs that need a yes are described
    /// first and started with `/again go`.
    async fn again(
        &self,
        rest: &str,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let (Some(records), Some(runs)) = (&self.sources.records, self.again) else {
            return vec![Line::dim(
                "  A turn is run again from its record, and turns are not recorded: \
                 record_chat is off under [cli] in your config.",
            )];
        };
        let Some(last) = records.last().await else {
            return vec![Line::dim(
                "  No turn of this conversation is on record yet.",
            )];
        };
        let waiting = carried.again.take().filter(|plan| plan.turn == last.turn);
        // `now` after the number, or alone.
        let (rest, compares) = match rest.strip_suffix("now") {
            Some(times) if times.is_empty() || times.ends_with(' ') => (times.trim_end(), true),
            _ => (rest, false),
        };
        let most = if compares { MOST_RUNS / 2 } else { MOST_RUNS };
        let (times, go) = match rest {
            "" => (USUAL_RUNS, None),
            "go" if !compares => match waiting {
                Some(plan) => (plan.times, Some(plan)),
                None => {
                    return vec![Line::dim(
                        "  No runs are waiting to start. /again 5 describes five.",
                    )]
                }
            },
            number => match number.parse::<usize>() {
                Ok(times) if (1..=most).contains(&times) => (times, None),
                _ => {
                    return vec![refused(format!(
                        "After /again comes how many runs, from 1 to {MOST_RUNS}, or go. With now \
                         after the number the turn also runs as this chat is set now, from 1 to {} \
                         times each.",
                        MOST_RUNS / 2
                    ))]
                }
            },
        };
        let described = go.is_some();
        let compares = compares || go.as_ref().is_some_and(|plan| plan.compared.is_some());
        // Asked for again before a start: what starts is what was shown.
        let now = if compares {
            match self.set_now().await {
                Ok(now) => Some(now),
                Err(why) => {
                    carried.again = go;
                    return vec![refused(why)];
                }
            }
        } else {
            None
        };
        let mut ask = PlanTurn::of(records.conversation().clone(), last.turn).times(times);
        ask.compared = now.clone();
        let plan = match go {
            Some(plan) => plan,
            None => match self.plan_runs(runs, ask.clone()).await {
                Ok(plan) => plan,
                Err(why) => return vec![refused(why)],
            },
        };
        let brief = brief_of(&plan, &self.cases.dataset).await;
        if !described && !plan.needs_yes.is_empty() {
            carried.again = Some(plan);
            return brief;
        }
        let begins = if described {
            vec![Line::dim(format!(
                "  Running, {} at a time. Ctrl+C stops the runs.",
                plan.at_once
            ))]
        } else {
            brief
        };

        // From here Ctrl+C stops the runs, and does not leave the chat.
        self.sources.screen.send(Working).await;
        let (ear, mut reports) = Ear::open(self.ai).await;
        let mut start =
            StartRuns::new(plan.batch.clone(), &ear).agreeing_to(plan.needs_yes.clone());
        start.set_as = now;
        let over = match runs.ask(start).await {
            Ok(RunsStarted { result: Ok(()), .. }) => {
                // Not before: a start can be refused.
                self.say(begins).await;
                self.until_over(runs, &plan, &mut reports, heard, leaving)
                    .await
            }
            Ok(RunsStarted {
                result: Err(why), ..
            }) if matches!(
                why.kind,
                AgainErrorKind::CheckChanged | AgainErrorKind::SetupChanged
            ) =>
            {
                let changed = match why.kind {
                    AgainErrorKind::CheckChanged => "The turn's check changed",
                    _ => "This chat's settings changed",
                };
                let _ = ear.stop().await;
                // What starts is what the person was shown.
                return match self.plan_runs(runs, ask).await {
                    Ok(plan) => {
                        let mut lines = vec![Line::dim(format!(
                            "  {changed} since, so nothing was started. This is what would run now:"
                        ))];
                        lines.extend(brief_of(&plan, &self.cases.dataset).await);
                        carried.again = Some(plan);
                        lines
                    }
                    Err(why) => vec![refused(why)],
                };
            }
            Ok(RunsStarted {
                result: Err(why), ..
            }) => Err(why.to_string()),
            Err(why) => Err(why.to_string()),
        };
        // It has nothing left to hear.
        let _ = ear.stop().await;
        // The runs' spend is on this chat's books.
        self.sources
            .screen
            .send(Spent {
                spend: self.sources.spend().await,
                plans: self.sources.plans().await,
            })
            .await;
        match over {
            Ok(over) => {
                let home = dirs::home_dir();
                let mut lines =
                    super::again::summary(&over, plan.expect.is_some(), compares, home.as_deref());
                let limit = self
                    .sources
                    .records
                    .as_ref()
                    .map_or(0, ChatRecords::limit_mb);
                let made_room = turn_shelf::said_of_runs(over.removed, over.removed_bytes, limit);
                lines.extend(made_room.map(|said| Line::dim(format!("  {said}"))));
                lines
            }
            Err(why) => vec![refused(format!("The runs did not finish: {why}"))],
        }
    }

    /// How this chat is set now, for runs that are sent the turn that way.
    /// A file that waits for the person's word is asked about first, as it is
    /// before a message: their answer decides what is sent.
    async fn set_now(&self) -> Result<SentWith, String> {
        self.sources.settle_files().await;
        let unsaid = |why: String| format!("The chat's settings could not be read: {why}");
        let chat = self.sources.chat.running().await;
        let chat = chat.ok_or_else(|| unsaid("the chat has ended".to_string()))?;
        let said = chat.ask(NextIsSentWith).await;
        let said = said.map_err(|error| unsaid(error.to_string()))?;
        said.result.map_err(|why| unsaid(why.to_string()))
    }

    /// Has the runs that were asked for planned, or says why there are none.
    async fn plan_runs(&self, runs: &ActorHandle, ask: PlanTurn) -> Result<RunPlan, String> {
        let system = self
            .cases
            .again
            .as_ref()
            .and_then(|desk| desk.config.cli.as_ref()?.default_system_prompt.clone())
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        // Trying the sandbox takes a copy of the files, which can take a
        // while in a large repository.
        let planned = runs.ask_with_timeout(ask.system_if_missing(system), PLANNING);
        match planned.await {
            Ok(planned) => planned.result.map_err(|why| match why.kind {
                AgainErrorKind::NothingDiffers => "This chat is set as it was for this turn, \
                                                       so there is nothing to compare. /again \
                                                       runs the turn as it was."
                    .to_string(),
                // It changed after the question about it.
                AgainErrorKind::FilesWait { .. } => {
                    format!("Nothing was planned: {why}. The same command asks.")
                }
                _ => format!("This turn cannot be run again: {why}"),
            }),
            Err(why) => Err(format!("The runs could not be planned: {why}")),
        }
    }

    /// Shows each run as it ends, and stops them all when the person says
    /// so. Returns what they came to.
    async fn until_over(
        &self,
        runs: &ActorHandle,
        plan: &RunPlan,
        reports: &mut mpsc::UnboundedReceiver<Report>,
        heard: &mut mpsc::Receiver<Signal>,
        leaving: &mut bool,
    ) -> Result<RunsFinished, String> {
        let mut stopping = false;
        loop {
            tokio::select! {
                report = reports.recv() => match report {
                    Some(Report::Ran(run)) => {
                        let row = super::again::row(&run, plan.compared.is_some());
                        self.say(row).await;
                    }
                    Some(Report::Over(over)) => return Ok(over),
                    None => return Err("the chat is shutting down".to_string()),
                },
                signal = heard.recv(), if !stopping => {
                    match signal {
                        Some(Signal::Interrupt) => {}
                        Some(Signal::Quit) | None => *leaving = true,
                        // None begins before this one is over.
                        Some(Signal::Errand { .. } | Signal::WentBack(_)) => continue,
                    }
                    stopping = true;
                    runs.send(StopRuns::new(plan.batch.clone())).await;
                }
            }
        }
    }

    /// `/context`: what a recorded turn's last request carried, led by what
    /// the model no longer has. The last turn, or the one before or after
    /// the turn that was shown. Read from the turns' records, so a chat that
    /// was taken up again shows them too.
    async fn context(&self, rest: &str, carried: &mut Carried) -> Vec<Line> {
        let Some(records) = &self.sources.records else {
            return vec![Line::dim(
                "  What the model was sent is read from a turn's record, and turns are not \
                 recorded: record_chat is off under [cli] in your config.",
            )];
        };
        // The turn that ended last, when it was in this sitting.
        let newest = self.sources.chat.view().last_turn;
        let newest = newest.as_ref().map(|last| last.turn.clone());
        let shown = carried.looked_at.clone();
        let shown = shown.filter(|(_, then)| *then == newest);
        let shown = shown.map(|(shown, _)| shown);
        let (which, none) = match (rest, shown) {
            ("", _) | ("summary", None) => (
                Some(WhichTurn::Last),
                "  No turn of this conversation is on record yet.",
            ),
            ("summary", Some(shown)) => (Some(WhichTurn::This(shown)), ""),
            ("earlier", shown) => {
                let from = match shown {
                    Some(shown) => Some(shown),
                    None => records.context(WhichTurn::Last).await.map(|last| last.turn),
                };
                (
                    from.map(WhichTurn::Before),
                    "  No earlier turn of this conversation is on record.",
                )
            }
            ("later", shown) => (
                shown.map(WhichTurn::After),
                "  That was the last turn. There is no later one on record.",
            ),
            (other, _) => {
                return vec![refused(format!(
                    "/context takes nothing, `earlier`, `later` or `summary`, not `{other}`."
                ))]
            }
        };
        let at = match which {
            Some(which) => records.context(which).await,
            None => None,
        };
        let Some(at) = at else {
            return vec![Line::dim(none)];
        };
        carried.looked_at = Some((at.turn.clone(), newest));
        if rest == "summary" {
            super::context::summary_lines(&at)
        } else {
            super::context::lines(&at)
        }
    }

    /// `/case`: keeps the conversation's last recorded turn as a test
    /// case. With nothing after it the model is asked to propose the
    /// check, `keep` keeps what it proposed, and anything else is the
    /// checks as the person writes them. Returns what to say, and sets
    /// `leaving` when the person quit while the model was being asked.
    async fn case(
        &self,
        rest: &str,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let (Some(records), Some(cases)) = (&self.sources.records, self.keeper_of_cases) else {
            return vec![Line::dim(
                "  A case is made from a turn's record, and turns are not recorded: \
                 record_chat is off under [cli] in your config.",
            )];
        };
        let Some(StoredRecord { turn, .. }) = records.last().await else {
            return vec![Line::dim(
                "  No turn of this conversation is on record yet.",
            )];
        };
        let proposed = carried
            .proposed
            .as_ref()
            .filter(|(proposed_for, _)| *proposed_for == turn)
            .map(|(_, check)| check.clone());

        let kept = match (rest, proposed) {
            ("", _) => {
                let ask = ProposeCheck::for_turn(records.conversation().clone(), turn);
                return self.propose(cases, ask, heard, carried, leaving).await;
            }
            // What a proposal carries was shown with it.
            ("keep", Some(check)) => {
                let keep = KeepCheck::new(check).earlier_calls(EarlierCalls::Keep);
                cases.ask(keep).await
            }
            ("keep calls", Some(check)) => {
                let keep = KeepCheck::new(check).earlier_calls(EarlierCalls::WithoutResults);
                cases.ask(keep).await
            }
            ("keep" | "keep calls", None) => {
                return vec![Line::dim(
                    "  Nothing is proposed for the last turn. /case asks the model for a check.",
                )]
            }
            (written, _) => match serde_json::from_str::<serde_json::Value>(written) {
                Ok(expect) if expect.is_object() => {
                    let of = records.conversation().clone();
                    let keep = KeepWritten::for_turn(of, turn, expect);
                    cases.ask(keep).await
                }
                _ => {
                    return vec![refused(
                    "After /case comes nothing, keep, keep calls, or the checks as JSON, such as \
                         /case {\"contains\": \"5 days\"}"
                        .to_string(),
                )]
                }
            },
        };
        match kept.map(|kept| kept.result) {
            Ok(Ok(kept)) => {
                carried.proposed = None;
                notes(Some((&kept.dataset, &kept.case)), &kept.made)
                    .into_iter()
                    .map(|note| Line::dim(format!("  {note}")))
                    .collect()
            }
            Ok(Err(CasesError {
                kind: CasesErrorKind::CarriesCalls(proposal),
                ..
            })) => {
                let mut lines = vec![Line::dim(
                    "  Nothing is written yet. Tools were called before this turn, and the case \
                     would hold what they were given and returned:",
                )];
                lines.extend(shown(&proposal));
                carried.proposed = Some((proposal.turn, proposal.check));
                lines
            }
            Ok(Err(why)) => vec![refused(not_kept(&why.kind))],
            Err(why) => vec![refused(format!("The case was not kept: {why}"))],
        }
    }

    /// Has the model propose what a case should check, and shows it. Esc or Ctrl+C skips the wait.
    async fn propose(
        &self,
        cases: &ActorHandle,
        ask: ProposeCheck,
        heard: &mut mpsc::Receiver<Signal>,
        carried: &mut Carried,
        leaving: &mut bool,
    ) -> Vec<Line> {
        let own_check = "  Write the check yourself: /case {\"contains\": \"…\"}";
        if !self.cases.suggest {
            return vec![
                Line::dim("  Suggestions are off (suggestions under [cli] in your config)."),
                Line::dim(own_check),
            ];
        }
        self.say(vec![Line::dim(
            "  Asking the model what a right answer must pass. Ctrl+C skips.",
        )])
        .await;

        // From here Ctrl+C stops the asking, and does not leave the chat.
        self.sources.screen.send(Working).await;
        let skip = SkipCheck::new(ask.conversation.clone()).only(ask.request.clone());
        let asking = cases.ask(ask);
        tokio::pin!(asking);
        let mut skipped = false;
        let proposed = loop {
            tokio::select! {
                proposed = &mut asking => break proposed,
                // The actor answers once the request has stopped.
                signal = heard.recv(), if !skipped => {
                    match signal {
                        Some(Signal::Interrupt) => {}
                        Some(Signal::Quit) | None => *leaving = true,
                        // None begins before this one is over.
                        Some(Signal::Errand { .. } | Signal::WentBack(_)) => continue,
                    }
                    skipped = true;
                    cases.send(skip.clone()).await;
                },
            }
        };

        let proposal = match proposed.map(|proposed| proposed.result) {
            Ok(Ok(proposal)) => proposal,
            Ok(Err(why)) => {
                let said = match why.kind {
                    CasesErrorKind::Skipped => Line::dim("  Skipped."),
                    kind @ CasesErrorKind::NoCase(_) => return vec![refused(not_kept(&kind))],
                    CasesErrorKind::NoCheck(error) => refused(match error.kind {
                        // A check `eval` cannot read is not offered.
                        SuggestionErrorKind::NotChecks { why } => {
                            format!("The model proposed a check eval does not know: {why}")
                        }
                        kind => format!("The model proposed no check: {kind}"),
                    }),
                    kind => refused(format!("The model was not asked: {kind}")),
                };
                return vec![said, Line::dim(own_check)];
            }
            Err(error) => {
                return vec![
                    refused(format!("The suggestion was lost: {error}")),
                    Line::dim(own_check),
                ];
            }
        };

        let lines = shown(&proposal);
        carried.proposed = Some((proposal.turn, proposal.check));
        lines
    }

    /// `/login`: signs the person in with ChatGPT without leaving the
    /// chat. The browser is theirs, so this waits for them, and Esc gives
    /// the attempt up.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    async fn login(&self, heard: &mut mpsc::Receiver<Signal>, leaving: &mut bool) -> Vec<Line> {
        use crate::chatgpt::ChatGptErrorKind as Kind;

        let Some(chatgpt) = self.ai.chatgpt() else {
            return vec![no_plan_here()];
        };
        if let Ok(status) = chatgpt.status().await {
            if status.can_use_plan() {
                let who = status
                    .account
                    .and_then(|account| account.email)
                    .unwrap_or_else(|| "your ChatGPT account".to_string());
                return vec![Line::dim(format!("  Already signed in as {who}. "))
                    .with(Tone::Accent, "/logout")
                    .with(Tone::Dim, " signs out.")];
            }
        }
        let sign_in = match chatgpt.begin_sign_in().await {
            Ok(sign_in) => sign_in,
            Err(error) => return vec![refused(format!("The sign-in could not start: {error}"))],
        };
        // The address goes to the screen and nowhere else: it is not
        // logged, because it names the account by its email.
        // `ACTON_AI_NO_BROWSER` is `login --no-browser` for the chat: for
        // a machine reached over SSH, whose browser is elsewhere.
        let opened = std::env::var_os("ACTON_AI_NO_BROWSER").is_none()
            && crate::cli::commands::login::open_browser(sign_in.url());
        // From here Esc gives the sign-in up, and does not leave the chat.
        // That holds before the words that say so are on the screen.
        self.sources.screen.send(Working).await;
        self.say(vec![
            Line::of(Tone::Strong, "  Continue with ChatGPT"),
            Line::dim(if opened {
                "  Your browser is opening OpenAI's sign-in page. If it does not, open this \
                 address:"
            } else {
                "  Open this address in a browser on this machine to sign in:"
            }),
            // On a row of its own and as an address, so that it reaches
            // the terminal in one piece and can be copied or clicked.
            Line::of(Tone::Link, sign_in.url()),
            Line::dim("  Waiting for you to finish in the browser. Esc cancels."),
        ])
        .await;

        let cancel = sign_in.canceller();
        let finished = sign_in.finished();
        tokio::pin!(finished);
        let mut stopping = false;
        let outcome = loop {
            tokio::select! {
                outcome = &mut finished => break outcome,
                signal = heard.recv(), if !stopping => match signal {
                    Some(Signal::Interrupt) => {
                        stopping = true;
                        cancel.cancel().await;
                    }
                    Some(Signal::Quit) | None => {
                        stopping = true;
                        *leaving = true;
                        cancel.cancel().await;
                    }
                    // None begins before this one is over.
                    Some(Signal::Errand { .. } | Signal::WentBack(_)) => {}
                },
            }
        };
        match outcome {
            Ok(account) if !account.plan_enabled => vec![refused(
                "You are signed in, but the sign-in does not include permission to use your \
                 ChatGPT plan. /login again and allow it."
                    .to_string(),
            )],
            Ok(account) => {
                chatgpt.mark_welcomed().await;
                let who = account.email.as_deref().unwrap_or("your ChatGPT account");
                vec![
                    Line::plain("  ")
                        .with(Tone::Good, "✓ ")
                        .with(Tone::Plain, format!("Signed in as {who}.")),
                    Line::dim(format!(
                        "    Requests on your plan count against its limits: {}",
                        crate::chatgpt::CHATGPT_USAGE_URL
                    )),
                ]
            }
            Err(error) => vec![match &error.kind {
                Kind::Cancelled => Line::dim("  The sign-in was cancelled. Nobody is signed in."),
                Kind::Declined => {
                    refused("You declined in the browser, so nobody is signed in.".to_string())
                }
                Kind::TimedOut => refused(
                    "Nobody finished the sign-in in the browser within five minutes, so nobody \
                     is signed in. /login starts again."
                        .to_string(),
                ),
                _ => refused(format!("The sign-in did not finish: {error}")),
            }],
        }
    }

    /// `/logout`: ends the sign-in on this machine and at OpenAI.
    #[cfg(any(feature = "tls-ring", feature = "fips"))]
    async fn logout(&self) -> Vec<Line> {
        let Some(chatgpt) = self.ai.chatgpt() else {
            return vec![no_plan_here()];
        };
        let out = match chatgpt.sign_out().await {
            Ok(out) => out,
            Err(error) => return vec![refused(format!("Signing out failed: {error}"))],
        };
        if !out.was_signed_in {
            return vec![Line::dim("  Nobody was signed in with ChatGPT.")];
        }
        let mut lines = vec![if out.revoked {
            Line::plain("  ").with(Tone::Good, "✓ ").with(
                Tone::Plain,
                "Signed out of ChatGPT. The sign-in is removed from this machine.",
            )
        } else {
            Line::plain(
                "  Signed out on this machine. OpenAI did not confirm that the session is over \
                 on its side: you can disconnect acton-ai in your ChatGPT settings.",
            )
        }];
        lines.push(
            Line::dim("    A provider on your plan cannot answer until you ")
                .with(Tone::Accent, "/login")
                .with(Tone::Dim, " again."),
        );
        lines
    }

    /// After a sign-in or a sign-out: the settings list says whether
    /// someone is signed in, and its keeper is told what is so now.
    async fn tell_settings_who_is_signed_in(&self) {
        #[cfg(any(feature = "tls-ring", feature = "fips"))]
        if let (Some(keeper), Some(chatgpt)) = (&self.sources.keeper, self.ai.chatgpt()) {
            if let Ok(status) = chatgpt.status().await {
                keeper
                    .send(crate::cli::settings::keeper::SignedIn {
                        signed_in: status.can_use_plan(),
                    })
                    .await;
            }
        }
    }

    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    async fn login(&self, _: &mut mpsc::Receiver<Signal>, _: &mut bool) -> Vec<Line> {
        vec![no_plan_here()]
    }

    #[cfg(not(any(feature = "tls-ring", feature = "fips")))]
    async fn logout(&self) -> Vec<Line> {
        vec![no_plan_here()]
    }
}

/// What `/login` and `/logout` say in a chat none of whose providers is a
/// ChatGPT plan: the sign-in is for those, and the command that adds one is
/// outside the chat.
fn no_plan_here() -> Line {
    Line::dim(format!(
        "  No provider of this chat uses a ChatGPT plan. Leave the chat and run `{} login \
         chatgpt`: it signs you in and adds one to your config.",
        crate::cli::program_name()
    ))
}

/// A line that says something was not done.
fn refused(why: String) -> Line {
    Line::plain("  ")
        .with(Tone::Bad, "✗ ")
        .with(Tone::Plain, why)
}

/// The room a command's output has on the screen, in columns and rows: the
/// window, less the two columns its lines are set in by and the one the
/// screen keeps free. The command lays its output out to fit.
fn room_for_output() -> (u16, u16) {
    let (columns, rows) = match crossterm::terminal::size() {
        Ok((columns, rows)) if columns > 0 && rows > 0 => (columns, rows),
        _ => (80, 24),
    };
    (columns.saturating_sub(3).max(20), rows)
}

/// Why a turn failed, in the words the same failure gets when it ends a
/// one-shot run, and how to send the message again.
fn failure_lines(failure: &ActonAIError, place: Place) -> Vec<Line> {
    let steps = failure.remedies();
    let steps = steps.iter().filter_map(step_here);
    let is_here =
        |(command, _): &(&str, &str)| slash::not_here(&slash::parse(command), place).is_none();
    let steps: Vec<_> = steps.filter(is_here).collect();
    let sent_nothing = failure.sent_nothing();
    let goes_on = failure.is_tool_rounds_exceeded();
    let failure = CliError::from(failure.clone());
    let mut lines = vec![Line::plain("  ")
        .with(Tone::Bad, "✗ ")
        .with(Tone::Strong, failure.to_string())];
    // The chat can do what the hint for a script names a command for.
    for (command, does) in &steps {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, *command)
                .with(Tone::Plain, format!(" {does}")),
        );
    }
    if sent_nothing {
        lines.push(Line::dim(format!("    {SENT_NOTHING}")));
    }
    if let Some(hint) = failure.hint().filter(|_| steps.is_empty()) {
        lines.push(Line::plain("    ").with(Tone::Plain, hint));
    }
    let (kept, retry) = if goes_on {
        ("What it did is kept", "goes on with it")
    } else {
        ("Your message is kept", "sends it again")
    };
    lines.push(
        Line::dim(format!("    {kept}. "))
            .with(Tone::Accent, "/retry")
            .with(Tone::Dim, format!(" {retry}.")),
    );
    lines
}

/// The command of this chat that takes the step, and what it does. `None`
/// for a step that is taken elsewhere, which the error says in words.
fn step_here(remedy: &Remedy) -> Option<(&'static str, &'static str)> {
    match remedy {
        Remedy::SignIn { .. } => Some(("/login", "signs you in, here.")),
        Remedy::RaiseCap { .. } => Some(("/settings", "shows the cap and raises it, here.")),
        Remedy::AllowMoreRounds { .. } => Some((
            "/settings",
            "changes `rounds`, how many a turn may take, here.",
        )),
        Remedy::PickModel { .. } => Some(("/model", "moves this chat to another of your models.")),
        Remedy::Shorten => Some(("/clear", "starts again, without the earlier messages.")),
        _ => None,
    }
}

fn help(skills: &Skills, place: Place) -> Vec<Line> {
    let mut lines = vec![Line::of(Tone::Strong, "  Commands")];
    for (name, what) in slash::commands(place) {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{name:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines.extend(skills.help());
    lines.push(Line::new());
    lines.push(Line::of(Tone::Strong, "  Your own commands"));
    for (name, what) in [
        (
            "!command",
            "run it yourself in the chat's working directory: no sandbox, no approval",
        ),
        (
            "",
            "the model reads the command and its output with your next message",
        ),
        ("Esc, Ctrl+C", "stop it and everything it started"),
    ] {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{name:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines.push(Line::new());
    lines.push(Line::of(Tone::Strong, "  Keys"));
    let search = match place {
        Place::Own => {
            "find an earlier message, in the project's other chats too; Enter takes it into the box"
        }
        _ => "find an earlier message; Enter takes it into the box",
    };
    let keys = [
        (
            "Enter",
            "send the message; while the model works, it goes in at the next step",
        ),
        (
            "Alt+Enter, Ctrl+J",
            "start a new line; so does a \\ at the end of one",
        ),
        ("Esc, Ctrl+C", "stop the turn in progress"),
        (
            "Esc Esc",
            "on an empty box: go back to before an earlier message",
        ),
        ("Ctrl+C", "clear the box; twice on an empty box leaves"),
        ("Up, Down", "earlier messages; Up takes a queued one back"),
        (
            "Shift+Tab",
            "have the model show a plan before it changes anything, or no longer",
        ),
        ("Ctrl+R", search),
        (
            "@",
            "list the project's files; Up and Down choose, Enter picks",
        ),
        ("Tab", "complete a command"),
        ("Ctrl+D", "leave"),
    ];
    // The chat of a task or a project does not go back.
    let there = |(key, _): &(&str, &str)| place == Place::Own || *key != "Esc Esc";
    for (key, what) in keys.into_iter().filter(there) {
        lines.push(
            Line::plain("    ")
                .with(Tone::Accent, format!("{key:<20}"))
                .with(Tone::Plain, what),
        );
    }
    lines
}

/// What was typed of a message: without the text of the skill it started.
pub(super) fn typed_in(sent: &str) -> &str {
    StartedSkill::read(sent).map_or(sent, |(typed, _)| typed)
}

/// What the model has of the chat. An answer that broke off is listed with
/// it, though the model gets that with the next message.
fn history_lines(rows: &[Row], messages: &[Message]) -> Vec<Line> {
    let unfinished = Unfinished::of(rows, messages).and_then(|unfinished| unfinished.wrote);
    let messages: Vec<Message> = messages
        .iter()
        .cloned()
        .chain(unfinished.map(Message::assistant))
        .collect();
    if messages.is_empty() {
        return vec![Line::dim("  No messages yet.")];
    }
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let text = message.content.to_transcript();
            // A note is listed as what it is, without the lines and words
            // it has for the model.
            let noted = note::read(message)
                .filter(|said| !said.asks)
                .and_then(|said| said.notes.into_iter().next());
            let (who, text) = match noted {
                Some(Noted::Command(ran)) => ("command".to_string(), ran.to_string()),
                Some(Noted::MemoryChanged(changes)) => {
                    ("memory".to_string(), changes.text.to_string())
                }
                Some(Noted::SkillsChanged(changes)) => {
                    ("skills".to_string(), changes.text.to_string())
                }
                Some(Noted::TasksReported(news)) => {
                    ("tasks".to_string(), super::task_news::told(&news))
                }
                Some(Noted::BrokeOff(cause)) => {
                    let why = match cause {
                        BrokeOff::Stopped => "you stopped the answer above",
                        BrokeOff::Left => "you left before the answer above was finished",
                        BrokeOff::Failed => "the answer above failed",
                        BrokeOff::CutOff => "the answer above was cut off when the program ended",
                    };
                    ("note".to_string(), why.to_string())
                }
                Some(Noted::Other(other)) => ("note".to_string(), other),
                None => (message.role.to_string(), typed_in(&text).to_string()),
            };
            let text = text.trim_start().replace('\n', " ");
            Line::dim(format!("  {index:>3} {who:<9} "))
                .with(Tone::Plain, super::text::truncate(&text, 400))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_is_listed_as_what_it_is_and_a_question_as_the_users() {
        let ran = format!("{}\n$ ls\n(no output)\n[exit code 0]", shell::NOTE_OPENING);
        let listed = history_lines(
            &[],
            &[
                Message::user(note::wrap(&ran)),
                Message::user(note::wrap("It rains outside.")),
                Message::user("Shall I go out?"),
                Message::assistant("Take an umbrella."),
                Message::user(
                    "/tidy src\n\n[skill tidy skill_01h455vb4pex5vsknk084sn02q] The person started \
                     this skill with the line above. Its instructions follow.\n\nSort the imports.\n\n\
                     [end of skill skill_01h455vb4pex5vsknk084sn02q]",
                ),
            ],
        );
        let listed: Vec<String> = listed.iter().map(Line::text).collect();
        assert_eq!(
            listed,
            [
                "    0 command   $ ls (no output) [exit code 0]",
                "    1 note      It rains outside.",
                "    2 user      Shall I go out?",
                "    3 assistant Take an umbrella.",
                "    4 user      /tidy src",
            ]
        );
    }

    #[test]
    fn a_failure_names_the_command_of_this_chat_that_helps() {
        use crate::error::ProviderFault;

        let shown = |failure: ActonAIError| -> Vec<String> {
            failure_lines(&failure, Place::Own)
                .iter()
                .map(Line::text)
                .collect()
        };
        let cap = shown(ActonAIError::budget_exceeded(
            crate::accounting::BudgetScope::Total,
            1,
            2,
        ));
        assert_eq!(cap[1], "    /settings shows the cap and raises it, here.");
        assert!(cap[2].contains("/retry"), "{cap:?}");

        let sign_in = shown(ActonAIError::sign_in_required(
            "plan",
            "nobody is signed in",
        ));
        assert_eq!(sign_in[1], "    /login signs you in, here.");

        // What a long turn did is there, and not only the message.
        let rounds = shown(ActonAIError::tool_rounds_exceeded(200));
        assert_eq!(
            rounds[1],
            "    /settings changes `rounds`, how many a turn may take, here."
        );
        assert_eq!(
            rounds[2],
            "    What it did is kept. /retry goes on with it."
        );

        // Taken elsewhere, so the error alone says it.
        let key = shown(
            ActonAIError::provider_error("the API key was refused").with_remedy(Remedy::AddKey {
                provider: "main".to_owned(),
            }),
        );
        assert_eq!(key.len(), 2, "{key:?}");

        let gone = ActonAIError::provider_error("the provider could not be reached");
        let gone = shown(gone.with_fault(Some(ProviderFault::NoConnection)));
        assert_eq!(
            gone[1],
            "    Nothing was sent to the model, so this cost nothing."
        );
    }

    #[test]
    fn the_chat_starts_on_an_empty_window_and_what_was_there_is_a_scroll_away() {
        // A shell's lines fill part of the window, or all of it.
        for lines in [3_u16, 10] {
            let mut terminal = vt100::Parser::new(10, 40, 100);
            for n in 1..=lines {
                terminal.process(format!("line {n}\r\n").as_bytes());
            }
            terminal.process(emptied(10).as_bytes());

            let screen = terminal.screen();
            assert_eq!(screen.contents(), "", "{lines} lines");
            assert_eq!(screen.cursor_position(), (0, 0), "{lines} lines");

            // One window's height back, which is all there was.
            terminal.set_scrollback(10);
            let kept = terminal.screen().contents();
            for n in 1..=lines {
                assert!(kept.contains(&format!("line {n}")), "{kept:?}");
            }
        }
    }
    use crate::actor_host::ActorHost;
    use crate::input::Goes;
    use crate::session::row::Question;
    use crate::session::rules::{Event as InRules, Outcome as How, Rules};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    /// A screen actor on a real runtime, drawing to the test's own stdout,
    /// with the loop's end of the channel in hand.
    async fn started_with_clock(
        runtime: &mut ActorRuntime,
    ) -> (ActorHandle, mpsc::Receiver<Signal>, ManualClock) {
        let (signals, heard) = mpsc::channel(SIGNALS);
        let clock = ManualClock::new();
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.signals = Some(signals);
        screen.model.clock = Arc::new(clock.clone());
        handle_messages(&mut screen);
        screen.mutate_on::<Passed>(|_actor, ctx| {
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(PassedOn).await })
        });
        (screen.start().await, heard, clock)
    }

    /// Asked of an actor: has it handled everything it was sent?
    #[acton_message]
    struct Passed;

    #[acton_message]
    struct PassedOn;

    impl Request for Passed {
        type Response = PassedOn;
    }

    /// How the chat stands, for the screen.
    fn seen(rules: &Rules) -> Seen {
        Seen(Latest {
            view: rules.view(),
            ..Latest::default()
        })
    }

    fn key(code: KeyCode, at: Instant) -> Input {
        Input {
            events: vec![(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)), at)],
            cursor_row: None,
        }
    }

    async fn type_text(screen: &ActorHandle, text: &str) {
        let at = Instant::now();
        for c in text.chars() {
            screen.send(key(KeyCode::Char(c), at)).await;
        }
    }

    #[acton_actor(no_default)]
    struct HearsWhatHappens {
        heard: mpsc::UnboundedSender<Happened>,
    }

    impl Default for HearsWhatHappens {
        fn default() -> Self {
            Self {
                heard: mpsc::unbounded_channel().0,
            }
        }
    }

    #[tokio::test]
    async fn what_happens_in_the_chat_is_told_to_whoever_calls_the_person() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (heard, mut happened) = mpsc::unbounded_channel();
        let mut listener = runtime.new_actor::<HearsWhatHappens>();
        listener.model.heard = heard;
        listener.mutate_on_sync::<Happening>(|actor, ctx| {
            let _ = actor.model.heard.send(ctx.message().what);
        });
        let listener = listener.start().await;
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.calling = Some((listener, Calling::here(None)));
        handle_messages(&mut screen);
        let screen = screen.start().await;

        let at = EventTime::wall_clock();
        let mut chat = Rules::new(Arc::default());
        let _ = chat.apply(InRules::Submitted {
            row: RowId::new(),
            said: Question::new("hello"),
            goes: Goes::AtTheNextPause,
            at,
        });
        screen.send(seen(&chat)).await;
        screen
            .send(Input {
                events: vec![(Event::FocusLost, Instant::now())],
                cursor_row: None,
            })
            .await;
        let (over, _said) = mpsc::channel(1);
        let question = FileQuestion {
            called: "AGENTS.md".to_string(),
            kind: crate::cli::chat_ui::agents_md::Kind::Instructions,
            why: "The project has instructions.",
            places: vec!["AGENTS.md".to_string()],
            text: vec!["Use tabs.".to_string()],
            whole: None,
            answered: false,
        };
        let (_held, leash) = watch::channel(());
        let ask = AskAboutFile {
            question,
            over,
            leash,
        };
        screen.send(ask).await;
        let asked = u64::MAX / 2 + 1;
        screen.send(Withdrawn { ticket: asked }).await;
        let turn = chat.view().turn.expect("a turn runs").turn;
        let _ = chat.apply(InRules::TurnEnded {
            turn: turn.clone(),
            outcome: How::failed("the provider is down"),
            at,
        });
        let row = chat.view().unsaved.rows[0].clone();
        let _ = chat.apply(InRules::Saved { row, at });
        let _ = chat.apply(InRules::TurnSettled { turn });
        screen.send(seen(&chat)).await;
        let row = RowId::new();
        let _ = chat.apply(InRules::ErrandSent {
            row: row.clone(),
            text: "/again".into(),
            alone: false,
            at,
        });
        screen.send(seen(&chat)).await;
        screen.send(Working).await;
        screen.send(key(KeyCode::Char('c'), Instant::now())).await;
        let _ = chat.apply(InRules::ErrandOver { row, at });
        screen.send(seen(&chat)).await;

        for expected in [
            Happened::WorkBegan,
            Happened::Presence(Presence::Away),
            Happened::Asked(asked),
            Happened::Answered(asked),
            Happened::WorkEnded(WorkEnd::Failed),
            Happened::WorkBegan,
            Happened::Typed,
            Happened::WorkEnded(WorkEnd::Finished),
        ] {
            let heard = tokio::time::timeout(Duration::from_secs(20), happened.recv());
            assert_eq!(heard.await.expect("told in time"), Some(expected));
        }
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Stands where the outbox does.
    #[acton_actor]
    struct TakesWhatIsEntered {
        entered: Option<mpsc::Sender<String>>,
    }

    #[tokio::test]
    async fn what_is_entered_goes_to_the_chat_and_its_commands_to_the_loop() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (entered, mut taken) = mpsc::channel(4);
        let mut outbox = runtime.new_actor::<TakesWhatIsEntered>();
        outbox.model.entered = Some(entered);
        outbox.mutate_on_sync::<Entered>(|actor, ctx| {
            if let Some(entered) = &actor.model.entered {
                let _ = entered.try_send(ctx.message().text.clone());
            }
        });
        let outbox = outbox.start().await;
        let (signals, mut heard) = mpsc::channel(SIGNALS);
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.signals = Some(signals);
        screen.model.outbox = Some(outbox);
        handle_messages(&mut screen);
        let screen = screen.start().await;

        // Also a command: the chat says when its turn has come.
        for text in ["hello", "/again"] {
            type_text(&screen, text).await;
            screen.send(key(KeyCode::Enter, Instant::now())).await;
            assert_eq!(taken.recv().await.as_deref(), Some(text));
        }
        assert!(heard.try_recv().is_err());
        let mut chat = Rules::new(Arc::default());
        let row = RowId::new();
        let _ = chat.apply(InRules::ErrandSent {
            row: row.clone(),
            text: "/again".into(),
            alone: false,
            at: EventTime::wall_clock(),
        });
        screen.send(seen(&chat)).await;
        let signal = heard.recv().await;
        assert!(matches!(signal, Some(Signal::Errand { row: at_hand, .. }) if at_hand == row));

        // Esc stops that, and no turn.
        screen.send(Working).await;
        screen.send(key(KeyCode::Esc, Instant::now())).await;
        assert!(matches!(heard.recv().await, Some(Signal::Interrupt)));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Lets a second pass on the screen with no key pressed.
    async fn pass_time(screen: &ActorHandle) {
        for _ in 0..10 {
            screen.send(Tick).await;
        }
    }

    /// Puts a question to the person at `screen`, and returns once it is
    /// up: where the answer is heard, and what keeps the question open.
    async fn question(screen: &ActorHandle) -> (mpsc::Receiver<Said>, watch::Sender<()>) {
        let (over, said) = mpsc::channel(1);
        let (hold, leash) = watch::channel(());
        let question = FileQuestion {
            called: "AGENTS.md".to_string(),
            kind: crate::cli::chat_ui::agents_md::Kind::Instructions,
            why: "The project has instructions.",
            places: vec!["AGENTS.md".to_string()],
            text: vec!["Use tabs.".to_string()],
            whole: None,
            answered: false,
        };
        let ask = AskAboutFile {
            question,
            over,
            leash,
        };
        screen.send(ask).await;
        screen.ask(Passed).await.expect("the screen answers");
        (said, hold)
    }

    #[tokio::test]
    async fn a_key_pressed_after_the_question_answers_whoever_asked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;

        let (mut said, hold) = question(&screen).await;
        // Typed ahead, read before the question was shown: not an answer.
        screen
            .send(key(
                KeyCode::Char('n'),
                clock.now() - Duration::from_secs(5),
            ))
            .await;
        // Read, and answered with one key.
        clock.advance(Duration::from_secs(2));
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        // The key counts once time has passed with no other key.
        pass_time(&screen).await;

        assert_eq!(said.recv().await, Some(Said::Use));
        // The call is over, which ends the task watching for it to be
        // abandoned.
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The terminal may be sending a picture then, so the screen does not
    /// empty the input itself, and waits until that is done.
    #[tokio::test]
    async fn once_the_terminal_was_asked_keys_count_when_the_old_ones_are_gone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let clock = ManualClock::new();
        let (reader, mut wanted) = mpsc::unbounded_channel();
        let mut screen = runtime.new_actor::<LiveScreen>();
        screen.model.clock = Arc::new(clock.clone());
        screen.model.terminal = Some(reader);
        screen.model.asked_terminal = true;
        handle_messages(&mut screen);
        screen.mutate_on::<Passed>(|_actor, ctx| {
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(PassedOn).await })
        });
        let screen = screen.start().await;

        let (mut said, hold) = question(&screen).await;
        assert!(matches!(wanted.try_recv(), Ok(Wanted::Fresh(1))));
        clock.advance(Duration::from_secs(2));
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        pass_time(&screen).await;
        clock.advance(Duration::from_secs(5));
        // A burst can have more behind it, so it was asked for once more,
        // and only the last time counts.
        assert!(matches!(wanted.recv().await, Some(Wanted::Fresh(2))));
        screen.send(TypedIsFresh(1)).await;
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        pass_time(&screen).await;
        clock.advance(Duration::from_secs(5));
        assert!(matches!(wanted.recv().await, Some(Wanted::Fresh(3))));
        screen.send(TypedIsFresh(3)).await;
        screen.send(key(KeyCode::Char('n'), clock.now())).await;
        pass_time(&screen).await;

        assert_eq!(said.recv().await, Some(Said::LeaveOut), "no earlier `y`");
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_key_followed_by_more_typing_is_not_an_answer() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;

        let (mut said, hold) = question(&screen).await;
        // "yes but", begun without seeing the question.
        clock.advance(Duration::from_secs(2));
        for c in "yes but".chars() {
            screen.send(key(KeyCode::Char(c), clock.now())).await;
            clock.advance(Duration::from_millis(150));
            screen.send(Tick).await;
        }
        pass_time(&screen).await;
        // Then the answer they meant.
        clock.advance(Duration::from_secs(5));
        screen.send(key(KeyCode::Char('n'), clock.now())).await;
        pass_time(&screen).await;

        assert_eq!(said.recv().await, Some(Said::LeaveOut), "not the first `y`");
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_question_nobody_waits_for_leaves_the_screen_without_a_key() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (screen, _heard, clock) = started_with_clock(&mut runtime).await;

        let (mut said, hold) = question(&screen).await;
        drop(hold);
        // The next one is on top once the first has gone.
        let (mut next, hold) = question(&screen).await;
        while !said.is_closed() {
            tokio::task::yield_now().await;
        }
        assert_eq!(said.recv().await, None);
        clock.advance(Duration::from_secs(5));
        screen.send(key(KeyCode::Char('y'), clock.now())).await;
        pass_time(&screen).await;
        assert_eq!(next.recv().await, Some(Said::Use));
        drop(hold);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
