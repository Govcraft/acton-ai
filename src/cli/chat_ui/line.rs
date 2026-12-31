//! A turn at the line prompt, for a terminal that cannot show the pinned
//! input box.
//!
//! The chat itself is the library's [`ChatSession`]. The prompt sends it one
//! message at a time and prints what its views show until the turn is over
//! and saved. One actor does the printing, so an answer, a tool line and an
//! approval question never draw over one another.
//!
//! [`ChatSession`]: crate::session::chat::ChatSession

mod chats;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io::Write as _;
use std::pin::Pin;
use std::time::Duration;

use acton_reactive::prelude::*;
use futures::stream::FuturesUnordered;
use futures::{FutureExt as _, StreamExt as _};
use indicatif::ProgressBar;
use tokio::sync::watch;

pub(super) use self::chats::LineChats;
use super::agents_md::{self, AgentsDesk};
use super::screen::{search_setup_hint, went_without, Finished, NOT_HELD};
use super::skills::{self, Skills};
use super::style::Theme;
use super::turn_news::{waits_for_room, Drawn, News};
use super::{ansi, question, render, spinner, task_news, tool_render, unless};
use crate::approval::desk::{Answered, Guard};
use crate::cli::error::SENT_NOTHING;
use crate::cli::output::CUT_OFF_IN_CHAT;
use crate::cli::project_memory;
use crate::cli::runtime::{forget_failed_requests, show_failed_requests};
use crate::cli::setup::said_of_stand_in;
use crate::config::tool::ProposeSetting;
use crate::error::ActonAIError;
use crate::messages::{LLMStreamToolResult, PlanUpdated, ToolCall, TurnLifecycle};
use crate::session::asked::{AnswerCall, AnswerSetting, AskedCall, GuardChat, SettingAnswer};
use crate::session::chat::{Stop, Submit, TryAgain};
use crate::session::note::{Returned, Tool};
use crate::session::row::{Question, RowId, What};
use crate::session::rules::Refusal;
use crate::session::sessions::Session;
use crate::session::view::{EndedTurn, Step, View};
use crate::types::{ProposalId, TurnId};

/// How long a stopped turn takes to end before the prompt says what it
/// waits for.
const SLOW_STOP: Duration = Duration::from_secs(1);

/// How long a save is waited for when the one before it failed. The chat
/// keeps the reason of that one until the new one is through.
const SAVING_AGAIN: Duration = Duration::from_secs(5);

/// Where a turn is printed: the terminal, for as long as it runs.
#[acton_actor]
struct Printer {
    theme: Option<Theme>,
    /// Whether the answer is printed once it is whole.
    whole: bool,
    /// The "thinking…" spinner, while nothing has been drawn this turn.
    spinner: Option<ProgressBar>,
    /// Set when the person stops a turn, to silence what still comes of it.
    /// Cleared when the next turn begins.
    muted: bool,
    /// Whether this turn's "Assistant:" label is on screen. It is printed
    /// with the first words, so a turn without text leaves no orphan label.
    label_printed: bool,
    /// Whether something was printed after the last words of the answer.
    starts_anew: bool,
    /// The answer as it arrives, read for what a model must not send a
    /// terminal.
    answer: ansi::Unstyled,
    /// The chat's own turn. The calls of others are an agent's that the
    /// model gave a part of the work.
    turn: Option<TurnId>,
}

/// A turn is starting: reset the display and show the spinner.
#[acton_message]
struct TurnBegan;

/// What is new in the turn, in order.
#[acton_message]
struct Went {
    turn: Option<TurnId>,
    pieces: Vec<Piece>,
}

#[derive(Clone, Debug)]
enum Piece {
    /// What it wrote last is not part of the answer.
    StartsOver,
    /// The model wrote this.
    Wrote(String),
    Called(ToolCall),
    Returned(Box<(Tool, Returned)>),
    /// The person is told this.
    Said(String),
}

impl Piece {
    fn of(news: &News<'_>) -> Option<Self> {
        Some(match news {
            News::StartsOver => Self::StartsOver,
            News::Wrote(text) => Self::Wrote((*text).to_string()),
            News::Called(tool) => Self::Called(ToolCall {
                id: tool.call.clone(),
                name: tool.name.clone(),
                arguments: tool.arguments.clone(),
            }),
            News::Returned(tool) => {
                Self::Returned(Box::new(((*tool).clone(), tool.result.clone()?)))
            }
            // Nothing can be written while a turn runs here, but for words
            // with a no, which stand where they were typed.
            News::WentIn(_) => return None,
        })
    }
}

/// Asks the person about a call, and returns their answer. The question
/// leaves the terminal when `leash` closes.
#[acton_message]
struct AskAbout {
    call: AskedCall,
    leash: watch::Receiver<()>,
}

impl Request for AskAbout {
    type Response = Answered;
}

/// Asks the person about a change the model proposes to a setting, in the
/// same way.
#[acton_message]
struct AskAboutSetting {
    proposal: ProposeSetting,
    leash: watch::Receiver<()>,
}

impl Request for AskAboutSetting {
    type Response = SettingAnswered;
}

#[acton_message]
struct SettingAnswered {
    answer: SettingAnswer,
    words: Option<String>,
}

/// A turn is over, one way or the other.
///
/// Asked rather than told: the reply means everything sent to the terminal
/// before it has been printed and the spinner is gone, so the caller may
/// print.
#[acton_message]
struct TurnOver {
    /// The person stopped it, so whatever still comes of it stays hidden.
    canceled: bool,
}

/// The terminal is quiet.
#[acton_message]
struct Settled {
    /// Whether the turn's answer is on screen, which leaves the cursor at
    /// the end of its last line.
    answer_shown: bool,
}

impl Request for TurnOver {
    type Response = Settled;
}

impl Printer {
    /// Takes the spinner off its line so something else can be drawn there.
    fn clear_spinner(&mut self) {
        if let Some(spinner) = self.spinner.take() {
            spinner.finish_and_clear();
        }
    }

    fn print(&mut self, piece: &Piece) {
        let Some(theme) = self.theme.clone().filter(|_| !self.muted) else {
            return;
        };
        match piece {
            Piece::StartsOver => {
                // Nothing of it was printed.
                if self.whole {
                    return;
                }
                self.clear_spinner();
                self.answer.end();
                let (dim, end) = (&theme.dim_open, &theme.dim_close);
                println!("\n{dim}({}){end}", super::STARTS_OVER);
            }
            Piece::Wrote(text) => return self.write(text, &theme),
            Piece::Called(call) => {
                self.clear_spinner();
                tool_render::render_tool_call(call, &theme);
            }
            Piece::Returned(done) => {
                let (tool, returned) = &**done;
                self.returned(&Finished::of(tool, returned), &theme);
            }
            Piece::Said(said) => {
                let say = || println!("{}{said}{}", theme.dim_open, theme.dim_close);
                match &self.spinner {
                    Some(spinner) => spinner.suspend(say),
                    None => say(),
                }
            }
        }
        self.starts_anew = true;
    }

    fn returned(&mut self, done: &Finished<'_>, theme: &Theme) {
        self.clear_spinner();
        tool_render::render_tool_result(done.tool, done.success, done.summary, theme);
        if let Some(hint) = search_setup_hint(done) {
            tool_render::render_search_hint(&hint, theme);
        }
    }

    fn write(&mut self, text: &str, theme: &Theme) {
        if self.whole {
            return;
        }
        // A paragraph of its own is set apart here, whatever stands between
        // the two in the text.
        let text = if self.starts_anew || !self.label_printed {
            text.trim_start_matches('\n')
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        self.clear_spinner();
        if !self.label_printed {
            self.label_printed = true;
            print!("{}", theme.assistant_label);
        } else if self.starts_anew {
            println!();
        }
        self.starts_anew = false;
        // A model's bytes do not reach the terminal as they are: an
        // instruction among them could clear the window or rename it.
        print!("{}", self.answer.take(text));
        std::io::stdout().flush().ok();
    }

    /// Whether this is a turn inside the chat's own.
    fn is_another(&self, turn: &TurnId) -> bool {
        self.turn.as_ref().is_some_and(|own| own != turn)
    }

    async fn start(runtime: &mut ActorRuntime, theme: &Theme, whole: bool) -> ActorHandle {
        let mut printer = runtime.new_actor::<Self>();
        printer.model.theme = Some(theme.clone());
        printer.model.whole = whole;
        printer.mutate_on_sync::<TurnBegan>(|actor, _| {
            let model = &mut actor.model;
            model.clear_spinner();
            model.muted = false;
            model.label_printed = false;
            model.starts_anew = false;
            model.answer.end();
            // The first thing to be printed dismisses it.
            model.spinner = Some(spinner::build("thinking…"));
        });
        printer.mutate_on_sync::<Went>(|actor, ctx| {
            let Went { turn, pieces } = ctx.message();
            actor.model.turn.clone_from(turn);
            for piece in pieces {
                actor.model.print(piece);
            }
        });
        printer.mutate_on::<TurnOver>(|actor, ctx| {
            actor.model.muted |= ctx.message().canceled;
            actor.model.clear_spinner();
            let answer_shown = actor.model.label_printed;
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(Settled { answer_shown }).await })
        });
        // The terminal is the question's until it is answered or the call is
        // let go, so nothing else is printed meanwhile.
        printer.mutate_on::<AskAbout>(|actor, ctx| {
            actor.model.clear_spinner();
            actor.model.starts_anew = true;
            let AskAbout { call, leash } = ctx.message().clone();
            let reply = ctx.reply_envelope();
            Reply::pending(async move {
                let (answer, words) = question::ask(&call, leash).await;
                let mut answered = Answered::new(call.ticket, answer);
                answered.words = words;
                reply.send(answered).await;
            })
        });
        printer.mutate_on::<AskAboutSetting>(|actor, ctx| {
            actor.model.clear_spinner();
            actor.model.starts_anew = true;
            let AskAboutSetting { proposal, leash } = ctx.message().clone();
            let reply = ctx.reply_envelope();
            Reply::pending(async move {
                let (answer, words) = question::ask_about_setting(&proposal, leash).await;
                reply.send(SettingAnswered { answer, words }).await;
            })
        });
        // The model's plan, as a checklist whenever it publishes one.
        printer.mutate_on_sync::<PlanUpdated>(|actor, ctx| {
            let model = &mut actor.model;
            if let Some(theme) = model.theme.clone().filter(|_| !model.muted) {
                model.clear_spinner();
                model.starts_anew = true;
                tool_render::render_plan(&ctx.message().plan, &theme);
            }
        });
        // The chat shows its own calls. Those of an agent it gave a part of
        // the work come from the engine.
        printer.mutate_on_sync::<TurnLifecycle>(|actor, ctx| {
            if let TurnLifecycle::ToolStarted {
                turn_id,
                tool_call_id,
                tool_name,
                arguments,
                ..
            } = ctx.message()
            {
                if actor.model.is_another(turn_id) {
                    actor.model.print(&Piece::Called(ToolCall {
                        id: tool_call_id.clone(),
                        name: tool_name.clone(),
                        arguments: arguments.clone(),
                    }));
                }
            }
        });
        printer.mutate_on_sync::<LLMStreamToolResult>(|actor, ctx| {
            let model = &mut actor.model;
            if model.muted || !model.is_another(&ctx.message().turn_id) {
                return;
            }
            if let Some(theme) = model.theme.clone() {
                model.returned(&ctx.message().into(), &theme);
                model.starts_anew = true;
            }
        });
        printer.handle().subscribe::<PlanUpdated>().await;
        printer.handle().subscribe::<TurnLifecycle>().await;
        printer.handle().subscribe::<LLMStreamToolResult>().await;
        printer.start().await
    }
}

/// Where the loop goes after a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Next {
    /// Back to the prompt for the next message.
    Prompt,
    /// The model ended the conversation.
    Exit,
}

/// What a turn is for.
#[derive(Clone, Debug)]
pub(super) enum Ask {
    /// A message the person has just entered.
    New(Question),
    /// The last question once more.
    Again,
}

/// Comes once a signal ends the chat.
pub(super) type Ending = futures::future::Shared<futures::future::BoxFuture<'static, ()>>;

/// The chat and the terminal its turns are printed on.
pub(super) struct Turns<'a> {
    chat: &'a Session,
    printer: ActorHandle,
    theme: &'a Theme,
    /// Whether an answer is formatted and printed once it is whole.
    whole: bool,
    agents: &'a Option<AgentsDesk>,
    signal: Ending,
}

/// What of the chat is printed.
struct Shown {
    rows: HashSet<RowId>,
    drawn: Drawn,
    /// Whether what the turn goes without was said.
    began: bool,
    /// Whether it was said that a request waits, while one does.
    waits: bool,
}

impl<'a> Turns<'a> {
    pub(super) async fn start(
        runtime: &mut ActorRuntime,
        chat: &'a Session,
        theme: &'a Theme,
        whole: bool,
        agents: &'a Option<AgentsDesk>,
        signal: Ending,
    ) -> Self {
        Self {
            chat,
            printer: Printer::start(runtime, theme, whole).await,
            theme,
            whole,
            agents,
            signal,
        }
    }

    pub(super) async fn stop(self) {
        let _ = self.printer.stop().await;
    }

    fn dim(&self, said: &str) {
        println!("{}{said}{}", self.theme.dim_open, self.theme.dim_close);
    }

    /// Asks about each instruction file that waits for the person's word.
    pub(super) async fn settle_files(&self) {
        let Some(desk) = self.agents else { return };
        while let Some((shown, file)) = desk.next().await {
            let said = question::ask_about_file(file).await;
            if let Some(note) = desk.answered(shown, said).await {
                self.dim(&note);
            }
        }
    }

    /// Puts `ask` to the model and prints the turn, until it is over and
    /// saved.
    ///
    /// A turn the model or its provider failed is reported and the chat goes
    /// on: the person is still at the terminal, and a server that was down
    /// may be back for the next message. A signal that ends the chat ends
    /// this too.
    pub(super) async fn take(&self, ask: Ask) -> Next {
        unless(self.signal.clone(), self.take_whole(ask))
            .await
            .unwrap_or(Next::Exit)
    }

    async fn take_whole(&self, ask: Ask) -> Next {
        // Before anything is sent, so that the message goes out with what
        // the person decided.
        self.settle_files().await;
        // One listener for the whole turn, which hears from its first poll
        // on. A new one for each round of the loop would miss a Ctrl+C that
        // comes while a round draws.
        let interrupted = tokio::signal::ctrl_c().fuse();
        tokio::pin!(interrupted);
        let _ = futures::poll!(&mut interrupted);
        let mut views = self.chat.watch();
        let before = self.chat.view();
        let shown = Shown {
            rows: before.rows.iter().map(|row| row.id.clone()).collect(),
            drawn: Drawn::default(),
            began: false,
            waits: false,
        };
        // What was asked of a service before is not about this turn.
        forget_failed_requests();
        self.printer.send(TurnBegan).await;
        if let Err(why) = self.send(ask).await {
            let _ = self.printer.ask(TurnOver { canceled: false }).await;
            self.dim(&format!("(not sent: {why})"));
            return Next::Prompt;
        }
        let ended = before.last_turn.as_ref().map(|last| last.turn.clone());
        let Some((view, canceled)) = self
            .follow(&mut views, shown, ended.as_ref(), interrupted)
            .await
        else {
            let _ = self.printer.ask(TurnOver { canceled: false }).await;
            self.dim("(the chat did not answer)");
            return Next::Prompt;
        };
        let Some(last) = view.last_turn.clone() else {
            return Next::Prompt;
        };
        if canceled {
            forget_failed_requests();
        } else {
            self.say_how_it_ended(&last).await;
        }
        self.saved(&mut views, before.unsaved.why.is_some()).await;
        if view.plan_in_answer() {
            self.dim("(nothing changes until /go · /go ask has each change asked about)");
        }
        if last.said_goodbye && last.result.is_ok() {
            return Next::Exit;
        }
        Next::Prompt
    }

    /// Holds the model to `guard`, and says when that can't be done.
    pub(super) async fn guard(&self, guard: Guard) -> bool {
        let held = match self.chat.running().await {
            Some(chat) => chat
                .ask(GuardChat(guard))
                .await
                .is_ok_and(|guarded| guarded.held),
            None => false,
        };
        if !held {
            self.dim(&format!("({NOT_HELD})"));
        }
        held
    }

    async fn send(&self, ask: Ask) -> Result<(), String> {
        let gone = || "the chat did not answer".to_string();
        let chat = self.chat.running().await.ok_or_else(gone)?;
        match ask {
            Ask::Again => chat.send(TryAgain).await,
            Ask::New(asked) => {
                let submitted = chat.ask(Submit::new(asked)).await;
                match submitted.map_err(|_| gone())?.refused {
                    None => {}
                    Some(Refusal::Empty) => return Err("there is nothing in it".to_string()),
                    Some(Refusal::Image(why)) => return Err(why.to_string()),
                    Some(_) => return Err("the chat is closing".to_string()),
                }
            }
        }
        Ok(())
    }

    /// Prints the turn as it goes, and passes the person's answers and their
    /// Ctrl+C on. Returns the chat with the turn over, and whether they
    /// stopped it. `ended` is the turn that ended before, and `interrupted`
    /// comes with the first Ctrl+C.
    async fn follow(
        &self,
        views: &mut runtime::sync::watch::Receiver<View>,
        mut shown: Shown,
        ended: Option<&TurnId>,
        mut interrupted: Pin<&mut impl Future<Output = std::io::Result<()>>>,
    ) -> Option<(View, bool)> {
        // Each question that is open, by its ticket. It leaves the terminal
        // when its leash is dropped.
        let mut leashes: HashMap<u64, watch::Sender<()>> = HashMap::new();
        let mut proposed: HashMap<ProposalId, watch::Sender<()>> = HashMap::new();
        let mut asking = FuturesUnordered::new();
        let mut canceled = false;
        // Whether the turn has still to be told that it was canceled.
        let mut to_stop = false;
        let slow = tokio::time::sleep(Duration::MAX);
        tokio::pin!(slow);
        loop {
            let view = views.borrow_and_update().clone();
            leashes.retain(|ticket, _| view.asked_calls.iter().any(|call| call.ticket == *ticket));
            // A turn that was sent shows a moment later.
            if to_stop {
                to_stop = !self.stop_turn(&view).await;
            }
            // Nobody is asked about a turn that they canceled.
            for call in view.asked_calls.iter().filter(|_| !canceled) {
                leashes.entry(call.ticket).or_insert_with(|| {
                    let (held, leash) = watch::channel(());
                    let call = call.clone();
                    asking.push(self.put(AskAbout { call, leash }).boxed());
                    held
                });
            }
            proposed.retain(|id, _| view.asked_settings.iter().any(|one| one.id == *id));
            for proposal in view.asked_settings.iter().filter(|_| !canceled) {
                proposed.entry(proposal.id.clone()).or_insert_with(|| {
                    let (held, leash) = watch::channel(());
                    let proposal = proposal.clone();
                    asking.push(self.propose(AskAboutSetting { proposal, leash }).boxed());
                    held
                });
            }
            let over = view
                .last_turn
                .as_ref()
                .is_some_and(|last| view.turn.is_none() && Some(&last.turn) != ended);
            if !canceled {
                self.show(&view, &mut shown, over).await;
                if !view.asked_files.is_empty() {
                    // They changed since they were looked at.
                    let _ = self.printer.ask(TurnOver { canceled: false }).await;
                    self.settle_files().await;
                    self.printer.send(TurnBegan).await;
                }
            }
            if over {
                drop((leashes, proposed));
                while asking.next().await.is_some() {}
                return Some((view, canceled));
            }
            tokio::select! {
                changed = views.changed() => changed.ok()?,
                Some(()) = asking.next() => {}
                // The prompt gives raw mode up while a turn runs, so Ctrl+C
                // is a signal here.
                Ok(()) = &mut interrupted, if !canceled => {
                    canceled = true;
                    // The turn as it is now, and before the question that
                    // may be up comes down, which says no to its call.
                    to_stop = !self.stop_turn(&self.chat.view()).await;
                    leashes.clear();
                    proposed.clear();
                    self.say_canceled().await;
                    slow.as_mut().reset(tokio::time::Instant::now() + SLOW_STOP);
                }
                () = &mut slow => {
                    slow.as_mut().reset(tokio::time::Instant::now() + Duration::from_secs(3_600));
                    let turn = self.chat.view().turn;
                    let tools = turn.iter().flat_map(|turn| turn.tools.iter());
                    if let Some(tool) = tools.into_iter().find(|tool| tool.result.is_none()) {
                        self.dim(&format!("(waiting for {} to end)", super::printable(&tool.name)));
                    }
                }
            }
        }
    }

    /// Tells the chat to stop the turn that `view` shows. Returns whether
    /// there was one to stop.
    async fn stop_turn(&self, view: &View) -> bool {
        let Some(turn) = &view.turn else {
            return false;
        };
        if let Some(chat) = self.chat.running().await {
            let row = turn.row.clone();
            chat.send(Stop { row }).await;
        }
        true
    }

    async fn say_canceled(&self) {
        let _ = self.printer.ask(TurnOver { canceled: true }).await;
        let theme = self.theme;
        let reset = if theme.colors_enabled { "\x1b[0m" } else { "" };
        eprintln!("\n{}^C canceled{reset}", theme.warn_open);
    }

    /// Puts one question to the person and passes their answer on.
    async fn put(&self, ask: AskAbout) {
        let Ok(answered) = self.printer.ask(ask).await else {
            return;
        };
        let mut answer = AnswerCall::new(answered.ticket, answered.answer);
        if let Some(words) = answered.words {
            answer = answer.saying(words);
        }
        if let Some(chat) = self.chat.running().await {
            chat.send(answer).await;
        }
    }

    /// The same with a change the model proposes to a setting.
    async fn propose(&self, ask: AskAboutSetting) {
        let id = ask.proposal.id.clone();
        let Ok(SettingAnswered { answer, words }) = self.printer.ask(ask).await else {
            return;
        };
        let mut answer = AnswerSetting::new(id, answer);
        if let Some(words) = words {
            answer = answer.saying(words);
        }
        if let Some(chat) = self.chat.running().await {
            chat.send(answer).await;
        }
    }

    /// Prints what is new.
    async fn show(&self, view: &View, shown: &mut Shown, over: bool) {
        let mut pieces = Vec::new();
        for row in view.rows.iter().filter(|row| !shown.rows.contains(&row.id)) {
            match &row.what {
                What::MemoryChanged(changes) => {
                    pieces.push(Piece::Said(project_memory::changed(changes)));
                }
                What::Reported(news) => pieces.push(Piece::Said(task_news::told(news))),
                What::SkillsChanged(changes) => pieces.push(Piece::Said(skills::told(changes))),
                _ => {}
            }
        }
        shown.rows = view.rows.iter().map(|row| row.id.clone()).collect();
        let running = view.turn.as_ref();
        let sent = running.is_some_and(|turn| turn.step != Step::Sending);
        if (sent || over) && !std::mem::replace(&mut shown.began, true) {
            if let Some(agents) = self.agents {
                pieces.extend(agents.left_out().await.into_iter().map(Piece::Said));
            }
            pieces.extend(went_without(view).map(Piece::Said));
        }
        let mut turn = running.map(|turn| turn.turn.clone());
        if let Some(running) = running {
            let news = shown.drawn.running(running);
            pieces.extend(news.iter().filter_map(Piece::of));
            let waits = waits_for_room(running);
            let waited = std::mem::replace(&mut shown.waits, waits.is_some());
            pieces.extend(waits.filter(|_| !waited).map(Piece::Said));
        } else if let Some(last) = view.last_turn.as_ref().filter(|_| over) {
            turn = Some(last.turn.clone());
            let answer = view.rows.iter().find(|row| row.id == last.row);
            if let Some(What::Answer(answer)) = answer.map(|row| &row.what) {
                let news = shown.drawn.over(answer);
                pieces.extend(news.iter().filter_map(Piece::of));
            }
        }
        self.printer.send(Went { turn, pieces }).await;
    }

    async fn say_how_it_ended(&self, last: &EndedTurn) {
        self.show_how_it_ended(last).await;
        if last.result.as_ref().is_ok_and(|it| it.is_truncated()) {
            self.dim(&format!("({CUT_OFF_IN_CHAT})"));
        }
        for news in &last.news_of_stand_ins {
            self.dim(&format!("({})", said_of_stand_in(news)));
        }
    }

    async fn show_how_it_ended(&self, last: &EndedTurn) {
        // What the turn sent the terminal is printed, and the spinner is
        // down. A printer that has stopped has nothing left to print either.
        let settled = self.printer.ask(TurnOver { canceled: false }).await;
        match &last.result {
            Ok(response) if self.whole => {
                forget_failed_requests();
                println!("{}", self.theme.assistant_label);
                render::render_to_stdout(&ansi::plain(&response.text));
            }
            Ok(_) => {
                forget_failed_requests();
                println!();
            }
            Err(failure) => {
                // An answer cut short leaves the cursor at its end. The
                // report of the failure starts on a line of its own.
                if settled.is_ok_and(|settled| settled.answer_shown) {
                    println!();
                }
                report_failed_turn(failure.clone(), self.theme);
            }
        }
    }

    /// Waits until the turn is saved, and says so when it can't be. The
    /// chat tries again with the next one.
    async fn saved(&self, views: &mut runtime::sync::watch::Receiver<View>, failed_before: bool) {
        let done = |view: &View| view.unsaved.rows.is_empty();
        if failed_before {
            let _ = tokio::time::timeout(SAVING_AGAIN, views.wait_for(done)).await;
        } else {
            let known = |view: &View| done(view) || view.unsaved.why.is_some();
            let _ = views.wait_for(known).await;
        }
        let view = self.chat.view();
        if let Some(why) = view.unsaved.why.as_deref().filter(|_| !done(&view)) {
            let why = super::printable(why);
            self.dim(&format!(
                "(not saved yet: {why}. The chat tries again with the next message.)"
            ));
        }
    }
}

/// `/agents` at the line prompt: asks about the project's files again,
/// those the person has answered about included.
pub(super) async fn ask_about_files_again(agents: &Option<AgentsDesk>, skills: &Skills) {
    skills.look().await;
    let theirs = skills.of_project();
    match agents {
        None => println!("{}", agents_md::NOT_USED),
        Some(desk) => match desk.all().await {
            Err(why) => println!("{why}"),
            Ok(files) if files.is_empty() && theirs.is_empty() => {
                println!("{}", agents_md::NO_FILES);
            }
            Ok(files) => {
                for (shown, file) in files {
                    let said = question::ask_about_file(file).await;
                    if let Some(note) = desk.answered(shown, said).await {
                        println!("{note}");
                    }
                }
            }
        },
    }
    for (shown, file) in theirs {
        let said = question::ask_about_file(file).await;
        if let Some(note) = skills.answered(shown, said).await {
            println!("{note}");
        }
    }
}

/// Says why a turn failed, in the words the same failure gets when it ends
/// a one-shot run, and how to send the message again.
fn report_failed_turn(failure: ActonAIError, theme: &Theme) {
    show_failed_requests();
    let sent_nothing = failure.sent_nothing();
    let failure = crate::cli::error::CliError::from(failure);
    let writer = crate::cli::output::OutputWriter::new(crate::cli::output::OutputMode::Plain);
    let _ = writer.error_with_hint(&failure.to_string(), failure.hint().as_deref());
    if sent_nothing {
        eprintln!("{}({SENT_NOTHING}){}", theme.dim_open, theme.dim_close);
    }
    eprintln!(
        "{}(still in the chat; /retry sends your message again){}",
        theme.dim_open, theme.dim_close
    );
}
