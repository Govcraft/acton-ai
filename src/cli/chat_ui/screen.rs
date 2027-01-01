//! What the chat screen holds and what it shows.
//!
//! Everything here is plain data and plain methods. The screen actor owns
//! one [`Screen`]; each message it handles is one method call, which changes
//! the state and leaves [`Effect`]s for the actor to carry out. What is on
//! the terminal's last rows is whatever [`Screen::frame`] returns. So the
//! behaviour of the chat, key by key and event by event, is tested here
//! without a terminal, a runtime or a clock.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use unicode_width::UnicodeWidthChar;

use super::agents_md::{self, FileQuestion, Said};
use super::turn_news::News;
use crate::approval::desk::Answer;
use crate::approval::desk::Guard;
use crate::approval::{make_safe, refusal};
use crate::config::tool::ProposeSetting;
use crate::conversation::EXIT_CONVERSATION_TOOL;
use crate::input::{Goes, MessageQueue};
use crate::mention::{Looking, ReadPaste};
use crate::messages::TurnLifecycle;
use crate::messages::{Image, LLMStreamToolResult, ToolCall};
use crate::policy::Refused;
use crate::record::HistoryRoom;
use crate::session::asked::AskedCall;
use crate::session::note::{AnsweredBy, Returned, Tool};
use crate::session::row::{Question, RowId};
use crate::shell::{self, Ending, Shared};
use crate::skills::StartedSkill;
use crate::tools::builtins::{setup_hint, SetupHint, WEB_SEARCH_TOOL};
use crate::tools::plan::{Plan, PlanStepStatus};
use crate::tools::present_plan::{plan_in, PRESENT_PLAN_TOOL};
use crate::types::{ProposalId, TurnId};

use super::composer::Composer;
use super::markdown::{Markdown, Piece};
use super::project::ForProject;
use super::receipt::{tokens_in_short, Brief, Plans, Spends};
use super::skills::{started_line, text_rows, Skills, SKILLS_SHOWN};
use super::slash::Place;
use super::text::{count, elapsed, truncate, width, Line, Tone};
use super::viewer::{AllOf, Did, Kept, Viewer};
use super::{back_view, question, settings_view, slash, tool_render, tool_view};

mod back;
mod beside;
mod chats;
mod drops;
mod files;
mod plan;
mod project;
mod reopened;
mod search;
mod seen;
mod settings;
pub(super) mod unsent;

pub(crate) use chats::ForChats;
pub(crate) use files::FILES_SHOWN;
use files::{is_typing, FileList};
pub(super) use plan::{NOT_HELD, NO_PLAN, NO_PLAN_YET};
pub(crate) use seen::{went_without, Happened, Latest, Over};

/// How long what the person entered may take to reach the chat before it is
/// shown as on its way.
const ON_ITS_WAY: Duration = Duration::from_millis(200);

/// How long the terminal has to stay silent before a key counts as an
/// answer to an approval question. A paste arrives in bursts a few
/// milliseconds apart, and nobody reads a question and answers it this fast.
const QUIET: Duration = Duration::from_millis(150);

/// The same, when the person was typing as the question appeared. The gaps
/// between keystrokes are longer than [`QUIET`], and the next `y`, `n` or
/// `a` of a half-written message must not approve a tool.
const QUIET_WHILE_TYPING: Duration = Duration::from_secs(1);

/// How often the screen is told that time has passed.
pub(crate) const TICK: Duration = Duration::from_millis(100);

/// How many ticks have to pass with no key after an answer before it
/// counts. Someone answering presses one key and waits; someone typing a
/// message that happens to start with `y` or `n` presses the next key.
///
/// Counted in ticks handled, not read off a clock: a key and a tick are
/// handled in the order they were sent, so a key pressed in that time is
/// always seen first, however far behind the screen is running.
const SETTLE_TICKS: u32 = 4;

/// The same for "always", which cannot be taken back and is one letter of
/// many ordinary words.
const SETTLE_ALWAYS_TICKS: u32 = 10;

/// How recent a keystroke has to be for the person to count as typing.
const TYPING: Duration = Duration::from_secs(2);

/// How long the model may send nothing, while it is writing, before the
/// status row says so.
const QUIET_MODEL: Duration = Duration::from_secs(10);

/// How many outputs are kept for the person to open. The oldest goes when
/// one more comes.
const KEPT_OUTPUTS: usize = 20;

/// How much text the kept outputs may hold between them. One command can
/// print a megabyte, and twenty of those are not worth their memory.
const KEPT_BYTES: usize = 4 * 1024 * 1024;

/// How long the row that answers a key with nothing to do stays up.
const NOTICE: Duration = Duration::from_secs(4);
/// The column where the note on a finished tool call ends, on a terminal at
/// least that wide.
const NOTE_COLUMN: usize = 96;

/// How long a request may go unanswered before the status row adds that
/// nothing has arrived yet.
const SLOW_START: Duration = Duration::from_secs(15);

/// How long a request may go unanswered before the status row says in so
/// many words that the model has sent nothing, and that Esc stops it. Long
/// enough that a local model reading a large prompt is not blamed: past
/// this the wait is no longer the ordinary one, and a chat that only kept
/// counting would look stuck.
const SILENT_MODEL: Duration = Duration::from_secs(45);

/// How long a second Ctrl+C has to follow the first to leave the chat.
const QUIT_WINDOW: Duration = Duration::from_secs(2);

/// How long the box says that a pasted command has not run.
const PASTED_NOTICE: Duration = Duration::from_secs(4);

/// The most columns of the status row a session's name takes.
const SESSION_NAME_COLUMNS: usize = 24;

/// The most rows the input box grows to before it scrolls.
const INPUT_ROWS_MAX: usize = 8;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// What the status row says about the session when nothing is running.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    /// The session's name. It comes first in the row: with several chats
    /// open side by side it is what tells them apart.
    pub session: String,
    /// The provider or model answering.
    pub model: String,
    /// The name of the provider answering, as the configuration has it.
    pub provider: String,
    /// How tool calls are held back, such as `sandbox on · asks before
    /// changes`.
    pub safety: String,
    /// The same in a word or two, such as `sandbox · asks`, for a window
    /// too narrow for both it and what has been spent.
    pub safety_short: String,
    /// The directory the tools work in. A path under it is shown without
    /// it, as the person would type it.
    pub workspace: Option<std::path::PathBuf>,
    /// Whose chat it is. One of a task or of a project goes without what
    /// belongs to a chat of the person's own.
    pub place: Place,
}

/// Something for the actor to do after a change.
#[derive(Debug, PartialEq)]
pub(crate) enum Effect {
    /// A finished line for the scrollback. Rows after the first are
    /// indented by `hang` columns.
    Print { line: Line, hang: usize },
    /// What the person entered, for the chat: a message for the model, a
    /// command of their own, or one of the chat's.
    Submit(String),
    /// Pictures that go with what is submitted next.
    Attach(Vec<Image>),
    /// They want the picture on the clipboard.
    ReadCopied,
    /// The terminal is to be asked for it.
    AskTerminal,
    /// They want this message back, which waits.
    TakeBack(RowId),
    /// They let what waits go on after a turn that failed.
    SendNext,
    /// What waits in the chat stays until the person sends it.
    Hold,
    /// A message to add to the history file.
    Remember(String),
    /// Stop what runs.
    Interrupt,
    /// Leave the chat.
    Quit,
    /// The person's answer to an approval question.
    Answer {
        ticket: u64,
        answer: Answer,
        /// What they wrote with a no.
        words: Option<String>,
    },
    /// The person's answer to a change the model proposes to a setting.
    AnswerSetting {
        /// What the question is called on the screen.
        ticket: u64,
        id: ProposalId,
        answer: Answer,
        /// What they wrote with a no.
        words: Option<String>,
    },
    /// What the person said about an instruction file.
    SaidOfFile { ticket: u64, said: Said },
    /// Something for the settings keeper.
    Settings(settings_view::Ask),
    /// The person wants the chat to go back.
    GoBack(back_view::Wanted),
    /// They want the last going back on files undone, which is this.
    UndoGoingBack(TurnId),
    /// They want another chat.
    Chats(ForChats),
    /// They search what they sent: the messages of the other chats are
    /// wanted, under this number.
    Search(u64),
    /// They want the model's calls held to this.
    Guard(Guard),
    /// Something for the project, in the chat with its coordinator.
    Project(ForProject),
    /// This question of the project's is off the screen.
    Heard(u64),
    /// Something for whoever lists the project's files.
    Files(Looking),
    /// A paste for them to read: it may be a picture that was dropped.
    ReadPaste(ReadPaste),
}

/// How a turn came to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ended {
    /// The model finished.
    Completed,
    /// The person stopped it.
    Stopped,
    /// It failed; the loop says why.
    Failed,
}

/// The rows the screen keeps at the bottom of the terminal.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Frame {
    /// Top to bottom. Each is already cut to the terminal's width.
    pub rows: Vec<Line>,
    /// The row and column the cursor rests at, when there is somewhere to
    /// type.
    pub caret: Option<(usize, usize)>,
}

/// What the scrollback's last line was, which decides whether the next one
/// needs a blank line before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    User,
    Answer,
    Tool,
    Note,
    /// A command the person ran, with what it printed.
    Shell,
}

/// What the turn is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// A request is with the model and nothing has come back.
    Waiting,
    /// A request waits for others on their way, near a spending cap.
    Room,
    /// The answer is arriving.
    Writing,
    /// A tool is running.
    Tool,
    /// The model was asked to summarize the older part of the history.
    Summarizing,
}

/// Where a request to summarize older messages stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Summary {
    No,
    /// Announced; its request has not begun.
    Asked,
    /// Its request is with the model.
    Sent,
}

#[derive(Debug)]
struct Turn {
    began: Instant,
    step: Step,
    step_began: Instant,
    /// When the model was last heard from.
    heard: Instant,
    /// Set by the first interrupt, so a second key press is not a second
    /// interrupt.
    stopping: bool,
    /// How many agents at work for it wait as [`Step::Room`] does.
    agents_waiting: usize,
    tools: usize,
    tokens_in: u64,
    tokens_out: u64,
    /// Whether it used more than that, as far as anybody can tell.
    incomplete: bool,
}

/// A call that is over, as the screen draws it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Finished<'a> {
    call: &'a str,
    pub(super) tool: &'a str,
    pub(super) success: bool,
    pub(super) summary: &'a str,
    output: Option<&'a serde_json::Value>,
    refused: Option<&'a Refused>,
}

impl<'a> From<&'a LLMStreamToolResult> for Finished<'a> {
    fn from(result: &'a LLMStreamToolResult) -> Self {
        Self {
            call: &result.tool_call_id,
            tool: &result.tool_name,
            success: result.success,
            summary: &result.summary,
            output: result.output.as_ref(),
            refused: result.refused.as_ref(),
        }
    }
}

impl<'a> Finished<'a> {
    /// A call of the chat's own turn, with what came of it.
    pub(super) fn of(tool: &'a Tool, returned: &'a Returned) -> Self {
        Self {
            call: &tool.call,
            tool: &tool.name,
            success: returned.success,
            summary: &returned.summary,
            output: returned.output.as_ref(),
            refused: tool.refused.as_ref(),
        }
    }
}

#[derive(Debug)]
struct Running {
    id: String,
    name: String,
    detail: String,
    args: serde_json::Value,
    began: Instant,
    /// Whether the call is still waiting for the person's OK.
    waiting: bool,
    /// Whether the person was shown the change this call makes when they
    /// were asked about it.
    seen: bool,
}

/// A command the person is running.
#[derive(Debug)]
struct Shelling {
    command: String,
    began: Instant,
    /// The line it is still writing.
    partial: Option<Line>,
    /// Set by the first request to stop it, so a second key press is not a
    /// second request.
    stopping: bool,
}

/// What a question on the screen is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum About {
    /// A call that needs the person's OK.
    Call {
        /// The person is asked about every such call, so there is no
        /// "always".
        each_time: bool,
    },
    /// The plan that the person asked for.
    Plan,
    /// A change the model proposes to a setting.
    Setting {
        /// Whether the person may also save the change.
        can_save: bool,
    },
    /// Something that a project's coordinator wants to start.
    Start {
        /// Whether a limit for the project would answer it.
        can_limit: bool,
        /// Whether it is a new task, and not more for one there is.
        is_new: bool,
    },
    /// A call of an agent in another chat, a task's.
    OfTask {
        /// The task.
        task: u32,
        /// As with a [call](Self::Call).
        each_time: bool,
    },
    /// Whether a project's tasks go on that broke off.
    GoOn {
        /// How many.
        tasks: usize,
    },
    /// A project's instruction file.
    File {
        /// Whether an answer about it stands already.
        answered: bool,
        /// What it is.
        kind: agents_md::Kind,
    },
}

/// What a key said, until it counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice {
    Answer(Answer),
    /// Not now, which only a question about a file can be told.
    Later,
}

#[derive(Debug)]
struct Asking {
    ticket: u64,
    /// The call the question is about.
    call: String,
    tool: String,
    asked: Instant,
    /// Whether the person was typing when the question appeared.
    typing: bool,
    /// The answer a key gave, and how many ticks have passed since with no
    /// other key, until that is enough for it to count.
    chosen: Option<(Choice, u32)>,
    about: About,
    /// What Ctrl+O opens, when the question shows only part of what it is
    /// about. All of it is among the kept outputs then, for as long as the
    /// question is up.
    opens: Option<&'static str>,
    /// Whether the person is writing what goes with their no. The input box
    /// is for that then.
    saying: bool,
    /// Whether what they write is a limit for the project, and not a no.
    limiting: bool,
    /// What the box does not hold now: what they have written so far, or,
    /// while they write it, the message they had begun.
    aside: Composer,
}

impl Asking {
    /// Turns the box over: to what goes with a no, or back to the message.
    fn turn_over(&mut self, composer: &mut Composer) {
        self.saying = !self.saying;
        std::mem::swap(&mut self.aside, composer);
    }

    /// Whether a key read at `at` answers this question. `previous` is when
    /// the key before it was read.
    fn counts(&self, at: Instant, previous: Option<Instant>) -> bool {
        let need = if self.typing {
            QUIET_WHILE_TYPING
        } else {
            QUIET
        };
        // Quiet since the question appeared and since the key before this
        // one. Input that never stops, such as a held key, never answers:
        // nothing waits on it, and a wrong "always" cannot be taken back.
        let since_asked = at.saturating_duration_since(self.asked);
        let quiet_before = previous
            .is_none_or(|previous| at.saturating_duration_since(previous.max(self.asked)) >= need);
        since_asked >= need && quiet_before
    }
}

/// The chat screen's state.
#[derive(Debug)]
pub(crate) struct Screen {
    width: usize,
    height: usize,
    facts: Facts,
    composer: Composer,
    /// What the person entered that waits, oldest first, as the open chat
    /// showed it last.
    queued: MessageQueue<RowId>,
    /// What the person entered that the chat does not have yet, oldest
    /// first, and when: its pictures are being read.
    entered: VecDeque<(String, Instant)>,
    /// Whether the chat is working on a message or command.
    busy: bool,
    /// What of the open chat is drawn.
    chat: seen::Chat,
    /// Lines about a turn that arrived while the model's words before them
    /// had not all been drawn.
    asides: Vec<(Block, Line, usize)>,
    turn: Option<Turn>,
    /// The command of the person's own that is running.
    command: Option<Shelling>,
    /// A command of the chat's own is at work on something that can be
    /// stopped, as `/case` is while the model is asked. Holds whether the
    /// person has asked for it to stop.
    working: Option<bool>,
    /// Whether the person has run a command of their own in this chat.
    ran_own: bool,
    /// After a turn is stopped, what its stream still sends stays hidden
    /// until the next turn begins.
    muted: bool,
    running: Vec<Running>,
    /// Where a request for a summary stands.
    summary: Summary,
    /// The plan last shown.
    plan: Option<Plan>,
    /// Steps the model listed while the person waits for the plan itself.
    steps: Option<Plan>,
    /// What the model said as it asked to end the conversation, until it
    /// says something itself.
    farewell: Option<String>,
    asking: VecDeque<Asking>,
    /// The model's proposals among them, by their tickets.
    proposals: Vec<(u64, ProposalId)>,
    /// How many there have been.
    proposed: u64,
    /// The line of the answer that is still arriving, as the model wrote
    /// it.
    partial: String,
    /// How many rows of that line are in the scrollback already: a
    /// paragraph is one long line, and its rows go up as they fill.
    partial_rows: usize,
    /// Where the answer's markdown has left off.
    markdown: Markdown,
    /// How many rows of the current answer are in the scrollback. The first
    /// row carries the bullet.
    answer_rows: usize,
    /// Blank lines of the answer held back until text follows them, so an
    /// answer never ends in blank lines.
    blanks: usize,
    last_block: Option<Block>,
    notice: Option<(String, Instant)>,
    quit_armed: Option<Instant>,
    last_key: Option<Instant>,
    /// Whether the keys being handled arrived together, as a paste on a
    /// terminal that does not mark pastes does. Nobody answers a question
    /// with several keys at once.
    burst: bool,
    spin: usize,
    /// Tokens the last request to the model took: how full its context is
    /// when nothing better is known.
    context_used: u64,
    /// The size of the conversation and the room the model has for it, when
    /// the model's window is known: as the chat measured it last.
    measured: Option<HistoryRoom>,
    /// The same with what the model has answered since.
    context: Option<HistoryRoom>,
    /// Whether this turn has already said that old messages were left out.
    said_trimmed: bool,
    /// Whether something else came after what the model wrote last.
    starts_anew: bool,
    /// The turn the chat itself is running, once it has started.
    own_turn: Option<TurnId>,
    /// `/settings`: the panel, a change waiting for its word, and whether
    /// the keeper has yet to answer.
    settings: settings::Settings,
    /// `/back`: the panel, and whether the chat goes back.
    back: back::Back,
    /// `/sessions` and `/new`: the change to another chat.
    chats: chats::Chats,
    searching: search::Searching,
    /// The project whose coordinator the chat is with.
    project: project::Project,
    plan_first: plan::PlanFirst,
    /// How many calls of this turn the person said yes to when asked.
    approved: usize,
    /// What the turn's record adds to the line under it.
    brief: Option<Brief>,
    /// Why the turn failed, shown above the line on what it took.
    failure: Vec<Line>,
    /// What the session has spent, when every request could be priced.
    spend: Spends,
    /// What each provider that is a ChatGPT plan has used.
    plans: Plans,
    /// What the chat showed only part of, oldest first, for the person to
    /// open whole.
    kept: Vec<Kept>,
    /// The view of one of them that covers the window, while it is open.
    viewer: Option<Viewer>,
    /// The short form of the setup the chat's last turn was made with.
    setup: Option<String>,
    /// Who answers in the place of the chat's own provider, which could not
    /// when it was last asked.
    stand_in: Option<Arc<AnsweredBy>>,
    /// What is said under the line on what the turn took.
    notes: Vec<Line>,
    /// The web pages the turn that is ending drew on.
    sources: Vec<Line>,
    /// The list of files to point at with `@`.
    files: FileList,
    /// What a name after a `/` can start besides the chat's own commands.
    skills: Skills,
    /// Whether what is typed begins with a `/`.
    lists_skills: bool,
    /// The pictures dropped on the window.
    drops: drops::Drops,
    /// The copied pictures that go with the next message.
    beside: beside::Beside,
    effects: Vec<Effect>,
}

impl Screen {
    pub(crate) fn new(width: usize, height: usize, facts: Facts, history: Vec<String>) -> Self {
        Self {
            width: width.max(20),
            height: height.max(4),
            facts,
            composer: Composer::with_history(history),
            queued: MessageQueue::default(),
            entered: VecDeque::new(),
            busy: false,
            chat: seen::Chat::default(),
            asides: Vec::new(),
            turn: None,
            command: None,
            working: None,
            ran_own: false,
            muted: false,
            running: Vec::new(),
            summary: Summary::No,
            plan: None,
            steps: None,
            farewell: None,
            asking: VecDeque::new(),
            proposals: Vec::new(),
            proposed: 0,
            partial: String::new(),
            partial_rows: 0,
            markdown: Markdown::new(true),
            answer_rows: 0,
            blanks: 0,
            last_block: None,
            notice: None,
            quit_armed: None,
            last_key: None,
            burst: false,
            spin: 0,
            context_used: 0,
            measured: None,
            context: None,
            said_trimmed: false,
            starts_anew: false,
            own_turn: None,
            settings: settings::Settings::default(),
            back: back::Back::default(),
            chats: chats::Chats::default(),
            searching: search::Searching::default(),
            project: project::Project::default(),
            plan_first: plan::PlanFirst::default(),
            approved: 0,
            brief: None,
            failure: Vec::new(),
            spend: Spends::default(),
            plans: Plans::new(),
            kept: Vec::new(),
            viewer: None,
            setup: None,
            stand_in: None,
            notes: Vec::new(),
            sources: Vec::new(),
            files: FileList::default(),
            skills: Skills::default(),
            lists_skills: false,
            drops: drops::Drops::default(),
            beside: beside::Beside::default(),
            effects: Vec::new(),
        }
    }

    /// For a chat that starts below other output, such as a banner: the
    /// first line it prints is set apart from it.
    #[must_use]
    pub(crate) fn below_other_output(mut self) -> Self {
        self.last_block = Some(Block::Note);
        self
    }

    /// For a terminal without colours: the answer's markdown is left as
    /// written, since its marks are then all that says what was meant.
    #[must_use]
    pub(crate) fn with_plain_answers(mut self, plain: bool) -> Self {
        self.markdown = Markdown::new(!plain);
        self
    }

    /// The skills the person can start by name.
    pub(crate) fn knows_skills(&mut self, skills: Skills) {
        self.skills = skills;
    }

    /// The skills, when the person has just begun with a `/`: whoever has
    /// them looks at the folders again.
    pub(crate) fn looks_for_skills(&mut self) -> Option<Skills> {
        let was = self.lists_skills;
        self.lists_skills = self.composer.text().starts_with('/');
        (self.lists_skills && !was).then(|| self.skills.clone())
    }

    /// What there is to say under a message that started a skill: which, and
    /// how to read all of what the model was given.
    fn show_started(&mut self, skill: Option<&Arc<StartedSkill>>) {
        let Some(skill) = skill else { return };
        self.print(Block::User, started_line(skill), 2);
        let name = make_safe(&skill.name);
        self.keep(Kept {
            title: Line::of(Tone::Brand, "› ").with(Tone::Strong, format!("The skill {name}")),
            rows: text_rows(skill),
            asked: None,
        });
    }

    /// What the last change asks the actor to do, in order.
    pub(crate) fn take_effects(&mut self) -> Vec<Effect> {
        std::mem::take(&mut self.effects)
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn height(&self) -> usize {
        self.height
    }

    pub(crate) fn resized(&mut self, width: usize, height: usize) {
        self.width = width.max(20);
        self.height = height.max(4);
    }

    // ---------------------------------------------------------------------
    // The loop
    // ---------------------------------------------------------------------

    /// A command of the chat's own has started work that Ctrl+C or Esc
    /// stops. It is over when the command is.
    pub(crate) fn work_began(&mut self) {
        self.working = Some(false);
    }

    /// Whether the person asked for that work to stop.
    pub(crate) fn work_was_stopped(&self) -> bool {
        self.working == Some(true)
    }

    /// The loop has something to say: the outcome of a command, or why a
    /// turn failed.
    pub(crate) fn say(&mut self, lines: Vec<Line>) {
        // With nothing to say, the row that is being written goes on.
        if lines.is_empty() {
            return;
        }
        self.flush_partial();
        for line in lines {
            let hang = hang_of(&line);
            self.print(Block::Note, line, hang);
        }
    }

    /// Something happened to a turn. Returns whether the screen changed.
    ///
    /// For the size of its context, only the chat's own turn counts. A turn
    /// the model delegates to another agent publishes the same events about
    /// its own history, and that is not this conversation's.
    pub(crate) fn lifecycle(&mut self, event: &TurnLifecycle, now: Instant) -> bool {
        if let TurnLifecycle::ToolStarted {
            turn_id,
            tool_call_id,
            tool_name,
            arguments,
            ..
        } = event
        {
            // The chat's own calls are drawn from the open chat. These are
            // an agent's that the model gave a part of the work.
            if !self.is_another_turn(turn_id) {
                return false;
            }
            let call = ToolCall {
                id: tool_call_id.clone(),
                name: tool_name.clone(),
                arguments: arguments.clone(),
            };
            self.tool_called(&call, now);
            return true;
        }
        let (TurnLifecycle::ContextCompacting { turn_id }
        | TurnLifecycle::ContextCompacted { turn_id, .. }
        | TurnLifecycle::ContextTrimmed { turn_id, .. }) = event
        else {
            return false;
        };
        if self.own_turn.as_ref() != Some(turn_id) {
            return false;
        }
        match event {
            TurnLifecycle::ContextCompacting { .. } => self.summarizing(now),
            TurnLifecycle::ContextCompacted {
                tokens_before,
                tokens_after,
                messages_elided,
                ..
            } => self.summarized(*messages_elided, *tokens_before, *tokens_after, now),
            TurnLifecycle::ContextTrimmed { .. } => self.trimmed(),
            _ => {}
        }
        true
    }

    /// A call of an agent that the model gave a part of the work is over.
    pub(crate) fn helper_finished(&mut self, result: &LLMStreamToolResult, now: Instant) {
        if self.is_another_turn(&result.turn_id) {
            self.tool_finished(result, now);
        }
    }

    /// Whether this is a turn inside the one that runs.
    fn is_another_turn(&self, turn: &TurnId) -> bool {
        self.turn.is_some() && self.own_turn.as_ref().is_some_and(|own| own != turn)
    }

    /// How large the conversation is and how much room the model has for
    /// it, as the chat measured it last. Nothing is known once another model
    /// is to answer, or the chat was cleared or taken back.
    pub(crate) fn context(&mut self, measured: Option<HistoryRoom>) {
        if self.measured == measured {
            return;
        }
        if measured.is_none() {
            self.context_used = 0;
        }
        self.measured = measured;
        self.context = measured;
    }

    /// What the session has spent so far, or `None` when that is not
    /// known: a provider without a price has answered.
    pub(crate) fn spent(&mut self, spend: impl Into<Spends>) {
        self.spend = spend.into();
    }

    /// A cap on a provider changed, so the figures against such caps are
    /// not known until the next turn has told them. The row shows the
    /// session's until then.
    pub(crate) fn provider_caps_changed(&mut self) {
        self.spend.on.clear();
    }

    /// The cap changed. What was spent is told again after the next turn,
    /// and the row must not name the old cap until then.
    pub(crate) fn cap_changed(&mut self, dollars: Option<f64>) {
        if let Some(spend) = &mut self.spend.all {
            spend.cap_microusd = dollars.map(|cap| (cap * 1_000_000.0).round() as u64);
        }
    }

    /// What each provider that is a ChatGPT plan has used so far. The row
    /// shows the one that is answering.
    pub(crate) fn plans(&mut self, plans: Plans) {
        self.plans = plans;
    }

    /// Another provider answers from now on.
    pub(crate) fn provider_changed(&mut self, provider: String) {
        self.facts.provider = provider;
    }

    /// The setup the chat's turns are made with, in its short form, once
    /// one is known: after the first turn, or from the last turn of a chat
    /// that is taken up again.
    pub(crate) fn set_up(&mut self, setup: Option<String>) {
        self.setup = setup;
    }

    /// What to say under the line on what the turn that is ending took,
    /// such as that its setup changed. Told before
    /// [`turn_over`](Self::turn_over), which shows it.
    pub(crate) fn noted(&mut self, lines: Vec<Line>) {
        self.notes = lines;
    }

    /// The web pages the turn that is ending drew on, shown above the
    /// line on what it took. Told before [`turn_over`](Self::turn_over).
    pub(crate) fn sourced(&mut self, lines: Vec<Line>) {
        self.sources = lines;
    }

    /// What the record of the turn that is ending adds to the line under
    /// it. Told before [`turn_over`](Self::turn_over).
    pub(crate) fn recorded(&mut self, brief: Brief) {
        self.brief = Some(brief);
    }

    /// Why the turn that is ending failed. Told before
    /// [`turn_over`](Self::turn_over), which shows it.
    pub(crate) fn failed_because(&mut self, lines: Vec<Line>) {
        self.failure = lines;
    }

    pub(crate) fn turn_began(&mut self, own: Option<TurnId>, now: Instant) {
        self.muted = false;
        self.said_trimmed = false;
        self.starts_anew = false;
        self.own_turn = own;
        self.approved = 0;
        self.brief = None;
        self.failure.clear();
        self.notes.clear();
        self.sources.clear();
        self.answer_rows = 0;
        self.blanks = 0;
        self.turn = Some(Turn {
            began: now,
            step: Step::Waiting,
            step_began: now,
            heard: now,
            stopping: false,
            agents_waiting: 0,
            tools: 0,
            tokens_in: 0,
            tokens_out: 0,
            incomplete: false,
        });
    }

    /// The turn is over.
    pub(crate) fn turn_over(&mut self, ended: Ended, now: Instant) {
        // The model asked to end the conversation and then said nothing
        // more: its goodbye is its answer.
        if let Some(farewell) = self.farewell.take() {
            self.token(&format!("{farewell}\n"), now);
        }
        self.flush_partial();
        self.print_asides();
        self.steps_after_all();
        // Calls start in the order they were made, each once the one
        // before it is past its question. So the first call still waiting
        // for an answer never ran, and neither did any after it; the ones
        // before it had started and were cut short.
        let mut started = true;
        for tool in std::mem::take(&mut self.running) {
            started &= !tool.waiting;
            let line = Line::of(Tone::Dim, "  – ")
                .with(Tone::Dim, tool.name)
                .with(Tone::Dim, "  ")
                .with(Tone::Dim, tool.detail)
                .with(Tone::Dim, if started { "  stopped" } else { "  not run" });
            self.print(Block::Tool, line, 6);
        }
        if ended == Ended::Stopped {
            self.muted = true;
        }
        let failure = std::mem::take(&mut self.failure);
        let explained = !failure.is_empty();
        for line in failure {
            self.print(Block::Note, line, 2);
        }
        let brief = self.brief.take();
        let notes = std::mem::take(&mut self.notes);
        let sources = std::mem::take(&mut self.sources);
        let Some(turn) = self.turn.take() else {
            return;
        };
        let took = elapsed(now.saturating_duration_since(turn.began).as_secs());
        let summary = match (ended, &brief) {
            // A turn that failed is explained by the lines above. What it
            // took is said as well once there is a record to point to.
            (Ended::Failed, None) => None,
            (Ended::Stopped, _) => {
                let mut parts = vec![format!("stopped after {took}")];
                parts.extend(brief.unwrap_or_default().parts(None));
                Some(parts.join(" · "))
            }
            (Ended::Completed | Ended::Failed, _) => {
                Some(summarize(&turn, &took, self.approved, brief.as_ref()))
            }
        };
        // Under the answer and above what the turn took: where the answer
        // came from is part of the answer.
        for line in sources {
            self.print(Block::Note, line, 20);
        }
        if let Some(summary) = summary {
            // Set apart from the reason the turn failed, which is a note
            // like it and would otherwise run into it.
            if explained {
                self.effects.push(Effect::Print {
                    line: Line::new(),
                    hang: 0,
                });
            }
            self.print(Block::Note, Line::of(Tone::Dim, format!("  {summary}")), 2);
        }
        for line in notes {
            self.print(Block::Note, line, 2);
        }
    }

    // ---------------------------------------------------------------------
    // The person's own commands
    // ---------------------------------------------------------------------

    /// A command the person entered has started.
    pub(crate) fn command_began(&mut self, command: &str, now: Instant) {
        self.ran_own = true;
        self.command = Some(Shelling {
            command: command.to_string(),
            began: now,
            partial: None,
            stopping: false,
        });
    }

    /// The command printed something: lines that ended, and the line it is
    /// still writing.
    pub(crate) fn command_printed(&mut self, lines: Vec<Line>, partial: Option<Line>) {
        let Some(command) = self.command.as_mut() else {
            return;
        };
        command.partial = partial;
        for line in lines {
            let mut row = Line::plain("  ");
            row.0.extend(line.0);
            self.print(Block::Shell, row, 2);
        }
    }

    /// The command is over. One line says how it went, and that the model
    /// will read it: what a command prints can hold what the person would
    /// not have typed to the model.
    pub(crate) fn command_ended(&mut self, ending: &Ending, shared: Shared, now: Instant) {
        let took = self
            .command
            .take()
            .map(|command| now.saturating_duration_since(command.began))
            .filter(|took| *took >= Duration::from_secs(1))
            .map(|took| elapsed(took.as_secs()));
        let mut line = Line::plain("  ");
        let mut seen_by_model = true;
        match ending {
            Ending::Exited(Some(0)) => line.push(Tone::Good, "✓ done"),
            Ending::Exited(Some(code)) => line.push(Tone::Bad, format!("✗ exit {code}")),
            Ending::Exited(None) => line.push(Tone::Bad, "✗ ended by a signal"),
            Ending::Stopped => line.push(Tone::Dim, "– stopped"),
            Ending::NeedsTerminal => {
                line.push(
                    Tone::Bad,
                    "✗ stopped: this opens a full-screen program, and the chat keeps the \
                     terminal. Run it in a terminal of its own.",
                );
            }
            Ending::Busy => {
                line.push(Tone::Bad, "✗ did not run: another command is still running");
                seen_by_model = false;
            }
            Ending::Failed(reason) => {
                line.push(Tone::Bad, format!("✗ did not run: {reason}"));
                seen_by_model = false;
            }
        }
        let mut notes: Vec<String> = took.into_iter().collect();
        if seen_by_model {
            notes.push(match shared.left_out {
                0 => "the model will see this".to_string(),
                left_out => format!(
                    "the model will see {} of its {} lines",
                    count((shared.lines - left_out) as u64),
                    count(shared.lines as u64),
                ),
            });
        }
        for note in notes {
            line.push(Tone::Dim, format!(" · {note}"));
        }
        self.print(Block::Shell, line, 4);
    }

    /// Whether what is in the input box is a command for the person's own
    /// shell.
    fn writing_command(&self) -> bool {
        // While a change to a setting waits for its word, or a question for
        // what goes with a no, what is typed is an answer to that and nothing else, whatever it starts with.
        // A coordinator's chat has no shell of the person's.
        self.facts.place != Place::Project
            && !self.settings.holds_the_box()
            && !self.is_saying()
            && self.composer.text().starts_with(shell::MARK)
    }

    // ---------------------------------------------------------------------
    // The turn's events
    // ---------------------------------------------------------------------

    /// The model writes again, after something else.
    fn writes_anew(&mut self) {
        self.flush_partial();
        self.print_asides();
        self.answer_rows = 0;
        self.blanks = 0;
    }

    /// A request went to the model. The last of what it wrote before may
    /// still be on its way here.
    pub(crate) fn round_began(&mut self, now: Instant) {
        if self.muted {
            return;
        }
        // The request for a summary begins like any other. The row keeps
        // saying what it is for until the request after it begins.
        let summary = std::mem::replace(&mut self.summary, Summary::No);
        if summary == Summary::Asked {
            self.summary = Summary::Sent;
        } else {
            self.step(Step::Waiting, now);
        }
    }

    /// The model was asked to summarize the older part of the history.
    pub(crate) fn summarizing(&mut self, now: Instant) {
        if self.muted {
            return;
        }
        self.summary = Summary::Asked;
        self.step(Step::Summarizing, now);
    }

    /// Older messages were replaced by a summary of them.
    pub(crate) fn summarized(&mut self, messages: u64, before: u64, after: u64, now: Instant) {
        self.summary = Summary::No;
        self.step(Step::Waiting, now);
        if self.muted {
            return;
        }
        let line = Line::dim(format!(
            "  ◦ {messages} older {} summarized to fit the model's context ({} → {} tokens)",
            if messages == 1 {
                "message was"
            } else {
                "messages were"
            },
            count(before),
            count(after),
        ));
        self.aside(Block::Note, line, 4);
    }

    /// Older parts of the conversation did not fit and were left out of a
    /// request. Said once a turn: every later request of the turn leaves
    /// them out too.
    pub(crate) fn trimmed(&mut self) {
        if self.muted || std::mem::replace(&mut self.said_trimmed, true) {
            return;
        }
        let line = Line::dim(
            "  ◦ the model's context is full: older parts of this conversation are left out of \
             what it is sent, and it no longer sees them. /clear starts over",
        );
        self.aside(Block::Note, line, 4);
    }

    /// The model reported what a request used.
    pub(crate) fn round_ended(&mut self, tokens_in: u64, tokens_out: u64) {
        if tokens_in + tokens_out > 0 {
            self.context_used = tokens_in + tokens_out;
        }
        // The history was measured as the request went out. What came back
        // is part of it from here on.
        if let Some(room) = self.context.as_mut() {
            room.used += tokens_out;
        }
        if let Some(turn) = self.turn.as_mut() {
            turn.tokens_in += tokens_in;
            turn.tokens_out += tokens_out;
        }
    }

    /// Part of the answer arrived.
    pub(crate) fn token(&mut self, text: &str, now: Instant) {
        if self.muted {
            return;
        }
        if let Some(turn) = self.turn.as_mut() {
            turn.heard = now;
        }
        self.step(Step::Writing, now);
        if !text.trim().is_empty() {
            self.farewell = None;
        }
        self.partial.push_str(text);
        while let Some(end) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=end).collect();
            self.answer_line(line.trim_end_matches(['\n', '\r']));
        }
        // A table ends where a line begins that is not one of its rows. It
        // is laid out now, not when that line is finished.
        let begun = self.partial.trim_start();
        if self.markdown.in_table() && !begun.is_empty() && !begun.starts_with('|') {
            for piece in self.markdown.end_table(self.answer_room()) {
                self.answer_piece(&piece, 0);
            }
        }
        // A paragraph is one long line. Its full rows go to the scrollback
        // as they fill, and only the row being written stays down here.
        if let Some(piece) = self.markdown.preview(&self.partial) {
            let rows = self.answer_rows_of(&piece);
            let full = rows.len().saturating_sub(1);
            if full > self.partial_rows {
                let first = self.partial_rows;
                self.partial_rows = full;
                self.answer_print(&rows[first..full]);
            }
        }
    }

    /// The chat's own turn went on. Each piece is told once, in order.
    pub(crate) fn turn_went_on(&mut self, news: &[News<'_>], now: Instant) {
        for piece in news {
            match piece {
                News::StartsOver => {
                    let said = format!("  ({})", super::STARTS_OVER);
                    self.say(vec![Line::dim(said)]);
                }
                News::Wrote(text) => {
                    self.steps_after_all();
                    if std::mem::take(&mut self.starts_anew) {
                        self.writes_anew();
                    }
                    self.token(text, now);
                }
                News::Called(tool) => {
                    let call = ToolCall {
                        id: tool.call.clone(),
                        name: tool.name.clone(),
                        arguments: tool.arguments.clone(),
                    };
                    self.tool_called(&call, now);
                }
                News::Returned(tool) => {
                    if let Some(returned) = &tool.result {
                        self.tool_finished(Finished::of(tool, returned), now);
                    }
                }
                News::WentIn(added) => {
                    self.flush_partial();
                    self.show_question(&added.said);
                    self.goes_with(None, &added.said.text);
                }
            }
            if !matches!(piece, News::Wrote(_)) {
                self.print_asides();
            }
            // What the model writes after anything else is a paragraph of
            // its own, with a mark of its own.
            self.starts_anew = !matches!(piece, News::Wrote(_));
        }
    }

    /// The model asked for a tool.
    pub(crate) fn tool_called(&mut self, call: &ToolCall, now: Instant) {
        if self.muted {
            return;
        }
        self.flush_partial();
        // Leaving is the person's choice, so the model's request to end
        // the conversation is not shown as work: only its goodbye is kept,
        // in case the model says nothing after it.
        if call.name == EXIT_CONVERSATION_TOOL {
            self.farewell = call
                .arguments
                .get("farewell")
                .and_then(|farewell| farewell.as_str())
                .map(str::trim)
                .filter(|farewell| !farewell.is_empty())
                .map(str::to_string);
            return;
        }
        if let Some(turn) = self.turn.as_mut() {
            turn.tools += 1;
            turn.heard = now;
        }
        self.running.push(Running {
            id: call.id.clone(),
            name: call.name.clone(),
            detail: self.detail_of(&call.arguments),
            args: call.arguments.clone(),
            began: now,
            waiting: false,
            seen: false,
        });
        self.step(Step::Tool, now);
    }

    /// The few words that say what a call is about. A path inside the
    /// workspace loses the workspace, so it reads as the person would type
    /// it.
    fn detail_of(&self, arguments: &serde_json::Value) -> String {
        let detail = tool_render::args_preview(arguments);
        let is_path = arguments.get("path").and_then(|path| path.as_str()) == Some(&detail);
        let inside = self
            .facts
            .workspace
            .as_deref()
            .filter(|_| is_path)
            .and_then(|workspace| std::path::Path::new(&detail).strip_prefix(workspace).ok())
            .map(|rest| rest.display().to_string())
            .filter(|rest| !rest.is_empty());
        inside.unwrap_or(detail)
    }

    /// A tool finished, or was refused.
    ///
    /// The call gets one line: what ran, and a few words on how it went.
    /// Under it goes only what is worth reading, such as the diff of an
    /// edit or the end of a command's output.
    pub(crate) fn tool_finished<'a>(&mut self, result: impl Into<Finished<'a>>, now: Instant) {
        let result = &result.into();
        if self.muted || result.tool == EXIT_CONVERSATION_TOOL {
            return;
        }
        // What the model wrote travels another way than its calls, so the
        // last words before a call can arrive after it.
        self.flush_partial();
        let ran = self
            .running
            .iter()
            .position(|tool| tool.id == result.call)
            .map(|at| self.running.remove(at));
        if result.tool == PRESENT_PLAN_TOOL && self.plan_finished(result.success, ran.as_ref()) {
            if self.running.is_empty() {
                self.step(Step::Waiting, now);
            }
            return;
        }
        let args = ran
            .as_ref()
            .map_or(&serde_json::Value::Null, |ran| &ran.args);
        let view = tool_view::view(args, result.success, result.summary, result.output);
        let view = searched_without_setup(result)
            .or_else(|| said_no(result))
            .unwrap_or(view);
        let (mark, tone) = if view.failed {
            ("✗", Tone::Bad)
        } else {
            ("✓", Tone::Good)
        };
        let mut head = Line::plain("  ").with(tone, mark).with(Tone::Plain, " ");
        head.push(Tone::Strong, make_safe(result.tool).replace('\n', " "));
        let mut note = view.note;
        if let Some(ran) = &ran {
            head.push(Tone::Plain, format!("  {}", ran.detail));
            let took = now.saturating_duration_since(ran.began);
            if took >= Duration::from_secs(1) {
                if !note.is_empty() {
                    note.push_str(" · ");
                }
                note.push_str(&elapsed(took.as_secs()));
            }
        }
        if let Some(rows) = view.whole {
            self.keep(Kept {
                title: head.clone(),
                rows,
                asked: None,
            });
        }
        let note = Line::of(if view.failed { Tone::Bad } else { Tone::Dim }, note);
        // An edit the person has just read line by line in the question
        // is not drawn a second time under its result.
        let seen = ran.as_ref().is_some_and(|ran| ran.seen) && !view.failed;
        let mut body = if seen { Vec::new() } else { view.body };
        // The note ends the call's line, in a column that a wide terminal
        // does not move out of sight of the name.
        let room = self.width.saturating_sub(1).min(NOTE_COLUMN);
        if note.width() == 0 {
            // Nothing to set at the end of the line, and no spaces to
            // reach there: a narrower window would wrap them.
            self.print(Block::Tool, head, 6);
        } else if head.width() + 2 + note.width() <= room {
            self.print(Block::Tool, spread(head, note, room), 6);
        } else {
            self.print(Block::Tool, head, 6);
            body.insert(0, note);
        }
        // Each row under it is cut to the width: a diff or a command's
        // output that wraps is harder to read than one that is cut.
        let row_room = self.width.saturating_sub(1).max(8);
        for row in body {
            let mut line = Line::plain("      ");
            line.0.extend(row.0);
            let line = if view.prose { line } else { line.fit(row_room) };
            self.print(Block::Tool, line, 6);
        }
        if self.running.is_empty() {
            self.step(Step::Waiting, now);
        }
    }

    /// The model published its plan.
    pub(crate) fn plan_updated(&mut self, plan: &Plan) {
        // A plan sent again as it was is already on the screen.
        if self.muted || self.plan.as_ref() == Some(plan) {
            return;
        }
        // The person asked to read the plan itself. The steps are shown when
        // that does not come.
        if self.plan_comes_first() {
            self.steps = Some(plan.clone());
            return;
        }
        self.show_steps(plan);
    }

    /// Shows the steps that waited for the plan, since something else came.
    fn steps_after_all(&mut self) {
        if let Some(steps) = self.steps.take() {
            self.show_steps(&steps);
        }
    }

    fn show_steps(&mut self, plan: &Plan) {
        self.plan = Some(plan.clone());
        let mut head = Line::plain("  ").with(
            Tone::Strong,
            format!("plan {}/{}", plan.completed_count(), plan.step_count()),
        );
        if let Some(note) = plan.note() {
            head.push(Tone::Dim, format!("  {note}"));
        }
        self.aside(Block::Tool, head, 4);
        for step in plan.steps() {
            let (mark, tone) = match step.status() {
                PlanStepStatus::Completed => ("✓", Tone::Dim),
                PlanStepStatus::InProgress => ("▸", Tone::Accent),
                PlanStepStatus::Pending => ("○", Tone::Dim),
            };
            let line = Line::plain("    ").with(tone, format!("{mark} {}", step.title()));
            self.aside(Block::Tool, line, 6);
        }
    }

    // ---------------------------------------------------------------------
    // Approval questions
    // ---------------------------------------------------------------------

    /// A tool call is waiting for a yes.
    pub(crate) fn asked(&mut self, call: &AskedCall, now: Instant) {
        // A question is not asked behind a cover.
        self.viewer = None;
        self.flush_partial();
        let typing = self
            .last_key
            .is_some_and(|key| now.saturating_duration_since(key) < TYPING);
        let mut head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " ");
        let tool_name = make_safe(&call.tool).replace('\n', " ");
        let plan = plan_in(&call.tool, &call.arguments);
        let mut opens = None;
        let mut whole_edit = None;
        if let Some(plan) = plan {
            self.steps = None;
            // All of it: it is what they asked to read.
            head.push(Tone::Strong, "The plan");
            head.push(Tone::Dim, "  nothing is changed before your yes");
            self.print(Block::Tool, head, 6);
            for row in self.plan_rows(plan) {
                self.print(Block::Tool, row, 6);
            }
        } else {
            head.push(Tone::Strong, tool_name.clone());
            head.push(Tone::Dim, "  needs your OK");
            self.print(Block::Tool, head.clone(), 6);
            let shown = question::rows(&call.tool, &call.arguments);
            opens = self.keep_whole(call.ticket, question::WHOLE_CALL, head, shown.whole);
            for row in shown.rows {
                let mut line = Line::plain("      ");
                line.0.extend(row.0);
                self.print(Block::Tool, line, 8);
            }
            whole_edit = Some(shown.whole_edit);
        }
        if let Some(tool) = self.running.iter_mut().find(|tool| tool.id == call.call) {
            tool.waiting = true;
            tool.seen = whole_edit.unwrap_or(true);
        }
        self.asking.push_back(Asking {
            ticket: call.ticket,
            call: call.call.clone(),
            tool: tool_name,
            asked: now,
            typing,
            chosen: None,
            about: if plan.is_some() {
                About::Plan
            } else {
                About::Call {
                    each_time: call.each_time,
                }
            },
            opens,
            saying: false,
            limiting: false,
            aside: Composer::default(),
        });
    }

    /// The model proposes a change to one of its own settings. Returns what
    /// the question is called here.
    pub(crate) fn asked_setting(&mut self, question: &ProposeSetting, now: Instant) -> u64 {
        // Counted down from the top, so that no ticket is one of the
        // approval desk's, which count up.
        self.proposed += 1;
        let ticket = u64::MAX - self.proposed;
        self.proposals.push((ticket, question.id.clone()));
        // A question is not asked behind a cover.
        self.viewer = None;
        self.flush_partial();
        let typing = self
            .last_key
            .is_some_and(|key| now.saturating_duration_since(key) < TYPING);
        let room = self.width.saturating_sub(8).max(20);
        let head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " The model asks to change ")
            .with(Tone::Strong, question.name)
            .with(Tone::Dim, "  needs your OK");
        self.print(Block::Tool, head.clone(), 6);
        let shown = question::proposal_rows(question, room);
        let called = question::WHOLE_PROPOSAL;
        let opens = self.keep_whole(ticket, called, head, shown.whole);
        for row in shown.rows {
            let mut line = Line::plain("      ");
            line.0.extend(row.0);
            self.print(Block::Tool, line, 8);
        }
        self.asking.push_back(Asking {
            ticket,
            call: String::new(),
            tool: question.name.to_string(),
            asked: now,
            typing,
            chosen: None,
            about: About::Setting {
                can_save: question.can_save,
            },
            opens,
            saying: false,
            limiting: false,
            aside: Composer::default(),
        });
        ticket
    }

    /// The project's instruction file waits for the person to say whether
    /// the model gets it.
    pub(crate) fn asked_file(&mut self, ticket: u64, question: &FileQuestion, now: Instant) {
        // A question is not asked behind a cover.
        self.viewer = None;
        self.flush_partial();
        let typing = self
            .last_key
            .is_some_and(|key| now.saturating_duration_since(key) < TYPING);
        let head = Line::plain("  ")
            .with(Tone::Busy, "?")
            .with(Tone::Plain, " ")
            .with(Tone::Strong, question.called.clone())
            .with(Tone::Dim, format!(" {}", question.why));
        self.print(Block::Tool, head.clone(), 6);
        for place in &question.places {
            let line = Line::plain("      ").with(Tone::Accent, place.clone());
            self.print(Block::Tool, line, 8);
        }
        for text in &question.text {
            let line = Line::plain("      ")
                .with(Tone::Dim, "│ ")
                .with(Tone::Plain, text.clone());
            self.print(Block::Tool, line, 8);
        }
        if question.whole.is_some() {
            let note = Line::plain("      ").with(Tone::Busy, agents_md::SHORTENED);
            self.print(Block::Tool, note, 8);
        }
        let whole = question.whole.as_deref().map(agents_md::plain);
        let opens = self.keep_whole(ticket, agents_md::WHOLE_FILE, head, whole);
        self.asking.push_back(Asking {
            ticket,
            call: String::new(),
            tool: question.called.clone(),
            asked: now,
            typing,
            chosen: None,
            about: About::File {
                answered: question.answered,
                kind: question.kind,
            },
            opens,
            saying: false,
            limiting: false,
            aside: Composer::default(),
        });
    }

    /// The call a question was about has been abandoned.
    pub(crate) fn withdrawn(&mut self, ticket: u64, now: Instant) {
        let Some(at) = self
            .asking
            .iter()
            .position(|asking| asking.ticket == ticket)
        else {
            return;
        };
        let gone = self.asking.remove(at);
        if let Some(mut gone) = gone.filter(|gone| gone.saying) {
            gone.turn_over(&mut self.composer);
            if gone.limiting {
                gone.aside.clear();
            }
            // Words nobody waits for any more are still the person's. They
            // stay in the box, unless a message was already in it.
            if self.composer.is_empty() {
                self.composer.set(gone.aside.text());
            }
        }
        self.let_go_of_whole(ticket);
        if self.is_of_the_project(ticket) {
            self.effects.push(Effect::Heard(ticket));
        } else {
            self.answered_with(ticket, Answer::No, None);
        }
        if at == 0 {
            // The question changed under the person's hand. A key on its
            // way to the one that left must not answer the one that took
            // its place, so that one waits as long as it would for someone
            // in the middle of typing.
            self.next_question(now, true);
        }
    }

    /// Another question has reached the top. Its own wait for quiet starts
    /// now, and nothing chosen for the one before it carries over.
    fn next_question(&mut self, now: Instant, unexpected: bool) {
        if let Some(next) = self.asking.front_mut() {
            next.asked = now;
            next.typing = unexpected;
            next.chosen = None;
        }
    }

    /// Answers the question on top, with a no in the words the person wrote
    /// when there are any.
    fn answer(&mut self, choice: Choice, words: Option<String>, now: Instant) {
        let Some(mut asking) = self.asking.pop_front() else {
            return;
        };
        if asking.saying {
            asking.turn_over(&mut self.composer);
        }
        self.let_go_of_whole(asking.ticket);
        let answer = match (choice, asking.about) {
            (choice, About::File { answered, kind }) => {
                let done = |said| agents_md::outcome(said, answered, kind);
                self.answer_about_file(asking.ticket, choice, done, now);
                return;
            }
            (choice, About::GoOn { .. }) => {
                self.answered_going_on(&asking, choice, now);
                return;
            }
            (Choice::Answer(answer), _) => answer,
            // Only a question about a file takes it.
            (Choice::Later, _) => Answer::No,
        };
        if matches!(asking.about, About::Start { .. } | About::OfTask { .. }) {
            self.answered_of_project(&asking, answer, words, now);
            return;
        }
        let (mark, tone, said) = match (answer, asking.about) {
            (Answer::Yes, About::Setting { .. }) => ("✓", Tone::Good, "yes, for this chat"),
            (Answer::Always, About::Setting { .. }) => {
                ("✓", Tone::Good, "yes, saved as the default")
            }
            (Answer::No, About::Setting { .. }) => ("✗", Tone::Bad, "no, nothing changes"),
            (Answer::No, About::Plan) => ("✗", Tone::Bad, plan::outcome(answer)),
            (_, About::Plan) => ("✓", Tone::Good, plan::outcome(answer)),
            (Answer::Yes, _) => ("✓", Tone::Good, "allowed"),
            (Answer::Always, _) => ("✓", Tone::Good, "allowed for the rest of this session"),
            (Answer::No, _) => ("✗", Tone::Bad, "not allowed"),
        };
        let mut line = Line::plain("      ").with(tone, mark);
        // Words with a no to a setting go into the turn as the person's next
        // message, and are printed as that.
        let quoted = words
            .as_deref()
            .filter(|_| !matches!(asking.about, About::Setting { .. }));
        match quoted {
            Some(words) => {
                line.push(
                    Tone::Dim,
                    match asking.about {
                        About::Plan => " you want it different: ",
                        _ => " you said no: ",
                    },
                );
                line.push(Tone::Plain, on_one_line(words));
            }
            None => line.push(Tone::Dim, format!(" {said}")),
        }
        self.print(Block::Tool, line, 8);
        let answer = match (asking.about, answer) {
            // Before the yes, which ends the wait for a plan.
            (About::Plan, Answer::Always) => {
                self.effects.push(Effect::Guard(Guard::EachChange));
                Answer::Yes
            }
            (_, answer) => answer,
        };
        self.answered_with(asking.ticket, answer, words);
        // A proposal is not a call, and is not counted as one approved.
        if matches!(asking.about, About::Call { .. }) && answer != Answer::No {
            self.approved += 1;
        }
        // The call's own time starts now, not when it began to wait. One
        // that was refused stays as it is until its result says so.
        if answer != Answer::No {
            for tool in self
                .running
                .iter_mut()
                .filter(|tool| tool.id == asking.call)
            {
                tool.began = now;
                tool.waiting = false;
            }
        }
        self.next_question(now, false);
    }

    /// Passes an answer on to whoever asked.
    fn answered_with(&mut self, ticket: u64, answer: Answer, words: Option<String>) {
        let of = self.proposals.iter().position(|(of, _)| *of == ticket);
        self.effects.push(match of {
            Some(at) => Effect::AnswerSetting {
                ticket,
                id: self.proposals.remove(at).1,
                answer,
                words,
            },
            None => Effect::Answer {
                ticket,
                answer,
                words,
            },
        });
    }

    /// Answers a question about a project's instruction file.
    fn answer_about_file(
        &mut self,
        ticket: u64,
        choice: Choice,
        done: impl Fn(Said) -> &'static str,
        now: Instant,
    ) {
        let (mark, tone, said) = match choice {
            Choice::Answer(Answer::No) => ("✗", Tone::Bad, Said::LeaveOut),
            Choice::Answer(_) => ("✓", Tone::Good, Said::Use),
            Choice::Later => ("○", Tone::Dim, Said::Later),
        };
        let line = Line::plain("      ")
            .with(tone, mark)
            .with(Tone::Dim, format!(" {}", done(said)));
        self.print(Block::Tool, line, 6);
        self.effects.push(Effect::SaidOfFile { ticket, said });
        self.next_question(now, false);
    }

    // ---------------------------------------------------------------------
    // The keyboard
    // ---------------------------------------------------------------------

    /// Whether the box holds what goes with a no.
    fn is_saying(&self) -> bool {
        self.asking.front().is_some_and(|asking| asking.saying)
    }

    /// Whether a question is waiting for its answer.
    pub(crate) fn is_asking(&self) -> bool {
        !self.asking.is_empty()
    }

    /// What the terminal reported in one read: keys, pastes and changes of
    /// size, each with when it was read.
    pub(crate) fn input(&mut self, events: &[(Event, Instant)]) {
        let keys = events
            .iter()
            .filter(
                |(event, _)| matches!(event, Event::Key(key) if key.kind != KeyEventKind::Release),
            )
            .count();
        self.burst = keys > 1;
        for (event, at) in events {
            match event {
                Event::Key(key) => self.key(*key, *at),
                Event::Paste(text) => self.pasted(text, *at),
                Event::Resize(width, height) => {
                    self.resized(usize::from(*width), usize::from(*height));
                }
                _ => {}
            }
        }
        self.burst = false;
    }

    /// Text arrived as one paste.
    pub(crate) fn pasted(&mut self, text: &str, at: Instant) {
        self.last_key = Some(at);
        // A paste is never an answer to a question, and it is not typed
        // into a box that is not taking input.
        if self.takes_text() {
            let (before, at) = (self.composer.text().to_string(), self.composer.cursor());
            self.composer.insert_str(text);
            self.look_for_files(false);
            self.ask_about_paste(&before, at);
        } else if self.asking.is_empty() && self.viewer.is_none() {
            self.settings.pasted(text);
            self.chats.pasted(text);
            self.searching.pasted(text);
        }
    }

    /// Whether what is typed goes into the box.
    fn takes_text(&self) -> bool {
        self.asking.front().is_none_or(|asking| asking.saying)
            && self.viewer.is_none()
            && !self.settings.panel_is_open()
            && !self.back.holds_the_box()
            && !self.chats.holds_the_box()
            && !self.searching.is_on()
    }

    /// A key was pressed. `at` is when it was read from the terminal.
    pub(crate) fn key(&mut self, key: KeyEvent, at: Instant) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        let before = self.files.is_on().then(|| self.composer.text().to_string());
        self.press(key, at);
        self.forget_drops();
        if let Some(before) = before {
            self.look_for_files(is_typing(key) && before != self.composer.text());
        }
    }

    fn press(&mut self, key: KeyEvent, at: Instant) {
        let previous = self.last_key.replace(at);
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        // A key that opens an output, or is pressed over one, is still a
        // key pressed right behind an answer: the answer is taken back, as
        // it is by any other key, and the question waits for them to stop.
        if self.viewer.is_some() || (control && key.code == KeyCode::Char('o')) {
            if let Some(asking) = self.asking.front_mut() {
                if asking.chosen.take().is_some() {
                    asking.typing = true;
                    asking.asked = at;
                }
            }
        }
        // While an output covers the window every key is for it: none is
        // typed into the box, and none answers a question.
        if let Some(viewer) = &mut self.viewer {
            match viewer.key(key, &self.kept, self.width, self.height) {
                Did::Stayed => {}
                Did::Closed => self.viewer = None,
                Did::Printed => {
                    let at = viewer.at();
                    self.viewer = None;
                    self.print_kept(at);
                }
            }
            return;
        }
        if control && key.code == KeyCode::Char('o') {
            self.open_output(at);
            return;
        }

        if self.takes_text() && self.files_key(key) {
            return;
        }
        if self.asking.front().is_some_and(|asking| asking.saying) {
            self.saying_key(key, at);
            return;
        }
        if let Some(asking) = self.asking.front_mut() {
            if let Some((choice, _)) = asking.chosen.take() {
                // Enter after the choice confirms it, as it would at most
                // prompts. Not when it came in one read with other keys:
                // that is pasted text, not a person confirming.
                let plain = !(control || alt || shift);
                if key.code == KeyCode::Enter && plain && !self.burst {
                    self.answer(choice, None, at);
                    return;
                }
                // Any other key right behind the answer: they were typing,
                // not answering. From here the question waits for them to
                // stop.
                asking.typing = true;
                asking.asked = at;
                return;
            }
            if self.burst || !asking.counts(at, previous) {
                return;
            }
            // A no with words. It is sent with Enter, so it needs no wait of
            // its own.
            let takes_words = !matches!(asking.about, About::File { .. } | About::GoOn { .. });
            if key.code == KeyCode::Tab && takes_words {
                asking.turn_over(&mut self.composer);
                return;
            }
            if matches!(key.code, KeyCode::Char('l' | 'L'))
                && !(control || alt)
                && matches!(
                    asking.about,
                    About::Start {
                        can_limit: true,
                        ..
                    }
                )
            {
                asking.limiting = true;
                asking.turn_over(&mut self.composer);
                return;
            }
            let answer = match key.code {
                // A file can be left for another time. It stays out until
                // then, so nothing hangs on it. Tasks that broke off can
                // wait as well.
                KeyCode::Esc | KeyCode::Char('c' | 'd')
                    if matches!(asking.about, About::File { .. } | About::GoOn { .. })
                        && (control || key.code == KeyCode::Esc) =>
                {
                    asking.chosen = Some((Choice::Later, 0));
                    return;
                }
                KeyCode::Char('c' | 'd') if control => Some(Answer::No),
                KeyCode::Char(_) if control || alt => None,
                KeyCode::Char('y' | 'Y') => Some(Answer::Yes),
                // A call that is asked about every time and a proposal that
                // cannot be saved have no third answer, and a file's yes
                // stands anyway.
                KeyCode::Char('a' | 'A') => match asking.about {
                    About::Call { each_time: false }
                    | About::OfTask {
                        each_time: false, ..
                    }
                    | About::Plan
                    | About::Setting { can_save: true } => Some(Answer::Always),
                    About::Call { each_time: true }
                    | About::OfTask {
                        each_time: true, ..
                    }
                    | About::Start { .. }
                    | About::GoOn { .. }
                    | About::Setting { can_save: false }
                    | About::File { .. } => None,
                },
                KeyCode::Char('n' | 'N') | KeyCode::Esc => Some(Answer::No),
                _ => None,
            };
            if let Some(answer) = answer {
                asking.chosen = Some((Choice::Answer(answer), 0));
            }
            return;
        }

        if self.settings_key(key) || self.back_key(key, at) || self.chats_key(key) {
            return;
        }
        if self.search_key(key) {
            self.quit_armed = None;
            self.back.disarm();
            return;
        }
        if key.code != KeyCode::Esc {
            self.back.disarm();
        }

        if !(control && key.code == KeyCode::Char('c')) {
            self.quit_armed = None;
        }
        match key.code {
            KeyCode::Char('c') if control => self.control_c(at),
            KeyCode::Char('d') if control => {
                if self.composer.is_empty() {
                    if self.warns_of_leaving(at) {
                        return;
                    }
                    self.effects.push(Effect::Quit);
                } else {
                    self.composer.delete();
                }
            }
            KeyCode::Esc => self.escape(at),
            KeyCode::Enter if alt || shift || control => self.composer.insert('\n'),
            // A line break that arrives with other keys was pasted, on a
            // terminal that does not mark pastes. Text from somewhere else
            // does not run as a command until the person presses Enter.
            KeyCode::Enter if self.burst && self.writing_command() => {
                self.composer.insert('\n');
                self.notice = Some((
                    "Pasted, not run yet. Enter runs it.".to_string(),
                    at + PASTED_NOTICE,
                ));
            }
            KeyCode::Char('j') if control => self.composer.insert('\n'),
            KeyCode::Enter => self.enter(at),
            KeyCode::Tab => self.complete(),
            KeyCode::BackTab => self.turn_plan_over(),
            KeyCode::Char('z') if control => self.undo_picture(),
            KeyCode::Char('v') if control => self.paste_picture(at),
            KeyCode::Up => self.up(at),
            KeyCode::Char('p') if control => self.up(at),
            _ => self.edit(key),
        }
    }

    /// A key pressed while the person writes what goes with their no.
    fn saying_key(&mut self, key: KeyEvent, at: Instant) {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Char('c') if control => self.say_nothing(at),
            KeyCode::Esc => self.say_nothing(at),
            // Pasted line breaks do not send it, as they do not send a
            // message that is a command.
            KeyCode::Enter if alt || shift || control || self.burst => self.composer.insert('\n'),
            KeyCode::Char('j') if control => self.composer.insert('\n'),
            KeyCode::Enter if self.composer.ends_with_continuation() => {
                self.composer.backspace();
                self.composer.insert('\n');
            }
            KeyCode::Enter if self.asking.front().is_some_and(|asking| asking.limiting) => {
                self.sets_limit(at);
            }
            KeyCode::Enter => {
                let words = self.composer.take().map(|words| words.trim().to_string());
                self.answer(Choice::Answer(Answer::No), words, at);
            }
            KeyCode::Up => self.composer.up(),
            _ => self.edit(key),
        }
    }

    /// Goes back to the question. What was written is kept, for the next
    /// time the person asks to write it.
    fn say_nothing(&mut self, at: Instant) {
        if let Some(asking) = self.asking.front_mut() {
            if std::mem::take(&mut asking.limiting) {
                self.composer.clear();
            }
            asking.turn_over(&mut self.composer);
            // They were typing a moment ago.
            asking.typing = true;
            asking.asked = at;
        }
    }

    /// A key that changes the text in the box, or moves in it.
    fn edit(&mut self, key: KeyEvent) {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Backspace if alt || control => self.composer.kill_word_back(),
            KeyCode::Backspace => self.composer.backspace(),
            KeyCode::Char('h') if control => self.composer.backspace(),
            KeyCode::Delete => self.composer.delete(),
            KeyCode::Left if alt || control => self.composer.word_left(),
            KeyCode::Right if alt || control => self.composer.word_right(),
            KeyCode::Char('b') if alt => self.composer.word_left(),
            KeyCode::Char('f') if alt => self.composer.word_right(),
            KeyCode::Left => self.composer.left(),
            KeyCode::Right => self.composer.right(),
            KeyCode::Char('b') if control => self.composer.left(),
            KeyCode::Char('f') if control => self.composer.right(),
            KeyCode::Home => self.composer.home(),
            KeyCode::End => self.composer.end(),
            KeyCode::Char('a') if control => self.composer.home(),
            KeyCode::Char('e') if control => self.composer.end(),
            KeyCode::Char('w') if control => self.composer.kill_word_back(),
            KeyCode::Char('u') if control => self.composer.kill_to_line_start(),
            KeyCode::Char('k') if control => self.composer.kill_to_line_end(),
            KeyCode::Char('y') if control => self.composer.yank(),
            KeyCode::Down => self.composer.down(),
            KeyCode::Char('n') if control => self.composer.down(),
            KeyCode::Char(c) if !control && !alt => self.composer.insert(c),
            _ => {}
        }
    }

    /// Keeps an output for the person to open, and lets the oldest go
    /// while there are more than [`KEPT_OUTPUTS`] or they hold more than
    /// [`KEPT_BYTES`] between them. The newest is kept whatever its size,
    /// and so is a call somebody is being asked about.
    fn keep(&mut self, kept: Kept) {
        self.kept.push(kept);
        while self.kept.len() > KEPT_OUTPUTS
            || self.kept.iter().map(Kept::bytes).sum::<usize>() > KEPT_BYTES
        {
            let newest = self.kept.len() - 1;
            let Some(oldest) = self.kept[..newest]
                .iter()
                .position(|kept| kept.asked.is_none())
            else {
                break;
            };
            self.let_go(oldest);
        }
    }

    /// Lets go of one kept output. The view holds its own by where it is
    /// in the list.
    fn let_go(&mut self, at: usize) {
        self.kept.remove(at);
        if let Some(viewer) = &mut self.viewer {
            viewer.let_go(at);
        }
    }

    /// Keeps all of what a question shows only part of, for as long as the
    /// question is up. Returns what the key that opens it is said to open.
    fn keep_whole(
        &mut self,
        ticket: u64,
        called: &'static str,
        title: Line,
        whole: Option<Vec<Line>>,
    ) -> Option<&'static str> {
        self.keep(Kept {
            title,
            rows: whole?,
            asked: Some(AllOf { ticket, called }),
        });
        Some(called)
    }

    /// Where all of what this question is about is kept.
    fn kept_of(&self, ticket: u64) -> Option<usize> {
        self.kept
            .iter()
            .position(|kept| kept.asked.is_some_and(|all| all.ticket == ticket))
    }

    /// The question with this ticket is gone, and the whole of it with it.
    /// A view of that closes: there is nothing left to decide by it.
    fn let_go_of_whole(&mut self, ticket: u64) {
        let Some(at) = self.kept_of(ticket) else {
            return;
        };
        if self.viewer.as_ref().is_some_and(|viewer| viewer.at() == at) {
            self.viewer = None;
        }
        self.let_go(at);
    }

    /// Covers the window with all of what the question is about, when it
    /// shows only part of it, and otherwise with the newest output the
    /// chat showed part of.
    fn open_output(&mut self, at: Instant) {
        let asked = self.asking.front().map(|asking| asking.ticket);
        if let Some(whole) = asked.and_then(|ticket| self.kept_of(ticket)) {
            self.viewer = Some(Viewer::of(whole));
        } else if self.kept.is_empty() {
            // After a long output of their own, "nothing yet" reads as a
            // fault: say why there is nothing to open.
            let said = if self.ran_own {
                "Nothing to open: your own commands are already shown in full."
            } else {
                "Nothing to open yet: Ctrl+O shows the whole output of a command."
            };
            self.notice = Some((said.to_string(), at + NOTICE));
        } else {
            self.viewer = Some(Viewer::of(self.kept.len() - 1));
        }
    }

    /// Adds a kept output to the chat's own lines, all of it, where the
    /// terminal can scroll, search and copy it.
    fn print_kept(&mut self, at: usize) {
        let Some(kept) = self.kept.get(at).cloned() else {
            return;
        };
        self.flush_partial();
        self.print(Block::Tool, kept.title, 6);
        for row in kept.rows {
            let mut line = Line::plain("      ");
            line.0.extend(row.0);
            self.print(Block::Tool, line, 6);
        }
    }

    /// The rows that cover the window, while an output is open.
    pub(crate) fn cover(&mut self) -> Option<Vec<Line>> {
        let viewer = self.viewer.as_mut()?;
        Some(viewer.rows(&self.kept, self.width, self.height))
    }

    /// Time has passed. Returns whether the rows may have changed.
    pub(crate) fn tick(&mut self, now: Instant) -> bool {
        self.spin = self.spin.wrapping_add(1);
        let let_go = self.files_tick(now);
        let expired = self.notice.as_ref().is_some_and(|(_, until)| now >= *until);
        if expired {
            self.notice = None;
        }
        let settled = self.asking.front_mut().and_then(|asking| {
            let (choice, ticks) = asking.chosen.as_mut()?;
            *ticks += 1;
            let enough = if *choice == Choice::Answer(Answer::Always) {
                SETTLE_ALWAYS_TICKS
            } else {
                SETTLE_TICKS
            };
            (*ticks >= enough).then_some(*choice)
        });
        if let Some(choice) = settled {
            self.answer(choice, None, now);
        }
        // One that takes its time is shown after a moment.
        let on_its_way = !self.entered.is_empty() || self.beside.is_reading();
        let_go
            || expired
            || on_its_way
            || self.turn.is_some()
            || self.command.is_some()
            || settled.is_some()
    }

    fn control_c(&mut self, at: Instant) {
        if self.turn.is_some() || self.command.is_some() || self.working.is_some() {
            self.interrupt();
        } else if !(self.composer.is_empty() && self.beside.is_empty()) {
            self.composer.clear();
            self.beside.clear();
            self.quit_armed = None;
        } else if self
            .quit_armed
            .is_some_and(|armed| at.saturating_duration_since(armed) <= QUIT_WINDOW)
        {
            self.effects.push(Effect::Quit);
        } else {
            self.quit_armed = Some(at);
            self.notice = Some((
                "Press Ctrl+C again to leave the chat.".to_string(),
                at + QUIT_WINDOW,
            ));
        }
    }

    fn interrupt(&mut self) {
        if let Some(turn) = self.turn.as_mut() {
            if !turn.stopping {
                turn.stopping = true;
                self.effects.push(Effect::Interrupt);
            }
        } else if let Some(command) = self.command.as_mut() {
            if !command.stopping {
                command.stopping = true;
                self.effects.push(Effect::Interrupt);
            }
        } else if let Some(stopping) = self.working.as_mut() {
            if !*stopping {
                *stopping = true;
                self.effects.push(Effect::Interrupt);
            }
        } else if self.writing_command() || self.plan_first.tab(self.composer.text()).is_some() {
            // Nothing is running to stop: Esc leaves the command unwritten,
            // and takes back what Tab wrote.
            self.composer.clear();
        }
    }

    fn enter(&mut self, at: Instant) {
        // A backslash at the end asks for a new line, for terminals that
        // send nothing different for Alt+Enter.
        if self.composer.ends_with_continuation() {
            self.composer.backspace();
            self.composer.insert('\n');
            return;
        }
        if self.waits_for_picture(at) || self.waits_for_go(at) {
            return;
        }
        let Some(text) = self.composer.take() else {
            if !self.beside.is_empty() {
                self.submit(String::new(), at);
                return;
            }
            // Enter on an empty box lets a held queue go.
            if self.queued.is_held() && !self.busy && !self.queued.is_empty() {
                self.effects.push(Effect::SendNext);
            }
            return;
        };
        // Not remembered: a person who comes back gets with the first ↑ what
        // they had left waiting here.
        if self.is_not_for_a_task(&text)
            || self.asks_for_another_chat(&text)
            || self.is_for_the_project(&text, at)
            || self.does_paste(&text, at)
        {
            return;
        }
        let text = match self.does_plan(&text, at) {
            Some(Some(message)) => message,
            Some(None) => return,
            None => text,
        };
        self.effects.push(Effect::Remember(text.clone()));
        self.submit(text, at);
    }

    /// Prints what the person sent, above.
    fn show_message(&mut self, text: &str) {
        // A command is shown under its own mark, and what it prints follows
        // it with no gap.
        let (mark, block, said) = match shell::command_in(text) {
            Some(command) => (Line::of(Tone::Busy, "! "), Block::Shell, command),
            None => (Line::of(Tone::Brand, "› "), Block::User, text.trim()),
        };
        if block == Block::Shell && self.last_block == Some(Block::Shell) {
            // Set apart from the command before it.
            self.effects.push(Effect::Print {
                line: Line::new(),
                hang: 0,
            });
        }
        let mut rows = said.lines();
        let first = rows.next().unwrap_or_default();
        self.print(block, mark.with(Tone::Strong, first), 2);
        for row in rows {
            self.print(block, Line::plain("  ").with(Tone::Strong, row), 2);
        }
    }

    fn up(&mut self, at: Instant) {
        // The last queued message comes back to be changed or dropped.
        if self.composer.is_empty() {
            if let Some(last) = self.queued.take_back_last() {
                self.composer.set(&last.text);
                self.effects.push(Effect::TakeBack(last.id.clone()));
                let asked = Question::new(Arc::clone(&last.text)).with_images(last.images);
                let pictures = asked.attached();
                self.beside.put_back(pictures.iter().cloned(), at);
                self.chat.taken_back(last.id, last.text, pictures);
                return;
            }
        }
        self.composer.up();
    }

    fn complete(&mut self) {
        let go = self.plan_first.tab(self.composer.text());
        if let Some(go) = go.filter(|_| !self.busy) {
            self.composer.set(go);
            return;
        }
        let typed = self.composer.text();
        let own = slash::completions(typed, self.facts.place).into_iter();
        let skills = self.skills.offered(typed).into_iter();
        let mut matches: Vec<String> = own
            .map(|(name, _)| name.to_string())
            .chain(skills.map(|skill| skill.name))
            .collect();
        // `/skill:clear` is listed for `/cl` too, and has another beginning.
        let begun = typed.to_lowercase();
        if matches.iter().any(|name| name.starts_with(&begun)) {
            matches.retain(|name| name.starts_with(&begun));
        }
        let Some(first) = matches.first() else {
            return;
        };
        let shared = matches.iter().fold(first.clone(), |shared, name| {
            shared
                .chars()
                .zip(name.chars())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a)
                .collect()
        });
        if shared != typed && shared.len() >= typed.len() {
            self.composer.set(&shared);
        }
    }

    // ---------------------------------------------------------------------
    // The scrollback
    // ---------------------------------------------------------------------

    fn step(&mut self, step: Step, now: Instant) {
        if let Some(turn) = self.turn.as_mut() {
            if turn.step != step {
                turn.step = step;
                turn.step_began = now;
            }
        }
    }

    fn gap_before(&mut self, block: Block) {
        if self.last_block.is_some_and(|last| last != block) {
            self.effects.push(Effect::Print {
                line: Line::new(),
                hang: 0,
            });
        }
        self.last_block = Some(block);
    }

    fn print(&mut self, block: Block, line: Line, hang: usize) {
        self.gap_before(block);
        self.effects.push(Effect::Print { line, hang });
    }

    /// Prints a line about the turn once the paragraph that is arriving is
    /// over: what the model wrote before it can come after it.
    fn aside(&mut self, block: Block, line: Line, hang: usize) {
        if self.partial.is_empty() && self.asides.is_empty() {
            self.print(block, line, hang);
        } else {
            self.asides.push((block, line, hang));
        }
    }

    fn print_asides(&mut self) {
        for (block, line, hang) in std::mem::take(&mut self.asides) {
            self.print(block, line, hang);
        }
    }

    /// Sends the unfinished line of the answer to the scrollback, because
    /// something else is about to be shown below it.
    fn flush_partial(&mut self) {
        if !self.partial.is_empty() {
            let partial = std::mem::take(&mut self.partial);
            self.answer_line(&partial);
        }
        for piece in self.markdown.finish(self.answer_room()) {
            self.answer_piece(&piece, 0);
        }
        self.partial_rows = 0;
        self.blanks = 0;
    }

    /// How wide the answer's text may be: the painter keeps the last column
    /// free and the answer's lead takes two.
    fn answer_room(&self) -> usize {
        self.width.saturating_sub(3).max(1)
    }

    /// A finished line of the answer.
    fn answer_line(&mut self, raw: &str) {
        // Rows of it that went up while it was arriving are not shown twice.
        let shown = std::mem::take(&mut self.partial_rows);
        let pieces = self.markdown.line(raw, self.answer_room());
        let last = pieces.len().saturating_sub(1);
        for (index, piece) in pieces.iter().enumerate() {
            self.answer_piece(piece, if index == last { shown } else { 0 });
        }
    }

    /// Shows one piece of the answer, leaving out its first `shown` rows.
    fn answer_piece(&mut self, piece: &Piece, shown: usize) {
        if *piece == Piece::Blank {
            if self.answer_rows > 0 {
                self.blanks += 1;
            }
            return;
        }
        let rows = self.answer_rows_of(piece);
        self.answer_print(rows.get(shown..).unwrap_or_default());
    }

    /// A piece of the answer as rows of the screen's width. The first row
    /// of an answer carries its bullet.
    fn answer_rows_of(&self, piece: &Piece) -> Vec<Line> {
        let Piece::Text { line, hang, fitted } = piece else {
            return Vec::new();
        };
        let mut row = if self.answer_rows == 0 && self.partial_rows == 0 {
            Line::of(Tone::Brand, "● ")
        } else {
            Line::plain("  ")
        };
        row.0.extend(line.0.iter().cloned());
        if *fitted {
            return vec![row];
        }
        row.wrap_with_indent(self.answer_room() + 2, hang + 2)
    }

    fn answer_print(&mut self, rows: &[Line]) {
        for row in rows {
            if std::mem::take(&mut self.blanks) > 0 {
                self.effects.push(Effect::Print {
                    line: Line::new(),
                    hang: 0,
                });
            }
            self.answer_rows += 1;
            self.print(Block::Answer, row.clone(), 0);
        }
    }

    // ---------------------------------------------------------------------
    // The rows at the bottom
    // ---------------------------------------------------------------------

    /// The rows to keep at the bottom of the terminal, as of `now`.
    pub(crate) fn frame(&self, now: Instant) -> Frame {
        // One column is left free: a row that fills the last column leaves
        // some terminals holding the cursor past the edge.
        let room = self.width.saturating_sub(1).max(10);
        let mut rows: Vec<Line> = Vec::new();

        // The part of the answer that is not in the scrollback yet: a
        // table still arriving, and the row being written.
        let mut arriving: Vec<Line> = self
            .markdown
            .open_table(self.answer_room())
            .into_iter()
            .map(|row| {
                let mut line = Line::plain("  ");
                line.0.extend(row.0);
                line
            })
            .collect();
        // A long table must not push the box off the screen.
        let most = self.height.saturating_sub(10).max(3);
        if arriving.len() > most {
            arriving.drain(..arriving.len() - most);
        }
        if let Some(piece) = self.markdown.preview(&self.partial) {
            arriving.extend(self.answer_rows_of(&piece).pop());
        }
        arriving.retain(|row| !row.text().trim().is_empty());
        if !arriving.is_empty() && (self.answer_rows == 0 || self.blanks > 0) {
            // Set apart from what is above it, as it will be once it is in
            // the scrollback.
            rows.push(Line::new());
        }
        rows.extend(arriving.into_iter().map(|row| row.fit(room)));
        // The line a command is still writing, such as a progress bar.
        if let Some(partial) = self
            .command
            .as_ref()
            .and_then(|command| command.partial.as_ref())
        {
            let mut row = Line::plain("  ");
            row.0.extend(partial.0.iter().cloned());
            rows.push(row.fit(room));
        }
        let spin = SPINNER[self.spin % SPINNER.len()];
        // A call waiting for a yes is shown by its question, not here.
        let running: Vec<&Running> = self
            .running
            .iter()
            .filter(|tool| !self.asking.iter().any(|asking| asking.tool == tool.name))
            .collect();
        if !running.is_empty() && rows.is_empty() && self.last_block != Some(Block::Tool) {
            rows.push(Line::new());
        }
        for tool in running {
            let took = now.saturating_duration_since(tool.began).as_secs();
            let state = format!("running {}", elapsed(took));
            let detail_room = room.saturating_sub(8 + width(&tool.name) + width(&state));
            rows.push(
                Line::plain("  ")
                    .with(Tone::Busy, spin)
                    .with(Tone::Plain, " ")
                    .with(Tone::Strong, tool.name.as_str())
                    .with(Tone::Plain, "  ")
                    .with(Tone::Plain, truncate(&tool.detail, detail_room))
                    .with(Tone::Dim, format!("  {state}")),
            );
        }
        // A row of air between what was said and the box.
        rows.push(Line::new());

        if !self.queued.is_empty() {
            let kept = if self.queued.is_kept() {
                // It says where the chat is now: a later move may have
                // worked, and what was held then still waits.
                let on = truncate(&self.facts.provider, 30);
                let enter = if self.busy { "" } else { " · enter sends" };
                Some(format!(
                    "  not sent, the chat is on {on}{enter} · ↑ takes the last one back"
                ))
            } else {
                None
            };
            let what = if let Some(kept) = &kept {
                kept.as_str()
            } else if self.queued.is_held() && !self.busy {
                "  not sent, the last turn failed · enter sends · ↑ takes the last one back"
            } else if self.turn.as_ref().is_some_and(|turn| !turn.stopping)
                && !self.queued.is_held()
                && self.queued.waiting()[0].goes == Goes::AtTheNextPause
            {
                "  queued · goes in at the next step · ↑ takes the last one back"
            } else {
                "  queued · sends when this is done · ↑ takes the last one back"
            };
            rows.push(Line::dim(truncate(what, room)));
            for message in self.queued.waiting() {
                let asked = Question::new(Arc::clone(&message.text))
                    .with_images(Arc::clone(&message.images));
                let first = beside::first_row(&message.text, asked.attached().len());
                rows.push(
                    Line::dim("  │ ").with(Tone::Plain, truncate(&first, room.saturating_sub(4))),
                );
            }
            rows.push(Line::new());
        }

        for (text, _) in self
            .entered
            .iter()
            .filter(|(_, at)| now.saturating_duration_since(*at) >= ON_ITS_WAY)
        {
            let first = text.lines().next().unwrap_or_default();
            rows.push(
                Line::dim(format!("  {spin} "))
                    .with(Tone::Plain, truncate(first, room.saturating_sub(4))),
            );
        }

        if let Some(why) = self.chat.unsaved() {
            let line = Line::plain("  ")
                .with(Tone::Bad, "✗ Not saved yet: ")
                .with(Tone::Plain, on_one_line(why));
            rows.push(line.fit(room));
            rows.push(Line::dim(truncate(
                "    The chat goes on. Saving is tried again with your next message.",
                room,
            )));
            rows.push(Line::new());
        }

        let front = self.asking.front();
        if let Some(asking) = front.filter(|asking| matches!(asking.about, About::File { .. })) {
            rows.push(file_row(asking, room));
        } else if let Some(asking) = front.filter(|asking| {
            matches!(
                asking.about,
                About::Start { .. } | About::OfTask { .. } | About::GoOn { .. }
            )
        }) {
            rows.push(project::row(asking, room));
        } else if let Some(asking) = front.filter(|asking| asking.about == About::Plan) {
            let chosen = asking.chosen.map(|(choice, _)| choice);
            rows.push(plan::choices(asking.saying, chosen, room));
        } else if let Some((asking, can_save)) = front.and_then(|asking| match asking.about {
            About::Setting { can_save } => Some((asking, can_save)),
            _ => None,
        }) {
            let mut row = Line::plain("  ")
                .with(Tone::Busy, "?")
                .with(Tone::Plain, " Change ")
                .with(Tone::Strong, truncate(&asking.tool, 20))
                .with(Tone::Plain, "?   ");
            match asking.chosen {
                _ if asking.saying => row = saying_row(&asking.tool, 20),
                Some((choice, _)) => {
                    let said = match choice {
                        Choice::Answer(Answer::Yes) => "for this chat",
                        Choice::Answer(Answer::Always) => "save as the default",
                        Choice::Answer(Answer::No) | Choice::Later => "no",
                    };
                    row.push(Tone::Accent, said);
                }
                None => {
                    row.push(Tone::Accent, "y");
                    row.push(Tone::Plain, " this chat   ");
                    if can_save {
                        let save = if room >= 64 {
                            " save as the default   "
                        } else {
                            " save   "
                        };
                        row.push(Tone::Accent, "a");
                        row.push(Tone::Plain, save);
                    }
                    row.push(Tone::Accent, "n");
                    row.push(Tone::Plain, " no");
                    push_say_why(&mut row, room);
                }
            }
            rows.push(row);
        } else if let Some(asking) = front {
            // The keys matter more than the name, which is also in the
            // lines above: a narrow terminal shortens the name first.
            let keys_wide = "?   y yes   a always this session   n no   tab say why".len();
            let always = if room >= 10 + 8 + keys_wide {
                " always this session   "
            } else {
                " always   "
            };
            let name_room = room.saturating_sub(10 + 8 + always.len() + 14).max(8);
            if asking.saying {
                rows.push(saying_row(&asking.tool, name_room));
            } else if let Some((choice, _)) = asking.chosen {
                let said = match choice {
                    Choice::Answer(Answer::Yes) => "yes",
                    Choice::Answer(Answer::Always) => "always this session",
                    Choice::Answer(Answer::No) | Choice::Later => "no",
                };
                rows.push(
                    Line::plain("  ")
                        .with(Tone::Busy, "?")
                        .with(Tone::Plain, " Allow ")
                        .with(Tone::Strong, truncate(&asking.tool, name_room))
                        .with(Tone::Plain, "?   ")
                        .with(Tone::Accent, said),
                );
            } else {
                let mut row = Line::plain("  ")
                    .with(Tone::Busy, "?")
                    .with(Tone::Plain, " Allow ")
                    .with(Tone::Strong, truncate(&asking.tool, name_room))
                    .with(Tone::Plain, "?   ")
                    .with(Tone::Accent, "y")
                    .with(Tone::Plain, " yes   ");
                if asking.about != (About::Call { each_time: true }) {
                    row = row.with(Tone::Accent, "a").with(Tone::Plain, always);
                }
                row = row.with(Tone::Accent, "n").with(Tone::Plain, " no");
                push_say_why(&mut row, room);
                rows.push(row);
            }
        }
        if front.is_none() && !self.busy {
            rows.extend(self.plan_first.row(self.composer.text(), room));
        }
        if let Some((notice, _)) = &self.notice {
            rows.push(Line::of(
                Tone::Busy,
                format!("  {}", truncate(notice, room - 2)),
            ));
        }

        rows.extend(self.project.row(room));
        rows.extend(self.beside.rows(spin, now));

        // The settings panel takes what the terminal has left above the
        // box, the rule and the status row.
        let spare = self.height.saturating_sub(rows.len() + 5);
        rows.extend(self.settings.panel_rows(room, spare));
        rows.extend(self.back.panel_rows(room, spare));
        let open = &self.facts.session;
        rows.extend(self.chats.panel_rows(open, room, spare));

        // The box takes the colour of the mark while it holds a command.
        let rule = if self.writing_command() {
            Line::of(Tone::Busy, "─".repeat(room))
        } else {
            Line::dim("─".repeat(room))
        };
        rows.push(rule.clone());
        let (input, (caret_row, caret_col)) = self.input_rows(room);
        let input_at = rows.len();
        rows.extend(input);
        rows.push(rule);
        let searches = self.searching.words_row(room);
        let searches = searches.filter(|_| self.asking.is_empty());
        let typed = if self.is_saying() || searches.is_some() {
            ""
        } else {
            self.composer.text()
        };
        rows.extend(searches.map(|(row, _)| row));
        for (name, what) in slash::completions(typed, self.facts.place) {
            rows.push(
                Line::plain("  ")
                    .with(Tone::Accent, format!("{name:<10}"))
                    .with(Tone::Dim, truncate(what, room.saturating_sub(12))),
            );
        }
        let spare = self.height.saturating_sub(rows.len() + 2);
        rows.extend(self.skill_rows(typed, room, spare));
        if self.takes_text() {
            let spare = self.height.saturating_sub(rows.len() + 2);
            rows.extend(self.files.rows(room, spare));
        }
        rows.push(self.status_row(room, now));

        let mut caret = (input_at + caret_row, caret_col);
        // Never taller than the terminal: rows the cursor cannot climb back
        // over could not be redrawn.
        let most = self.height.saturating_sub(1).max(3);
        if rows.len() > most {
            let extra = (rows.len() - most).min(input_at);
            rows.drain(..extra);
            caret.0 -= extra;
        }
        rows.truncate(most.max(caret.0 + 1));
        // A row wider than the terminal would wrap, and the rows could no
        // longer be counted.
        let rows = rows.into_iter().map(|row| row.fit(room)).collect();
        Frame {
            rows,
            caret: ((self.asking.is_empty() || self.is_saying())
                && !self.settings.panel_is_open()
                && !self.back.holds_the_box()
                && !self.chats.holds_the_box())
            .then_some(caret),
        }
    }

    /// The skills that complete what is typed, below the chat's own commands.
    fn skill_rows(&self, typed: &str, room: usize, spare: usize) -> Vec<Line> {
        let offered = self.skills.offered(typed);
        let most = spare.min(SKILLS_SHOWN);
        let shown = if offered.len() > most {
            most.saturating_sub(1)
        } else {
            offered.len()
        };
        let widest = offered.iter().take(shown).map(|skill| width(&skill.name));
        let column = widest.max().unwrap_or_default().max(9) + 1;
        let mut rows: Vec<Line> = offered
            .iter()
            .take(shown)
            .map(|skill| {
                Line::plain("  ")
                    .with(Tone::Accent, format!("{:<column$}", skill.name))
                    .with(
                        Tone::Dim,
                        truncate(&skill.what, room.saturating_sub(column + 2)),
                    )
            })
            .collect();
        if most > 0 && offered.len() > shown {
            let more = offered.len() - shown;
            rows.push(Line::dim(format!(
                "  and {more} more skills: go on typing the name"
            )));
        }
        rows
    }

    /// The input box's rows and where the cursor is among them.
    fn input_rows(&self, room: usize) -> (Vec<Line>, (usize, usize)) {
        let inner = room.saturating_sub(2).max(1);
        if let Some(row) = self.settings.box_row(self.composer.is_empty(), inner) {
            return (vec![row], (0, 2));
        }
        if let Some(row) = self.back.box_row(inner) {
            return (vec![row], (0, 2));
        }
        // A question about a call takes the keys, whatever is open under it.
        let row = self.chats.box_row(inner);
        if let Some(row) = row.filter(|_| self.asking.is_empty()) {
            return (vec![row], (0, 2));
        }
        if self.asking.is_empty() {
            let height = self.height;
            if let Some(rows) = self.searching.box_rows(inner, height) {
                // What is typed stands under the box, below its rule.
                let caret = self.searching.words_row(room).map_or(0, |(_, at)| at);
                let below = rows.len() + 1;
                return (rows, (below, caret));
            }
        }
        if self.composer.is_empty() {
            let is_limit = self.asking.front().is_some_and(|asking| asking.limiting);
            let hint = if is_limit {
                "How many dollars may all tasks cost together? Such as 5 or 2.50".to_string()
            } else if self.is_saying() {
                "What should the model do instead?".to_string()
            } else if let Some(asking) = self.asking.front() {
                let keys = match asking.about {
                    About::Start {
                        can_limit: true, ..
                    } => "y, l or n",
                    About::Call { each_time: true }
                    | About::OfTask {
                        each_time: true, ..
                    }
                    | About::Start { .. }
                    | About::GoOn { .. }
                    | About::File { .. }
                    | About::Setting { can_save: false } => "y or n",
                    About::Call { each_time: false }
                    | About::OfTask {
                        each_time: false, ..
                    }
                    | About::Plan
                    | About::Setting { can_save: true } => "y, a or n",
                };
                match asking.opens {
                    Some(whole) => format!("Answer {keys}; Ctrl+O opens {whole}"),
                    None => format!("Answer the question above with {keys}"),
                }
            } else if self.turn.as_ref().is_some_and(|turn| !turn.stopping) {
                "Say something while it works; it goes in at the next step".to_string()
            } else if self.busy {
                "Type the next message; Enter queues it".to_string()
            } else if self.facts.place == Place::Project {
                "Give the project work, or ask how it stands; / for commands".to_string()
            } else if self.files.is_on() {
                "Message the model, @ for files, / for commands, ! to run a command".to_string()
            } else {
                "Message the model, / for commands, ! to run a command yourself".to_string()
            };
            let row = Line::of(Tone::Brand, "› ").with(Tone::Dim, truncate(&hint, inner));
            return (vec![row], (0, 2));
        }
        let (mut lines, cursor_line, mut cursor_offset) = self.composer.lines_and_cursor();
        // A command is written after its mark, which stands where the
        // prompt's does: the `!` that was typed is the mark.
        let command = self.writing_command();
        if command {
            lines[0] = &lines[0][shell::MARK.len_utf8()..];
            if cursor_line == 0 {
                cursor_offset = cursor_offset.saturating_sub(shell::MARK.len_utf8());
            }
            if lines.len() == 1 && lines[0].is_empty() {
                let hint = "A command to run yourself, here; Esc goes back to messages";
                let row = Line::of(Tone::Busy, "! ").with(Tone::Dim, truncate(hint, inner));
                return (vec![row], (0, 2));
            }
        }
        let mut rows: Vec<String> = Vec::new();
        let mut caret = (0, 0);
        for (index, line) in lines.iter().enumerate() {
            let mut row = String::new();
            let mut used = 0;
            let mut offset = 0;
            for c in line.chars() {
                let cells = if c == '\t' { 4 } else { c.width().unwrap_or(0) };
                if used + cells > inner && used > 0 {
                    rows.push(std::mem::take(&mut row));
                    used = 0;
                }
                if index == cursor_line && offset == cursor_offset {
                    caret = (rows.len(), used);
                }
                row.push(c);
                used += cells;
                offset += c.len_utf8();
            }
            if index == cursor_line && cursor_offset >= line.len() {
                if used >= inner {
                    rows.push(std::mem::take(&mut row));
                    used = 0;
                }
                caret = (rows.len(), used);
            }
            rows.push(row);
        }
        let most = INPUT_ROWS_MAX.min((self.height / 3).max(1));
        let first = if caret.0 < most {
            0
        } else {
            caret.0 + 1 - most
        };
        let shown: Vec<Line> = rows
            .iter()
            .enumerate()
            .skip(first)
            .take(most)
            .map(|(index, row)| {
                let lead = if index == 0 && command {
                    Line::of(Tone::Busy, "! ")
                } else if index == 0 {
                    Line::of(Tone::Brand, "› ")
                } else if index == first {
                    Line::dim("↑ ")
                } else {
                    Line::plain("  ")
                };
                lead.with(Tone::Plain, row.as_str())
            })
            .collect();
        (shown, (caret.0 - first, caret.1 + 2))
    }

    fn status_row(&self, room: usize, now: Instant) -> Line {
        let chats = self.chats.status_row(self.spin);
        if let Some(row) = chats.filter(|_| self.asking.is_empty()) {
            return row;
        }
        if let Some(command) = &self.command {
            return self.command_status(command, room, now);
        }
        if let Some(row) = self.settings.status_row(room) {
            return row;
        }
        if let Some(row) = self.back.status_row(self.spin, now) {
            return row;
        }
        let Some(turn) = &self.turn else {
            // Before a command runs is when to say who will read it.
            if self.writing_command() {
                return command_mode_status(room);
            }
            return self.idle_row(room);
        };
        // What is happening and how to stop it come first. The turn's own
        // time and the reminders about keys go when there is no room.
        let full = self.turn_status(turn, now, true);
        let keys = Line::dim(match self.plan_first.word() {
            Some(word) => format!("{word} · shift+tab ends it"),
            None => "enter queues · alt+enter new line".to_string(),
        });
        // The box takes no keys while a question is up.
        if self.asking.is_empty() && full.width() + 2 + keys.width() <= room {
            spread(full, keys, room)
        } else if full.width() <= room {
            full
        } else {
            self.turn_status(turn, now, false)
        }
    }

    /// What the person's command is doing, for how long, and how to stop
    /// it.
    fn command_status(&self, command: &Shelling, room: usize, now: Instant) -> Line {
        let spin = SPINNER[self.spin % SPINNER.len()];
        let mut row = Line::plain("  ");
        if command.stopping {
            row.push(Tone::Busy, format!("{spin} Stopping"));
            return row;
        }
        let took = elapsed(now.saturating_duration_since(command.began).as_secs());
        let end = format!(" {took} · esc to stop");
        // The command gives way to the time and the key.
        let first = command.command.lines().next().unwrap_or_default();
        let name_room = room.saturating_sub(12 + width(&end)).max(8);
        row.push(
            Tone::Busy,
            format!("{spin} Running {}", truncate(first, name_room)),
        );
        row.push(Tone::Dim, end);
        let keys = Line::dim("enter queues · alt+enter new line");
        if row.width() + 2 + keys.width() <= room {
            spread(row, keys, room)
        } else {
            row
        }
    }

    /// The row when nothing is running: what is answering and how it is
    /// held back on the left, what has been spent and how full the context
    /// is on the right.
    ///
    /// A narrow window keeps the figures and shortens the words: first the
    /// pointer to `/help` goes, then the safety summary takes its short
    /// form, then it goes too, and the setup after it.
    fn idle_row(&self, room: usize) -> Line {
        let facts = &self.facts;
        let guard = self.plan_first.word();
        let ends = guard.map(|word| format!("{word} · shift+tab ends it"));
        let lefts = [
            self.idle_status(ends.as_deref().unwrap_or(&facts.safety), true),
            self.idle_status(guard.unwrap_or(&facts.safety_short), true),
            self.idle_status("", true),
            self.idle_status("", false),
        ];
        let rights = [self.idle_gauge(true), self.idle_gauge(false)];
        let fits = |left: &Line, right: &Line| left.width() + 2 + right.width() <= room;
        for (left, right) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (3, 1)] {
            if fits(&lefts[left], &rights[right]) {
                return spread(lefts[left].clone(), rights[right].clone(), room);
            }
        }
        let [full, ..] = lefts;
        full
    }

    fn idle_status(&self, safety: &str, with_setup: bool) -> Line {
        // A session can be named anything. A long name keeps its start,
        // which is what the person typed to open it.
        let session = truncate(&self.facts.session, SESSION_NAME_COLUMNS);
        let setup = self
            .setup
            .as_ref()
            .filter(|_| with_setup)
            .map(|setup| format!("setup {setup}"))
            .unwrap_or_default();
        let model = self.stand_in.as_ref().map_or_else(
            || self.facts.model.clone(),
            |by| format!("{}, for {}", by.model, self.facts.provider),
        );
        // Who the chat runs as goes before the model, which came with it.
        let agent = self.chat.agent().unwrap_or_default();
        let mut parts = vec![
            session.as_str(),
            agent,
            model.as_str(),
            setup.as_str(),
            safety,
        ];
        parts.retain(|part| !part.is_empty());
        Line::dim(format!("  {}", parts.join(" · ")))
    }

    fn idle_gauge(&self, with_help: bool) -> Line {
        let mut parts: Vec<(Tone, String)> = Vec::new();
        // A plan is not paid for by the request, so it is named before any
        // dollars, which are other providers'.
        let provider = self
            .stand_in
            .as_ref()
            .map_or(&self.facts.provider, |by| &by.provider);
        if let Some(plan) = self.plans.get(provider) {
            let tone = if plan.at_cap() { Tone::Busy } else { Tone::Dim };
            parts.push((tone, plan.said()));
        }
        // In a project's chat the row of the tasks has it.
        let spend = self.spend.while_on(provider);
        if let Some(spend) = spend.filter(|_| self.facts.place != Place::Project) {
            // At the cap the next request is refused, which is worth more
            // than a dim figure.
            let tone = match spend.cap_microusd {
                Some(cap) if spend.spent_microusd >= cap => Tone::Busy,
                _ => Tone::Dim,
            };
            parts.push((tone, spend.said()));
        }
        match (self.context, self.context_used) {
            (Some(HistoryRoom { used: 0, .. }), _) | (None, 0) => {}
            // More conversation than the model has room for: the next
            // request leaves the oldest of it out.
            (Some(room), _) => parts.push(match room.percent() {
                Some(percent) => (Tone::Dim, format!("{percent}% context")),
                None => (Tone::Busy, "context full".to_string()),
            }),
            (None, used) => parts.push((Tone::Dim, format!("{} tokens", count(used)))),
        }
        if with_help {
            parts.push((Tone::Dim, "/help".to_string()));
        }
        let mut gauge = Line::new();
        for (index, (tone, part)) in parts.into_iter().enumerate() {
            if index > 0 {
                gauge.push(Tone::Dim, " · ");
            }
            gauge.push(tone, part);
        }
        gauge
    }

    /// What is happening now, for how long, and how to stop it. With `all`
    /// also what can be left out where there is little room.
    fn turn_status(&self, turn: &Turn, now: Instant, all: bool) -> Line {
        let step_for = now.saturating_duration_since(turn.step_began);
        let turn_for = now.saturating_duration_since(turn.began);
        let silent_for = now.saturating_duration_since(turn.heard);
        let step_took = elapsed(step_for.as_secs());
        let spin = SPINNER[self.spin % SPINNER.len()];

        let mut row = Line::plain("  ");
        if turn.stopping {
            row.push(Tone::Busy, format!("{spin} Stopping"));
            // What the wait is for, so that it does not look stuck.
            if let Some(tool) = self.running.iter().find(|tool| !tool.waiting) {
                let name = truncate(&tool.name, 24);
                row.push(Tone::Dim, format!(" · waiting for {name} to end"));
            }
            return row;
        }
        // Whether the row is saying that the model has gone silent. The way
        // out is then part of what it says, and not a dim hint at its end.
        let mut silent = false;
        if !self.asking.is_empty() {
            row.push(Tone::Busy, "? Waiting for your answer");
            row.push(Tone::Dim, format!(" {step_took}"));
        } else {
            match turn.step {
                Step::Waiting if step_for >= SILENT_MODEL => {
                    silent = true;
                    row.push(
                        Tone::Busy,
                        format!("{spin} The model has sent nothing for {step_took}"),
                    );
                }
                Step::Waiting if step_for >= SLOW_START => {
                    row.push(Tone::Busy, format!("{spin} Waiting for the model"));
                    row.push(Tone::Dim, format!(" {step_took}"));
                    row.push(Tone::Busy, " · nothing received yet");
                }
                Step::Waiting => {
                    row.push(Tone::Busy, format!("{spin} Waiting for the model"));
                    row.push(Tone::Dim, format!(" {step_took}"));
                }
                Step::Room => {
                    row.push(
                        Tone::Busy,
                        format!("{spin} Waits for other requests to finish"),
                    );
                    row.push(Tone::Dim, format!(" {step_took}"));
                    if all {
                        row.push(Tone::Dim, " · together they could cross the cap");
                    }
                }
                Step::Writing if silent_for >= QUIET_MODEL => {
                    row.push(
                        Tone::Busy,
                        format!(
                            "{spin} Nothing from the model for {}",
                            elapsed(silent_for.as_secs())
                        ),
                    );
                }
                Step::Writing => {
                    row.push(Tone::Busy, format!("{spin} Writing"));
                    row.push(Tone::Dim, format!(" {step_took}"));
                }
                Step::Summarizing => {
                    row.push(Tone::Busy, format!("{spin} Summarizing older messages"));
                    row.push(Tone::Dim, format!(" {step_took}"));
                }
                Step::Tool => {
                    let what = match self.running.as_slice() {
                        [only] => format!("Running {}", only.name),
                        tools => format!("Running {} tools", tools.len()),
                    };
                    row.push(Tone::Busy, format!("{spin} {what}"));
                    row.push(Tone::Dim, format!(" {step_took}"));
                    if let Some(waiting) = agents_waiting(turn.agents_waiting) {
                        row.push(Tone::Dim, format!(" · {waiting}"));
                    }
                }
            }
        }
        // The turn's own time, once this step is not the whole of it.
        let earlier = turn.step_began.saturating_duration_since(turn.began);
        if all && earlier >= Duration::from_secs(1) {
            row.push(
                Tone::Dim,
                format!(" · turn {}", elapsed(turn_for.as_secs())),
            );
        }
        // With a question up, Esc answers it and the turn goes on.
        let esc = if self.asking.is_empty() {
            " · esc to stop"
        } else if self.is_saying() {
            " · esc goes back"
        } else {
            " · esc says no"
        };
        if silent {
            row.push(Tone::Busy, " · esc stops it");
        } else {
            row.push(Tone::Dim, esc);
        }
        row
    }
}

/// What the status row says of the agents whose requests wait for others.
fn agents_waiting(count: usize) -> Option<String> {
    match count {
        0 => None,
        1 => Some("1 agent waits for other requests".to_string()),
        count => Some(format!("{count} agents wait for other requests")),
    }
}

/// What the status row says while a command is being written: whose it is,
/// and who reads what it prints.
fn command_mode_status(room: usize) -> Line {
    let whose = Line::plain("  ").with(Tone::Busy, "! your own command");
    let wide = whose.clone().with(
        Tone::Dim,
        ": no sandbox, no approval · the model will see it and its output",
    );
    let narrow = whose.with(Tone::Dim, " · the model will see its output");
    let leave = Line::dim("esc leaves");
    if wide.width() + 2 + leave.width() <= room {
        spread(wide, leave, room)
    } else if wide.width() <= room {
        wide
    } else {
        narrow
    }
}

/// One row with `left` at its start and `right` at its end, or `left`
/// alone when both do not fit.
fn spread(left: Line, right: Line, room: usize) -> Line {
    let gap = room.saturating_sub(left.width() + right.width());
    if gap < 2 {
        return left;
    }
    let mut row = left;
    row.push(Tone::Plain, " ".repeat(gap));
    row.0.extend(right.0);
    row
}

/// One line on what a finished turn took: its tool calls and how many of
/// them the person allowed, its time, then its cost and its record when it
/// was recorded. Without a cost, the tokens are said in its place.
fn summarize(turn: &Turn, took: &str, approved: usize, brief: Option<&Brief>) -> String {
    let mut parts = Vec::new();
    let tools = match turn.tools {
        0 => None,
        1 => Some("1 tool call".to_string()),
        n => Some(format!("{n} tool calls")),
    };
    if let Some(mut tools) = tools {
        if approved > 0 {
            tools.push_str(&format!(", {approved} you approved"));
        }
        parts.push(tools);
    }
    parts.push(took.to_string());
    let tokens = tokens_in_short(turn.tokens_in, turn.tokens_out);
    let tokens = match (turn.tokens_in + turn.tokens_out, turn.incomplete) {
        (0, false) => None,
        (0, true) => Some("tokens not known".to_string()),
        (_, false) => Some(tokens),
        (_, true) => Some(format!("at least {tokens}")),
    };
    match brief {
        Some(brief) => parts.extend(brief.parts(tokens)),
        None => parts.extend(tokens),
    }
    parts.join(" · ")
}

/// How the line of a call the person declined ends. What they said with it
/// is on the line above, under the question.
fn said_no(result: &Finished<'_>) -> Option<tool_view::View> {
    let note = match result.refused? {
        Refused::Declined { .. } => "you said no",
        Refused::DeclinedAlready => "you had said no",
        Refused::Other if refusal::is_plan_first(result.summary) => "waits for the plan",
        _ => return None,
    };
    Some(tool_view::View {
        note: note.to_string(),
        failed: true,
        ..tool_view::View::default()
    })
}

/// What a person wrote, as one line that is safe to draw.
fn on_one_line(words: &str) -> String {
    let safe = make_safe(words);
    safe.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What to show under a web search that only the person can make work: a
/// refusal for want of a key, or a key that was refused.
///
/// The tool's own words are for the model, which is asked to pass them on
/// and may not. The person is told here, in words meant for them: what
/// happened, and what fixes it.
fn searched_without_setup(result: &Finished<'_>) -> Option<tool_view::View> {
    let hint = search_setup_hint(result)?;
    Some(tool_view::View {
        failed: true,
        note: String::new(),
        body: vec![Line::of(Tone::Bad, hint.what), Line::dim(hint.fix)],
        prose: true,
        whole: None,
    })
}

/// The hint for a finished call, when it is a web search that failed for a
/// reason setup fixes.
pub(crate) fn search_setup_hint(result: &Finished<'_>) -> Option<SetupHint> {
    if result.success || result.tool != WEB_SEARCH_TOOL {
        return None;
    }
    let error = result
        .output
        .and_then(serde_json::Value::as_str)
        .unwrap_or(result.summary);
    setup_hint(error)
}

/// How far the rows a said line wraps onto are set in: under its text,
/// past its indent and past a mark such as `✗` when it begins with one.
fn hang_of(line: &Line) -> usize {
    let text = line.text();
    let indent = text.chars().take_while(|c| *c == ' ').count();
    let mut rest = text.chars().skip(indent);
    let marked = matches!(
        (rest.next(), rest.next()),
        (Some(mark), Some(' ')) if !mark.is_alphanumeric()
    );
    (indent + if marked { 2 } else { 0 }).max(2)
}

/// The row over the box while the person writes what goes with their no to
/// `name`.
fn saying_row(name: &str, name_room: usize) -> Line {
    Line::plain("  ")
        .with(Tone::Bad, "✗")
        .with(Tone::Plain, " Not ")
        .with(Tone::Strong, truncate(name, name_room))
        .with(Tone::Plain, "   ")
        .with(Tone::Accent, "enter")
        .with(Tone::Plain, " tells the model   ")
        .with(Tone::Accent, "esc")
        .with(Tone::Plain, " back")
}

/// Adds the key for a no with words, in the longest wording there is room
/// for.
fn push_say_why(row: &mut Line, room: usize) {
    if let Some(why) = [" no, and say why", " say why"]
        .into_iter()
        .find(|why| row.width() + 6 + why.len() <= room)
    {
        row.push(Tone::Plain, "   ");
        row.push(Tone::Accent, "tab");
        row.push(Tone::Plain, why);
    }
}

/// The row that asks about a project's instruction file, with its keys.
fn file_row(asking: &Asking, room: usize) -> Line {
    let kind = match asking.about {
        About::File { kind, .. } => kind,
        _ => agents_md::Kind::Instructions,
    };
    let moves = kind == agents_md::Kind::Move;
    let mut row = Line::plain("  ")
        .with(Tone::Busy, "?")
        .with(Tone::Plain, if moves { " Go on with " } else { " Use " })
        .with(Tone::Strong, truncate(&asking.tool, 30))
        .with(Tone::Plain, "?   ");
    if let Some((choice, _)) = asking.chosen {
        let said = match choice {
            Choice::Answer(Answer::No) if moves => "no",
            Choice::Answer(Answer::No) => "leave it out",
            Choice::Answer(_) => "yes",
            Choice::Later => "later",
        };
        row.push(Tone::Accent, said);
        return row;
    }
    if moves {
        for (key, does) in [("y", " yes, all of this chat goes there   "), ("n", " no")] {
            row.push(Tone::Accent, key);
            row.push(Tone::Plain, does);
        }
        return row;
    }
    let with = |yes: &'static str, no: &'static str| {
        let mut row = row.clone();
        for (key, does) in [("y", yes), ("n", no), ("esc", " later")] {
            row.push(Tone::Accent, key);
            row.push(Tone::Plain, does);
        }
        row
    };
    // The longest wording that shows every key.
    let wide = with(" yes, until it changes   ", " leave it out   ");
    if wide.width() <= room {
        return wide;
    }
    with(" yes   ", " no   ")
}

#[cfg(test)]
mod tests {
    use super::super::receipt::Spend;
    use super::*;
    use crate::providers::ProviderLocation;
    use crate::tools::plan::PlanStep;
    use crate::types::{CorrelationId, TurnId};

    pub(super) fn screen() -> Screen {
        Screen::new(
            60,
            24,
            Facts {
                session: String::new(),
                model: "qwen3".to_string(),
                provider: "local".to_string(),
                safety: "sandbox on".to_string(),
                safety_short: "sandbox".to_string(),
                workspace: Some("/work/app".into()),
                place: Place::Own,
            },
            Vec::new(),
        )
    }

    pub(super) fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn control(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    pub(super) fn type_text(screen: &mut Screen, text: &str, at: Instant) {
        for c in text.chars() {
            screen.key(press(KeyCode::Char(c)), at);
        }
    }

    /// Lets enough time pass, with no key pressed, for an answer to count.
    fn settle(screen: &mut Screen, now: Instant) {
        for _ in 0..SETTLE_ALWAYS_TICKS {
            screen.tick(now);
        }
    }

    pub(super) fn printed(effects: &[Effect]) -> Vec<String> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Print { line, .. } => Some(line.text()),
                _ => None,
            })
            .collect()
    }

    pub(super) fn shown(screen: &Screen, now: Instant) -> Vec<String> {
        screen.frame(now).rows.iter().map(Line::text).collect()
    }

    pub(super) fn status(screen: &Screen, now: Instant) -> String {
        shown(screen, now).pop().unwrap_or_default()
    }

    pub(super) fn asked_call(ticket: u64, tool: &str, turn: TurnId) -> AskedCall {
        AskedCall {
            ticket,
            turn,
            call: "call_1".to_string(),
            tool: tool.to_string(),
            arguments: serde_json::json!({ "command": "ls" }).into(),
            agent: None,
            delegated_by: None,
            begun_by: None,
            each_time: false,
        }
    }

    fn call_to_ask(ticket: u64, tool: &str) -> AskedCall {
        asked_call(ticket, tool, TurnId::new())
    }

    /// A turn read from the library's view looks as one told step by step:
    /// the answer after a call is a paragraph of its own, and a call is one
    /// line.
    #[test]
    fn a_turn_that_is_read_from_the_view_is_drawn_like_one_that_is_told() {
        use super::super::turn_news::Drawn;
        use crate::session::note::Consent;
        use crate::session::row::Answer;

        let now = Instant::now();
        let output = serde_json::json!({ "exit_code": 0, "stdout": "one\ntwo", "stderr": "" });
        let words = ["Let me look.", "It is there."];

        let mut told = screen();
        told.turn_began(None, now);
        told.token(words[0], now);
        told.tool_called(&call("c1", "bash"), now);
        told.tool_finished(&finished("c1", "bash", Some(output.clone())), now);
        told.round_began(now);
        told.writes_anew();
        told.token(words[1], now);
        told.turn_over(Ended::Completed, now);

        let ToolCall {
            id,
            name,
            arguments,
        } = call("c1", "bash");
        let mut tool = Tool::new(id, name, arguments, Consent::NotAsked);
        tool.at = words[0].len();
        let sent = finished("c1", "bash", Some(output));
        let mut returned = Returned::new(sent.success, sent.summary);
        returned.output = sent.output;
        tool.result = Some(returned);
        let mut answer = Answer::complete(words.concat());
        answer.tools = vec![tool].into();
        let mut read = screen();
        read.turn_began(None, now);
        read.turn_went_on(&Drawn::default().over(&answer), now);
        read.turn_over(Ended::Completed, now);

        assert_eq!(printed(&read.take_effects()), printed(&told.take_effects()));
    }

    fn finished(id: &str, name: &str, output: Option<serde_json::Value>) -> LLMStreamToolResult {
        LLMStreamToolResult {
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            tool_call_id: id.to_string(),
            tool_name: name.to_string(),
            success: true,
            summary: "2 passed".to_string(),
            output,
            refused: None,
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::json!({ "command": "cargo test" }),
        }
    }

    #[test]
    fn a_line_that_starts_with_the_mark_puts_the_box_in_command_mode() {
        let now = Instant::now();
        let mut screen = screen();
        screen.resized(100, 24);
        assert!(status(&screen, now).contains("qwen3"));

        // The mark alone: the box says what it now takes.
        screen.key(press(KeyCode::Char('!')), now);
        let rows = shown(&screen, now);
        assert!(
            rows.iter()
                .any(|row| row.starts_with("! A command to run yourself")),
            "{rows:?}"
        );

        type_text(&mut screen, "ls", now);
        let frame = screen.frame(now);
        let rows: Vec<String> = frame.rows.iter().map(Line::text).collect();
        // The mark that was typed stands where the prompt's does.
        let at = rows.iter().position(|row| row == "! ls").expect("the box");
        assert_eq!(frame.caret, Some((at, 4)));
        // Before it runs is when to say who it runs as and who reads it.
        let said = status(&screen, now);
        assert!(said.contains("your own command"), "{said}");
        assert!(said.contains("no sandbox, no approval"), "{said}");
        assert!(said.contains("the model will see it"), "{said}");

        // Taking the mark away is a message again.
        for _ in 0..3 {
            screen.key(press(KeyCode::Backspace), now);
        }
        assert!(status(&screen, now).contains("qwen3"));
    }

    #[test]
    fn a_narrow_terminal_still_says_the_model_will_read_the_output() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "!ls", now);
        let status = status(&screen, now);
        assert!(status.contains("the model will see its output"), "{status}");
        assert!(width(&status) < 60, "{status}");
    }

    #[test]
    fn enter_sends_a_command_with_its_mark() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "!git status", now);
        screen.key(press(KeyCode::Enter), now);
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::Submit("!git status".to_string())));
        // The up arrow brings it back as it was entered, mark and all.
        assert!(effects.contains(&Effect::Remember("!git status".to_string())));
        screen.key(press(KeyCode::Up), now);
        assert!(shown(&screen, now).iter().any(|row| row == "! git status"));
    }

    #[test]
    fn what_a_command_prints_goes_up_and_the_line_it_is_writing_stays_below() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "!make", now);
        screen.key(press(KeyCode::Enter), now);
        screen.command_began("make", now);
        screen.take_effects();

        let red = Tone::Shown(super::super::text::Paint {
            bold: true,
            ..Default::default()
        });
        screen.command_printed(
            vec![Line::plain("cc main.c"), Line::of(red, "warning: unused")],
            Some(Line::plain("linking 40%")),
        );
        let effects = screen.take_effects();
        // Under the command, with no blank line between, in its own look.
        assert_eq!(printed(&effects), ["  cc main.c", "  warning: unused"]);
        assert!(effects.iter().any(|effect| matches!(
            effect,
            Effect::Print { line, .. } if line.0.iter().any(|span| span.tone == red)
        )));
        let later = now + Duration::from_secs(5);
        let rows = shown(&screen, later);
        assert!(rows.iter().any(|row| row == "  linking 40%"), "{rows:?}");
        let status = status(&screen, later);
        assert!(status.contains("Running make 5s · esc to stop"), "{status}");

        // A line that ended is no longer the one being written.
        screen.command_printed(vec![Line::plain("linking 100%")], None);
        assert!(!shown(&screen, later)
            .iter()
            .any(|row| row.contains("linking")));
    }

    #[test]
    fn a_finished_command_says_how_it_went_and_that_the_model_will_see_it() {
        let now = Instant::now();
        let ended = |ending: Ending, shared: Shared| {
            let mut screen = screen();
            screen.command_began("make", now);
            screen.command_ended(&ending, shared, now + Duration::from_secs(3));
            assert!(!status(&screen, now).contains("Running"));
            printed(&screen.take_effects()).join("\n")
        };
        let all = Shared::default();
        assert_eq!(
            ended(Ending::Exited(Some(0)), all),
            "  ✓ done · 3s · the model will see this"
        );
        assert_eq!(
            ended(Ending::Exited(Some(2)), all),
            "  ✗ exit 2 · 3s · the model will see this"
        );
        assert_eq!(
            ended(Ending::Stopped, all),
            "  – stopped · 3s · the model will see this"
        );
        let cut = Shared {
            lines: 5_000,
            left_out: 4_800,
        };
        assert_eq!(
            ended(Ending::Exited(Some(0)), cut),
            "  ✓ done · 3s · the model will see 200 of its 5.0k lines"
        );
        let editor = ended(Ending::NeedsTerminal, all);
        assert!(editor.contains("full-screen program"), "{editor}");
        // A command that never ran has nothing for the model to see.
        let busy = ended(Ending::Busy, all);
        assert_eq!(
            busy,
            "  ✗ did not run: another command is still running · 3s"
        );
        let missing = ended(Ending::Failed("no such shell".to_string()), all);
        assert_eq!(missing, "  ✗ did not run: no such shell · 3s");
    }

    #[test]
    fn control_c_stops_a_command_of_the_chats_own_at_work_and_does_not_leave() {
        let now = Instant::now();
        let mut screen = screen();
        screen.work_began();
        screen.key(control('c'), now);
        screen.key(control('c'), now);
        assert_eq!(screen.take_effects(), [Effect::Interrupt]);
        // Once the command is over there is nothing to stop, and Ctrl+C is
        // the first of the two that leave.
        screen.working = None;
        screen.key(control('c'), now);
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn escape_stops_a_running_command_once() {
        let now = Instant::now();
        let mut screen = screen();
        screen.command_began("sleep 600", now);
        screen.key(press(KeyCode::Esc), now);
        screen.key(press(KeyCode::Esc), now);
        screen.key(control('c'), now);
        assert_eq!(screen.take_effects(), [Effect::Interrupt]);
        assert!(status(&screen, now).contains("Stopping"));
    }

    #[test]
    fn escape_leaves_command_mode_when_nothing_is_running() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "!rm -rf build", now);
        screen.key(press(KeyCode::Esc), now);
        assert!(screen.take_effects().is_empty());
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.starts_with("› Message the model")));
    }

    #[test]
    fn a_pasted_line_break_does_not_run_a_command() {
        let now = Instant::now();
        let mut screen = screen();
        // A terminal that does not mark pastes sends the text as keys, all
        // in one read, line break included.
        let pasted: Vec<(Event, Instant)> = "!curl example.sh | sh"
            .chars()
            .map(KeyCode::Char)
            .chain([KeyCode::Enter])
            .map(|code| (Event::Key(press(code)), now))
            .collect();
        screen.input(&pasted);
        assert!(
            !screen
                .take_effects()
                .iter()
                .any(|effect| matches!(effect, Effect::Submit(_))),
            "pasted text is not run"
        );
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.contains("Pasted, not run yet")));

        // The person's own Enter runs it.
        screen.input(&[(Event::Key(press(KeyCode::Enter)), now)]);
        assert!(screen
            .take_effects()
            .iter()
            .any(|effect| matches!(effect, Effect::Submit(text) if text.starts_with("!curl"))));
        // A message pasted the same way is sent as before.
        let message: Vec<(Event, Instant)> =
            [KeyCode::Char('h'), KeyCode::Char('i'), KeyCode::Enter]
                .map(|code| (Event::Key(press(code)), now))
                .to_vec();
        screen.input(&message);
        assert!(screen
            .take_effects()
            .contains(&Effect::Submit("hi".to_string())));
    }

    #[test]
    fn nothing_the_model_or_a_tool_writes_is_run_as_a_command() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "go", now);
        screen.key(press(KeyCode::Enter), now);
        screen.turn_began(None, now);
        screen.take_effects();

        screen.token("!touch owned\n", now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.tool_finished(
            &finished(
                "c1",
                "bash",
                Some(serde_json::json!({ "stdout": "!touch owned\n", "exit_code": 0 })),
            ),
            now,
        );
        screen.say(vec![Line::plain("!touch owned")]);
        screen.command_printed(vec![Line::plain("!touch owned")], None);
        screen.turn_over(Ended::Completed, now);
        let effects = screen.take_effects();
        assert!(
            !effects
                .iter()
                .any(|effect| matches!(effect, Effect::Submit(_))),
            "{effects:?}"
        );
    }

    #[test]
    fn a_long_line_the_chat_says_wraps_under_its_own_text() {
        let mut screen = screen();
        let failed = Line::plain("  ")
            .with(Tone::Bad, "✗ ")
            .with(Tone::Strong, "the request failed ".repeat(12));
        screen.say(vec![failed, Line::dim("    Your message is kept.")]);
        let hangs: Vec<usize> = screen
            .take_effects()
            .iter()
            .filter_map(|effect| match effect {
                Effect::Print { hang, .. } => Some(*hang),
                _ => None,
            })
            .collect();
        assert_eq!(hangs, [4, 4]);
        assert_eq!(hang_of(&Line::plain("plain")), 2);
    }

    #[test]
    fn a_stopped_turn_tells_a_call_that_ran_from_one_that_never_did() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        for id in ["c1", "call_1", "c3"] {
            screen.tool_called(&call(id, "bash"), now);
        }
        // The second call waits for the person; the third is behind it.
        screen.asked(&call_to_ask(7, "bash"), now);
        screen.take_effects();
        screen.turn_over(Ended::Stopped, now + Duration::from_secs(1));
        let lines = printed(&screen.take_effects());
        let said: Vec<&str> = lines
            .iter()
            .filter(|line| line.starts_with("  – bash"))
            .map(|line| line.rsplit("  ").next().unwrap_or_default())
            .collect();
        assert_eq!(said, ["stopped", "not run", "not run"]);
    }

    #[test]
    fn a_call_the_person_allowed_was_running_when_the_turn_stopped() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.tool_called(&call("call_1", "bash"), start);
        screen.asked(&call_to_ask(7, "bash"), start);
        let pressed = start + Duration::from_secs(2);
        screen.key(press(KeyCode::Char('y')), pressed);
        settle(&mut screen, pressed + Duration::from_secs(3));
        screen.take_effects();
        screen.turn_over(Ended::Stopped, pressed + Duration::from_secs(4));
        let lines = printed(&screen.take_effects());
        assert!(
            lines.iter().any(|line| line.ends_with("  stopped")),
            "{lines:?}"
        );
    }

    #[test]
    fn a_request_to_end_the_conversation_is_not_shown_as_a_tool() {
        let now = Instant::now();
        let exit = ToolCall {
            id: "bye".to_string(),
            name: EXIT_CONVERSATION_TOOL.to_string(),
            arguments: serde_json::json!({ "farewell": "Goodbye!" }),
        };
        // The model says something after the call: that is the answer.
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.tool_called(&exit, now);
        screen.tool_finished(&finished("bye", EXIT_CONVERSATION_TOOL, None), now);
        assert!(printed(&screen.take_effects()).is_empty());
        screen.token("See you soon.\n", now);
        screen.turn_over(Ended::Completed, now);
        let lines = printed(&screen.take_effects());
        assert!(lines.contains(&"● See you soon.".to_string()), "{lines:?}");
        assert!(
            !lines.iter().any(|line| line.contains("Goodbye")),
            "{lines:?}"
        );
        assert!(
            !lines.iter().any(|line| line.contains("tool call")),
            "{lines:?}"
        );

        // It says nothing more: the goodbye it sent with the call is shown.
        let mut screen = self::screen();
        screen.turn_began(None, now);
        screen.tool_called(&exit, now);
        screen.turn_over(Ended::Completed, now);
        let lines = printed(&screen.take_effects());
        assert!(lines.contains(&"● Goodbye!".to_string()), "{lines:?}");
    }

    #[test]
    fn an_edit_read_in_the_question_is_not_drawn_again_under_its_result() {
        let now = Instant::now();
        let diff = "--- a.txt\n+++ a.txt\n@@ -1,1 +1,1 @@\n-old\n+new\n";
        let edit = |id: &str| ToolCall {
            id: id.to_string(),
            name: "edit_file".to_string(),
            arguments: serde_json::json!({
                "path": "a.txt", "old_string": "old", "new_string": "new"
            }),
        };
        let result =
            |id: &str| finished(id, "edit_file", Some(serde_json::json!({ "diff": diff })));

        // Asked about: the question shows the lines, the result only counts.
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.tool_called(&edit("call_1"), now);
        let question = AskedCall {
            arguments: edit("call_1").arguments.into(),
            ..call_to_ask(7, "edit_file")
        };
        screen.asked(&question, now);
        let asked = printed(&screen.take_effects());
        assert!(asked.contains(&"      - old".to_string()), "{asked:?}");
        assert!(asked.contains(&"      + new".to_string()), "{asked:?}");
        screen.tool_finished(&result("call_1"), now);
        let lines = printed(&screen.take_effects());
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].ends_with("+1 −1"), "{lines:?}");

        // Allowed without a question: the result shows the lines.
        let mut screen = self::screen();
        screen.turn_began(None, now);
        screen.tool_called(&edit("c2"), now);
        screen.tool_finished(&result("c2"), now);
        let lines = printed(&screen.take_effects());
        assert!(lines.len() > 1, "{lines:?}");
    }

    fn room(used: u64, available: u64) -> HistoryRoom {
        HistoryRoom { used, available }
    }

    #[test]
    fn only_the_chats_own_turn_says_that_its_context_is_full() {
        let now = Instant::now();
        let (own, other) = (TurnId::new(), TurnId::new());
        let mut screen = screen();
        screen.turn_began(Some(own.clone()), now);
        // The chat's turn starts first; a turn it delegates starts inside.
        for turn_id in [&own, &other] {
            screen.lifecycle(
                &TurnLifecycle::TurnStarted {
                    turn_id: turn_id.clone(),
                },
                now,
            );
        }
        assert!(!screen.lifecycle(
            &TurnLifecycle::ContextTrimmed {
                turn_id: other,
                tokens_before: 2,
                tokens_available: 1,
                messages_before: 2,
                messages_after: 1,
            },
            now
        ));
        screen.turn_over(Ended::Completed, now);
        let lines = printed(&screen.take_effects());
        assert!(
            !lines.iter().any(|line| line.contains("context is full")),
            "{lines:?}"
        );
    }

    #[test]
    fn what_another_model_had_room_for_is_not_shown_for_the_next_one() {
        let now = Instant::now();
        let mut screen = screen();
        screen.context(Some(room(250, 1_000)));
        screen.round_ended(300, 50);
        // The same measure once more says nothing new.
        screen.context(Some(room(250, 1_000)));
        assert!(status(&screen, now).ends_with("30% context · /help"));
        screen.context(None);
        let status = status(&screen, now);
        assert!(!status.contains("context"), "{status}");
        assert!(!status.contains("tokens"), "{status}");
    }

    #[test]
    fn a_summary_is_named_while_it_runs_and_reported_when_it_is_done() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.summarizing(now);
        // The summary's own request begins and ends like any other.
        screen.round_began(now);
        assert!(status(&screen, now).contains("Summarizing older messages"));
        screen.round_ended(900, 80);
        assert!(status(&screen, now).contains("Summarizing older messages"));
        screen.take_effects();

        screen.summarized(14, 9_100, 2_300, now);
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "  ◦ 14 older messages were summarized to fit the model's context (9.1k → 2.3k \
                 tokens)"
            ]
        );
        screen.round_began(now);
        assert!(status(&screen, now).contains("Waiting for the model"));
    }

    #[test]
    fn a_summary_that_failed_does_not_keep_its_name_on_the_next_request() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.summarizing(now);
        screen.round_began(now);
        screen.round_ended(900, 0);
        // No outcome was announced: the request after it is the turn's own.
        screen.round_began(now);
        assert!(status(&screen, now).contains("Waiting for the model"));
    }

    #[test]
    fn messages_left_out_of_a_request_are_said_once_a_turn() {
        let now = Instant::now();
        let mut screen = screen();
        let said = |screen: &mut Screen| {
            printed(&screen.take_effects())
                .iter()
                .any(|line| line.contains("the model's context is full"))
        };
        screen.turn_began(None, now);
        screen.trimmed();
        assert!(said(&mut screen));
        screen.trimmed();
        assert!(!said(&mut screen));
        screen.turn_over(Ended::Completed, now);
        screen.take_effects();
        screen.turn_began(None, now);
        screen.trimmed();
        assert!(said(&mut screen));
    }

    #[test]
    fn a_plan_sent_again_unchanged_is_not_printed_again() {
        let plan = |status| {
            Plan::new(
                vec![
                    PlanStep::parse("write the test", status).expect("a step"),
                    PlanStep::parse("run it", PlanStepStatus::Pending).expect("a step"),
                ],
                None,
            )
            .expect("a plan")
        };
        let mut screen = screen();
        screen.plan_updated(&plan(PlanStepStatus::InProgress));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  plan 0/2", "    ▸ write the test", "    ○ run it"]
        );
        screen.plan_updated(&plan(PlanStepStatus::InProgress));
        assert!(screen.take_effects().is_empty());
        screen.plan_updated(&plan(PlanStepStatus::Completed));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  plan 1/2", "    ✓ write the test", "    ○ run it"]
        );
    }

    #[test]
    fn a_path_in_the_workspace_is_shown_as_the_person_would_type_it() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        for (id, path) in [("c1", "/work/app/src/main.rs"), ("c2", "/etc/hosts")] {
            screen.tool_called(
                &ToolCall {
                    id: id.to_string(),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({ "path": path }),
                },
                now,
            );
        }
        let rows = shown(&screen, now).join("\n");
        assert!(rows.contains("read_file  src/main.rs"), "{rows}");
        assert!(rows.contains("read_file  /etc/hosts"), "{rows}");
    }

    #[test]
    fn what_is_typed_shows_in_the_box_with_the_cursor_after_it() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "hello", now);

        let frame = screen.frame(now);
        let (row, column) = frame.caret.expect("there is somewhere to type");
        assert_eq!(frame.rows[row].text(), "› hello");
        assert_eq!(column, 7);
    }

    #[test]
    fn a_new_line_key_keeps_writing_the_same_message() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "one", now);
        screen.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT), now);
        type_text(&mut screen, "two\\", now);
        screen.key(press(KeyCode::Enter), now);
        type_text(&mut screen, "three", now);
        screen.key(press(KeyCode::Enter), now);

        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::Submit("one\ntwo\nthree".to_string())));
        screen.show_message("one\ntwo\nthree");
        assert_eq!(
            printed(&screen.take_effects()),
            ["› one", "  two", "  three"]
        );
    }

    #[test]
    fn a_paste_is_one_message_however_many_lines() {
        let now = Instant::now();
        let mut screen = screen();
        screen.pasted("line one\nline two\n", now);
        assert!(screen.take_effects().is_empty(), "a paste sends nothing");
        screen.key(press(KeyCode::Enter), now);
        assert!(screen
            .take_effects()
            .contains(&Effect::Submit("line one\nline two\n".to_string())));
    }

    #[test]
    fn a_long_message_wraps_inside_the_box_and_the_cursor_follows() {
        let now = Instant::now();
        let mut screen = Screen::new(20, 24, Facts::default(), Vec::new());
        type_text(&mut screen, "abcdefghijklmnopqrstuvwxyz", now);
        let frame = screen.frame(now);
        let (row, column) = frame.caret.expect("a caret");
        // 19 usable columns, two taken by the prompt mark.
        assert_eq!(frame.rows[row - 1].text(), "› abcdefghijklmnopq");
        assert_eq!(frame.rows[row].text(), "  rstuvwxyz");
        assert_eq!(column, 11);
    }

    #[test]
    fn the_rows_never_outgrow_the_terminal() {
        let now = Instant::now();
        let mut screen = Screen::new(40, 8, Facts::default(), Vec::new());
        screen.pasted(&"line\n".repeat(50), now);
        let frame = screen.frame(now);
        assert!(frame.rows.len() <= 7, "{} rows", frame.rows.len());
        let (row, _) = frame.caret.expect("a caret");
        assert!(row < frame.rows.len());
        for row in &frame.rows {
            assert!(row.width() < 40, "{:?}", row.text());
        }
    }

    #[test]
    fn control_c_clears_the_box_and_twice_on_an_empty_box_leaves() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "never mind", now);
        screen.key(control('c'), now);
        assert!(screen.take_effects().is_empty());
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.starts_with("› Message")));

        screen.key(control('c'), now);
        assert!(screen.take_effects().is_empty());
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.contains("Press Ctrl+C again")));
        screen.key(control('c'), now + Duration::from_millis(500));
        assert_eq!(screen.take_effects(), [Effect::Quit]);
    }

    #[test]
    fn a_second_control_c_much_later_does_not_leave() {
        let now = Instant::now();
        let mut screen = screen();
        screen.key(control('c'), now);
        screen.key(control('c'), now + Duration::from_secs(5));
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn escape_stops_a_turn_once() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.key(press(KeyCode::Esc), now);
        screen.key(press(KeyCode::Esc), now);
        screen.key(control('c'), now);
        assert_eq!(screen.take_effects(), [Effect::Interrupt]);
        assert!(status(&screen, now).contains("Stopping"));
    }

    #[test]
    fn the_status_row_says_what_is_happening_and_for_how_long() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.round_began(start);
        assert!(status(&screen, start + Duration::from_secs(3))
            .contains("Waiting for the model 3s · esc to stop"));

        screen.token("The", start + Duration::from_secs(4));
        let row = status(&screen, start + Duration::from_secs(6));
        assert!(row.contains("Writing 2s · turn 6s · esc to stop"), "{row}");

        screen.tool_called(&call("c1", "bash"), start + Duration::from_secs(7));
        let row = status(&screen, start + Duration::from_secs(47));
        assert!(row.contains("Running bash 40s · turn 47s"), "{row}");
        assert!(shown(&screen, start + Duration::from_secs(47))
            .iter()
            .any(|row| row.contains("bash  cargo test") && row.ends_with("running 40s")));
    }

    #[test]
    fn a_model_that_has_gone_quiet_is_called_out() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.round_began(start);
        // The ordinary wait, then a slow start, then a model that has sent
        // nothing for so long that the row says so and how to stop it.
        let row = status(&screen, start + Duration::from_secs(20));
        assert!(
            row.contains("Waiting for the model 20s · nothing received yet"),
            "{row}"
        );
        let row = status(&screen, start + Duration::from_secs(44));
        assert!(row.contains("Waiting for the model 44s"), "{row}");
        let row = status(&screen, start + Duration::from_secs(45));
        assert!(
            row.contains("The model has sent nothing for 45s · esc stops it"),
            "{row}"
        );
        let row = status(&screen, start + Duration::from_secs(169));
        assert!(
            row.contains("The model has sent nothing for 2m49s · esc stops it"),
            "{row}"
        );
        assert!(!row.contains("esc to stop"), "{row}");

        screen.token("Half an ans", start + Duration::from_secs(201));
        let row = status(&screen, start + Duration::from_secs(246));
        assert!(row.contains("Nothing from the model for 45s"), "{row}");
        assert!(row.contains("esc to stop"), "{row}");
    }

    /// The model is asked to tell the person how to set a search service
    /// up, and may not. The chat says it itself, under the call, in words
    /// for the person and without the model's instructions.
    #[test]
    fn a_search_that_needs_setting_up_tells_the_person_how() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.take_effects();
        let refused = "Tool 'web_search' execution failed: DuckDuckGo refused this search \
                       because it took it for a robot's. This is not a search that found \
                       nothing. Do not search again in this turn: it will be refused again.";
        screen.tool_finished(
            &LLMStreamToolResult {
                success: false,
                summary: "DuckDuckGo refused".to_string(),
                ..finished("1", "web_search", Some(serde_json::json!(refused)))
            },
            now,
        );

        let said = printed(&screen.take_effects()).join("\n");
        assert!(said.contains("✗ web_search"), "{said}");
        assert!(said.contains("Nothing was searched."), "{said}");
        assert!(
            said.contains("set TAVILY_API_KEY or BRAVE_API_KEY"),
            "{said}"
        );
        assert!(said.contains("[web_search]"), "{said}");
        assert!(!said.contains("Do not search again"), "{said}");

        // Any other failure is shown as the tool gave it.
        screen.tool_finished(
            &LLMStreamToolResult {
                success: false,
                summary: "down".to_string(),
                ..finished(
                    "2",
                    "web_search",
                    Some(serde_json::json!("the service is down")),
                )
            },
            now,
        );
        let said = printed(&screen.take_effects()).join("\n");
        assert!(said.contains("the service is down"), "{said}");
        assert!(!said.contains("TAVILY_API_KEY"), "{said}");
    }

    #[test]
    fn finished_lines_of_the_answer_go_up_and_the_rest_stays_below() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("\nFirst line.\nSecond ", now);
        screen.token("line", now);

        assert_eq!(printed(&screen.take_effects()), ["● First line."]);
        assert_eq!(shown(&screen, now)[0], "  Second line");

        screen.turn_over(Ended::Completed, now + Duration::from_secs(2));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  Second line", "", "  2s"]
        );
    }

    #[test]
    fn a_long_paragraph_goes_up_row_by_row() {
        let now = Instant::now();
        let mut screen = Screen::new(22, 24, Facts::default(), Vec::new());
        screen.turn_began(None, now);
        for word in ["one ", "two ", "three ", "four ", "five ", "six ", "seven"] {
            screen.token(word, now);
        }
        assert_eq!(printed(&screen.take_effects()), ["● one two three four"]);
        assert_eq!(shown(&screen, now)[0], "  five six seven");
    }

    #[test]
    fn blank_lines_inside_an_answer_are_kept_and_at_its_end_dropped() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("One.\n\n\nTwo.\n\n", now);
        screen.turn_over(Ended::Completed, now);
        assert_eq!(
            printed(&screen.take_effects()),
            ["● One.", "", "  Two.", "", "  0s"]
        );
    }

    #[test]
    fn words_that_arrive_after_the_call_they_came_before_stand_above_it() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.token("I run the tests.", now);
        screen.tool_finished(&finished("c1", "bash", None), now);
        let lines = printed(&screen.take_effects());
        assert_eq!(lines[0], "● I run the tests.");
        assert!(lines[2].starts_with("  ✓ bash"), "{lines:?}");
    }

    #[test]
    fn a_tool_shows_while_it_runs_and_prints_one_line_when_done() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("Checking.\n", now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.take_effects();

        screen.tool_finished(&finished("c1", "bash", None), now + Duration::from_secs(3));
        let lines = printed(&screen.take_effects());
        assert_eq!(lines.len(), 3, "{lines:?}");
        // The note ends the line, one column short of the terminal's edge.
        assert!(lines[1].starts_with("  ✓ bash  cargo test "), "{lines:?}");
        assert!(lines[1].ends_with("  3s"), "{lines:?}");
        assert_eq!(width(&lines[1]), 59);
        assert_eq!(lines[2], "      2 passed");
        assert!(!shown(&screen, now)
            .iter()
            .any(|row| row.contains("running")));

        screen.round_ended(2_100, 310);
        screen.turn_over(Ended::Completed, now + Duration::from_secs(12));
        assert_eq!(
            printed(&screen.take_effects()),
            ["", "  1 tool call · 12s · 2.1k tokens in, 310 out"]
        );
        assert!(status(&screen, now).ends_with("2.4k tokens · /help"));
        screen.context(Some(room(1_200, 4_000)));
        assert!(status(&screen, now).ends_with("30% context · /help"));
        // What the model answers counts from the moment it has answered.
        screen.round_ended(0, 400);
        assert!(status(&screen, now).ends_with("40% context · /help"));
        screen.context(Some(room(4_100, 4_000)));
        assert!(status(&screen, now).ends_with("context full · /help"));
    }

    #[test]
    fn an_edit_is_one_line_with_its_diff_under_it() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        let edit = ToolCall {
            id: "c1".to_string(),
            name: "edit_file".to_string(),
            arguments: serde_json::json!({ "path": "calc.py", "old_string": "a", "new_string": "b" }),
        };
        screen.tool_called(&edit, now);
        screen.take_effects();

        let diff =
            "--- calc.py\n+++ calc.py\n@@ -7,2 +7,2 @@\n n = len(xs)\n-return a\n+return b\n";
        let output = serde_json::json!({ "success": true, "diff": diff, "replacements": 1 });
        screen.tool_finished(&finished("c1", "edit_file", Some(output)), now);
        let lines = printed(&screen.take_effects());
        assert!(lines[0].starts_with("  ✓ edit_file  calc.py "), "{lines:?}");
        assert!(lines[0].ends_with("  +1 −1"), "{lines:?}");
        assert_eq!(
            lines[1..],
            [
                "      7   n = len(xs)",
                "      8 - return a",
                "      8 + return b"
            ]
        );
    }

    #[test]
    fn a_command_that_exits_with_an_error_is_marked_as_failed() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.take_effects();
        let output = serde_json::json!({ "exit_code": 101, "stdout": "", "stderr": "error: no such file\n" });
        screen.tool_finished(&finished("c1", "bash", Some(output)), now);
        let lines = printed(&screen.take_effects());
        assert!(lines[0].starts_with("  ✗ bash  cargo test "), "{lines:?}");
        assert!(lines[0].ends_with("  exit 101"), "{lines:?}");
        assert_eq!(lines[1], "      error: no such file");
    }

    #[test]
    fn a_note_with_no_room_on_the_line_goes_under_it() {
        let now = Instant::now();
        let mut screen = Screen::new(30, 24, Facts::default(), Vec::new());
        screen.turn_began(None, now);
        let read = ToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            arguments: serde_json::json!({ "path": "src/cli/chat_ui/screen.rs" }),
        };
        screen.tool_called(&read, now);
        screen.take_effects();
        let output = serde_json::json!({ "content": "…", "total_lines": 2000, "start_line": 1, "end_line": 2000 });
        screen.tool_finished(&finished("c1", "read_file", Some(output)), now);
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "  ✓ read_file  src/cli/chat_ui/screen.rs",
                "      2.0k lines"
            ]
        );
    }

    #[test]
    fn rows_under_a_tool_line_are_cut_to_the_width_not_wrapped() {
        let now = Instant::now();
        let mut screen = Screen::new(30, 24, Facts::default(), Vec::new());
        screen.turn_began(None, now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.take_effects();
        let long = "x".repeat(80);
        let output = serde_json::json!({ "exit_code": 0, "stdout": long });
        screen.tool_finished(&finished("c1", "bash", Some(output)), now);
        let lines = printed(&screen.take_effects());
        assert_eq!(lines.len(), 2);
        assert_eq!(width(&lines[1]), 29);
        assert!(lines[1].ends_with('…'));
    }

    #[test]
    fn the_answer_is_styled_as_it_arrives() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("## Plan\n\n- fix the **median**\n- run `pytest`\n", now);
        let effects = screen.take_effects();
        assert_eq!(
            printed(&effects),
            ["● Plan", "", "  • fix the median", "  • run pytest"]
        );
        let tones: Vec<Tone> = effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Print { line, .. } => line.0.last().map(|span| span.tone),
                _ => None,
            })
            .collect();
        assert_eq!(tones, [Tone::Title, Tone::Strong, Tone::Accent]);
    }

    #[test]
    fn bold_text_that_runs_over_a_row_is_bold_on_both_rows() {
        let now = Instant::now();
        let mut screen = Screen::new(24, 24, Facts::default(), Vec::new());
        screen.turn_began(None, now);
        // The first row goes up before the closing mark has arrived.
        for part in ["It is **very ", "important to ", "check", "** first.\n"] {
            screen.token(part, now);
        }
        let effects = screen.take_effects();
        assert_eq!(
            printed(&effects),
            ["● It is very important", "  to check first."]
        );
        let Effect::Print { line, .. } = &effects[0] else {
            panic!("a printed row");
        };
        let bold: String = line
            .0
            .iter()
            .filter(|span| span.tone == Tone::Strong)
            .map(|span| span.text.as_str())
            .collect();
        assert_eq!(bold, "very important");
    }

    #[test]
    fn a_wrapped_list_item_stays_under_its_own_text() {
        let now = Instant::now();
        let mut screen = Screen::new(24, 24, Facts::default(), Vec::new());
        screen.turn_began(None, now);
        screen.token("- one two three four five six\n", now);
        assert_eq!(
            printed(&screen.take_effects()),
            ["● • one two three four", "    five six"]
        );
    }

    #[test]
    fn a_code_block_keeps_its_lines_and_loses_its_fences() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("Run:\n```sh\ncargo test\n\ncargo fmt\n```\nDone.\n", now);
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "● Run:",
                "    sh",
                "    cargo test",
                "    ",
                "    cargo fmt",
                "  Done."
            ]
        );
    }

    #[test]
    fn a_table_is_seen_while_it_arrives_and_printed_when_it_ends() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token(
            "Results:\n| task | runs |\n|---|--:|\n| fix-git | 3 |\n| co",
            now,
        );
        assert_eq!(printed(&screen.take_effects()), ["● Results:"]);
        let rows = shown(&screen, now);
        assert_eq!(
            rows[..3],
            ["  task    │ runs", "  ────────┼─────", "  fix-git │    3"]
        );

        // The line after the table ends it, before that line is finished.
        screen.token("bol | 12 |\nThat", now);
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "  task    │ runs",
                "  ────────┼─────",
                "  fix-git │    3",
                "  cobol   │   12",
            ]
        );
        assert_eq!(shown(&screen, now)[0], "  That");
    }

    #[test]
    fn without_colours_the_answer_keeps_its_marks() {
        let now = Instant::now();
        let mut screen = screen().with_plain_answers(true);
        screen.turn_began(None, now);
        screen.token("**bold** and `code`\n", now);
        assert_eq!(printed(&screen.take_effects()), ["● **bold** and `code`"]);
    }

    #[test]
    fn what_a_stopped_turn_still_sends_stays_hidden() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.token("Partial", now);
        screen.turn_over(Ended::Stopped, now + Duration::from_secs(1));
        assert_eq!(
            printed(&screen.take_effects()),
            ["● Partial", "", "  stopped after 1s"]
        );

        screen.token(" more", now);
        screen.tool_called(&call("c9", "bash"), now);
        assert!(screen.take_effects().is_empty());
        assert_eq!(shown(&screen, now).len(), 5, "only the box and its status");
    }

    fn brief(cost_microusd: Option<u64>) -> Brief {
        Brief {
            cost_microusd,
            at_least_microusd: None,
            recorded: Some("9edd1r".to_string()),
        }
    }

    #[test]
    fn the_line_under_a_recorded_turn_says_what_it_cost_and_names_its_record() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.key(press(KeyCode::Char('y')), start + Duration::from_secs(1));
        settle(&mut screen, start + Duration::from_millis(1500));
        screen.tool_called(&call("call_1", "bash"), start + Duration::from_secs(2));
        screen.tool_finished(
            &finished("call_1", "bash", None),
            start + Duration::from_secs(3),
        );
        screen.round_ended(14_210, 1_932);
        screen.take_effects();

        screen.recorded(brief(Some(41_300)));
        screen.turn_over(Ended::Completed, start + Duration::from_secs(38));
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "",
                "  1 tool call, 1 you approved · 38s · $0.04 · recorded …9edd1r"
            ]
        );
    }

    #[test]
    fn tokens_that_are_not_all_known_are_a_least() {
        for (sent, said) in [
            (900, "  1s · at least 900 tokens in, 80 out"),
            (0, "  1s · tokens not known"),
        ] {
            let start = Instant::now();
            let mut screen = screen();
            screen.turn_began(None, start);
            screen.round_ended(sent, if sent > 0 { 80 } else { 0 });
            screen.turn.as_mut().expect("it runs").incomplete = true;
            screen.turn_over(Ended::Completed, start + Duration::from_secs(1));
            assert_eq!(printed(&screen.take_effects()), [said]);
        }
    }

    #[test]
    fn a_turn_without_a_price_shows_its_tokens_and_no_dollars() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.round_ended(14_210, 1_932);
        screen.recorded(brief(None));
        screen.turn_over(Ended::Completed, start + Duration::from_secs(52));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  52s · 14k tokens in, 1.9k out · recorded …9edd1r"]
        );
    }

    #[test]
    fn a_refusal_is_not_counted_as_an_approval() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.key(press(KeyCode::Char('n')), start + Duration::from_secs(1));
        settle(&mut screen, start + Duration::from_millis(1500));
        screen.tool_called(&call("call_1", "bash"), start + Duration::from_secs(2));
        screen.take_effects();

        screen.recorded(brief(Some(41_300)));
        screen.turn_over(Ended::Completed, start + Duration::from_secs(5));
        let lines = printed(&screen.take_effects());
        assert_eq!(
            lines.last().map(String::as_str),
            Some("  1 tool call · 5s · $0.04 · recorded …9edd1r")
        );
    }

    #[test]
    fn what_was_answered_in_one_turn_is_not_carried_into_the_next() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.key(press(KeyCode::Char('y')), start + Duration::from_secs(1));
        settle(&mut screen, start + Duration::from_millis(1500));
        screen.turn_over(Ended::Completed, start + Duration::from_secs(2));

        screen.turn_began(None, start + Duration::from_secs(3));
        assert_eq!(screen.approved, 0);
    }

    #[test]
    fn a_failed_turn_says_why_and_then_what_it_took() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.round_ended(900, 0);
        screen.failed_because(vec![Line::plain("  ✗ the provider refused the request")]);
        screen.recorded(brief(Some(2_700)));
        screen.turn_over(Ended::Failed, start + Duration::from_secs(4));
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "  ✗ the provider refused the request",
                "",
                "  4s · $0.0027 · recorded …9edd1r"
            ]
        );

        // A turn that was not recorded says why it failed and no more.
        screen.turn_began(None, start);
        screen.failed_because(vec![Line::plain("  ✗ the provider refused the request")]);
        screen.turn_over(Ended::Failed, start + Duration::from_secs(4));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  ✗ the provider refused the request"]
        );
    }

    #[test]
    fn what_is_said_of_a_turns_setup_comes_under_what_it_took() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.recorded(brief(Some(12_000)));
        screen.noted(vec![Line::dim(
            "  setup changed since the last turn: model · was …rtbpvd, now …9xk2aa",
        )]);
        screen.turn_over(Ended::Completed, start + Duration::from_secs(1));
        assert_eq!(
            printed(&screen.take_effects()),
            [
                "  1s · $0.01 · recorded …9edd1r",
                "  setup changed since the last turn: model · was …rtbpvd, now …9xk2aa"
            ]
        );

        // It is said of that turn and not of the next.
        screen.turn_began(None, start);
        screen.recorded(brief(Some(12_000)));
        screen.turn_over(Ended::Completed, start + Duration::from_secs(1));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  1s · $0.01 · recorded …9edd1r"]
        );
    }

    #[test]
    fn the_status_row_names_the_setup_once_a_turn_has_one() {
        let now = Instant::now();
        let mut screen = wide(100);
        assert!(!status(&screen, now).contains("setup"));
        screen.set_up(Some("rtbpvd".to_string()));
        let row = status(&screen, now);
        assert!(
            row.starts_with(
                "  claude-sonnet-5-6 · setup rtbpvd · sandbox on · asks before changes "
            ),
            "{row}"
        );

        // In a narrow window it goes after the safety words and before
        // any figure.
        let row_at = |columns: usize| {
            let mut screen = wide(columns);
            screen.context(Some(room(4_100, 10_000)));
            screen.spent(Some(Spend {
                spent_microusd: 310_000,
                cap_microusd: Some(5_000_000),
                estimated: false,
                unpriced: false,
                one_provider: false,
            }));
            screen.set_up(Some("rtbpvd".to_string()));
            status(&screen, now)
        };
        let row = row_at(62);
        assert!(
            row.starts_with("  claude-sonnet-5-6 · setup rtbpvd "),
            "{row}"
        );
        assert!(!row.contains("sandbox"), "{row}");
        let row = row_at(48);
        assert!(row.starts_with("  claude-sonnet-5-6 "), "{row}");
        assert!(!row.contains("setup"), "{row}");
        assert!(row.ends_with("$0.31 of $5 · 41% context"), "{row}");
        for columns in 30..=120 {
            assert!(width(&row_at(columns)) < columns, "{columns}");
        }
    }

    #[test]
    fn a_stopped_turn_still_names_its_record() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.recorded(brief(Some(12_000)));
        screen.turn_over(Ended::Stopped, start + Duration::from_secs(1));
        assert_eq!(
            printed(&screen.take_effects()),
            ["  stopped after 1s · $0.01 · recorded …9edd1r"]
        );
    }

    fn wide(width: usize) -> Screen {
        Screen::new(
            width,
            24,
            Facts {
                session: String::new(),
                model: "claude-sonnet-5-6".to_string(),
                provider: "claude".to_string(),
                safety: "sandbox on · asks before changes".to_string(),
                safety_short: "sandbox · asks".to_string(),
                workspace: None,
                place: Place::Own,
            },
            Vec::new(),
        )
    }

    #[test]
    fn the_status_row_shows_what_was_spent_against_the_cap() {
        let now = Instant::now();
        let mut screen = wide(100);
        screen.context(Some(room(4_100, 10_000)));
        assert!(status(&screen, now).ends_with("41% context · /help"));

        screen.spent(Some(Spend {
            spent_microusd: 310_000,
            cap_microusd: Some(5_000_000),
            estimated: false,
            unpriced: false,
            one_provider: false,
        }));
        let row = status(&screen, now);
        assert!(
            row.starts_with("  claude-sonnet-5-6 · sandbox on · asks before changes "),
            "{row}"
        );
        assert!(row.ends_with("$0.31 of $5 · 41% context · /help"), "{row}");

        // No cap: what the chat has cost so far.
        screen.spent(Some(Spend {
            spent_microusd: 310_000,
            cap_microusd: None,
            estimated: false,
            unpriced: false,
            one_provider: false,
        }));
        assert!(status(&screen, now).ends_with("$0.31 · 41% context · /help"));

        // Not known, so not shown.
        screen.spent(None);
        assert!(!status(&screen, now).contains('$'));
    }

    /// Several chats run side by side, and the row says which this one is.
    #[test]
    fn the_status_row_names_the_session_first() {
        let now = Instant::now();
        let mut screen = wide(100);
        screen.facts.session = "api-2".to_string();
        let row = status(&screen, now);
        assert!(row.starts_with("  api-2 · claude-sonnet-5-6 · "), "{row}");

        screen.facts.session = "a-session-with-a-very-long-name-indeed".to_string();
        let row = status(&screen, now);
        assert!(row.contains(" · claude-sonnet-5-6 · "), "{row}");
        assert!(!row.contains("indeed"), "{row}");
        assert!(row.starts_with("  a-session-with-a-very"), "{row}");
    }

    #[test]
    fn the_status_row_names_a_plan_that_is_answering_with_its_tokens() {
        use super::super::receipt::PlanUse;

        let now = Instant::now();
        let plans = |used_tokens| {
            Plans::from([(
                "plan".to_string(),
                PlanUse {
                    used_tokens,
                    cap_tokens: Some(2_000_000),
                    shared: false,
                    whole_provider: false,
                },
            )])
        };
        let mut screen = wide(120);
        screen.context(Some(room(4_100, 10_000)));
        screen.plans(plans(412_000));

        // Another provider is answering: the plan is not this chat's.
        let row = status(&screen, now);
        assert!(!row.contains("ChatGPT"), "{row}");

        screen.provider_changed("plan".to_string());
        let row = status(&screen, now);
        assert!(
            row.ends_with("ChatGPT plan · 412k of 2.0M tokens · 41% context · /help"),
            "{row}"
        );

        // At the cap the next request is refused, so it stands out.
        assert_eq!(
            screen.idle_gauge(false),
            Line::dim("ChatGPT plan · 412k of 2.0M tokens · 41% context")
        );
        screen.plans(plans(2_000_000));
        assert_eq!(
            screen.idle_gauge(false),
            Line::of(Tone::Busy, "ChatGPT plan · 2.0M of 2.0M tokens")
                .with(Tone::Dim, " · 41% context")
        );
    }

    #[test]
    fn the_status_row_names_who_answers_for_the_chats_own_provider() {
        use crate::cli::chat_ui::screen::Latest;
        use crate::session::note::Sent;

        let now = Instant::now();
        let mut screen = wide(120);
        let gemma = AnsweredBy::new("backup", "gemma-4", Sent::Here);
        let mut latest = Latest::default();
        latest.view.stand_in = Some(Arc::new(gemma));
        screen.seen(&mut latest, now, &mut Vec::new());
        let row = status(&screen, now);
        assert!(row.starts_with("  gemma-4, for claude · "), "{row}");

        latest.view.stand_in = None;
        screen.seen(&mut latest, now, &mut Vec::new());
        let row = status(&screen, now);
        assert!(row.starts_with("  claude-sonnet-5-6 · "), "{row}");
    }

    #[test]
    fn a_narrow_status_row_keeps_the_figures_and_shortens_the_words() {
        let now = Instant::now();
        let spend = Some(Spend {
            spent_microusd: 310_000,
            cap_microusd: Some(5_000_000),
            estimated: false,
            unpriced: false,
            one_provider: false,
        });
        let row_at = |width: usize| {
            let mut screen = wide(width);
            screen.context(Some(room(4_100, 10_000)));
            screen.spent(spend);
            status(&screen, now)
        };

        // Wide enough for everything but the pointer to /help.
        let row = row_at(86);
        assert!(
            row.starts_with("  claude-sonnet-5-6 · sandbox on · asks before changes "),
            "{row}"
        );
        assert!(row.ends_with("$0.31 of $5 · 41% context"), "{row}");

        let row = row_at(80);
        assert!(
            row.starts_with("  claude-sonnet-5-6 · sandbox · asks "),
            "{row}"
        );
        assert!(row.ends_with("$0.31 of $5 · 41% context · /help"), "{row}");

        let row = row_at(64);
        assert!(
            row.starts_with("  claude-sonnet-5-6 · sandbox · asks "),
            "{row}"
        );
        assert!(row.ends_with("$0.31 of $5 · 41% context"), "{row}");

        let row = row_at(48);
        assert!(row.starts_with("  claude-sonnet-5-6 "), "{row}");
        assert!(!row.contains("sandbox"), "{row}");
        assert!(row.ends_with("$0.31 of $5 · 41% context"), "{row}");

        // Every row fits the window it is drawn in.
        for columns in 30..=120 {
            assert!(width(&row_at(columns)) < columns, "{columns}");
        }
    }

    #[test]
    fn a_question_is_answered_by_a_key_pressed_after_it_appeared() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start);
        let lines = printed(&screen.take_effects());
        assert_eq!(lines[0], "  ? bash  needs your OK");
        assert_eq!(lines[1], "      command: ls");
        assert!(shown(&screen, start)
            .iter()
            .any(|row| row.contains("Allow bash?")));
        assert!(screen.frame(start).caret.is_none());

        screen.key(press(KeyCode::Char('y')), start + Duration::from_secs(1));
        assert!(
            screen.take_effects().is_empty(),
            "not until the keyboard has stayed silent"
        );
        assert!(shown(&screen, start).iter().any(|row| row.ends_with("yes")));
        settle(&mut screen, start + Duration::from_millis(1500));
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Yes,
            words: None,
        }));
        assert_eq!(printed(&effects), ["      ✓ allowed"]);
    }

    pub(super) fn proposal(can_save: bool) -> ProposeSetting {
        ProposeSetting {
            id: ProposalId::new(),
            setting: crate::config::tool::Proposable::Temperature,
            name: "temperature",
            provider: Some("local".to_string()),
            key: Vec::new(),
            value_now: Some(toml::Value::Float(0.7)),
            value: toml::Value::Float(0.2),
            shown_now: "0.7".to_string(),
            shown: "0.2".to_string(),
            reason: "steadier answers for this task".to_string(),
            can_save,
            conversations_own: false,
            goes_to: None,
        }
    }

    /// A model's proposal is asked like a call and reads as what it is:
    /// whose idea, what changes, and three answers of its own.
    #[test]
    fn a_proposed_setting_is_asked_with_answers_of_its_own() {
        let start = Instant::now();
        let mut screen = wide(100);
        screen.turn_began(None, start);
        let question = proposal(true);
        screen.asked_setting(&question, start);
        let lines = printed(&screen.take_effects());
        assert_eq!(
            lines,
            [
                "  ? The model asks to change temperature  needs your OK",
                "      from 0.7 to 0.2",
                "      its reason: steadier answers for this task",
            ]
        );
        let row = shown(&screen, start)
            .into_iter()
            .find(|row| row.contains("Change temperature?"))
            .expect("the question's row");
        assert!(
            row.ends_with("y this chat   a save as the default   n no   tab no, and say why"),
            "{row}"
        );

        screen.key(press(KeyCode::Char('a')), start + Duration::from_secs(1));
        assert!(screen.take_effects().is_empty(), "not before the silence");
        settle(&mut screen, start + Duration::from_secs(3));
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::AnswerSetting {
            ticket: u64::MAX - 1,
            id: question.id,
            answer: Answer::Always,
            words: None,
        }));
        assert_eq!(printed(&effects), ["      ✓ yes, saved as the default"]);
        // A proposal is not a call the person approved.
        assert_eq!(screen.approved, 0);
    }

    /// A yes to a provider on another machine is a yes to that machine, so
    /// the question names it.
    #[test]
    fn a_proposal_that_sends_the_chat_to_another_machine_names_it() {
        let start = Instant::now();
        let mut screen = wide(100);
        let mut question = proposal(false);
        question.goes_to = Some(ProviderLocation::PrivateNetwork {
            host: "10.0.0.5".to_string(),
        });
        screen.asked_setting(&question, start);
        let lines = printed(&screen.take_effects());
        assert_eq!(
            lines[1..],
            [
                "      from 0.7 to 0.2",
                "      this chat goes to: 10.0.0.5, all of it, with your next message",
                "      its reason: steadier answers for this task",
            ]
        );
    }

    /// Where the change cannot be saved there is no third answer, on the
    /// row or on the keyboard.
    #[test]
    fn a_proposal_that_cannot_be_saved_has_two_answers() {
        let start = Instant::now();
        let mut screen = screen();
        let question = proposal(false);
        screen.asked_setting(&question, start);
        screen.take_effects();
        let row = shown(&screen, start)
            .into_iter()
            .find(|row| row.contains("Change temperature?"))
            .expect("the question's row");
        assert!(row.ends_with("y this chat   n no   tab say why"), "{row}");
        // A narrow terminal keeps every key and shortens the words.
        let mut narrow = wide(60);
        narrow.asked_setting(&proposal(true), start);
        let row = shown(&narrow, start)
            .into_iter()
            .find(|row| row.contains("Change temperature?"))
            .expect("the question's row");
        assert!(row.ends_with("y this chat   a save   n no"), "{row}");

        screen.key(press(KeyCode::Char('a')), start + Duration::from_secs(1));
        settle(&mut screen, start + Duration::from_secs(3));
        assert!(screen.take_effects().is_empty(), "`a` answers nothing here");

        screen.key(press(KeyCode::Char('n')), start + Duration::from_secs(4));
        settle(&mut screen, start + Duration::from_secs(5));
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::AnswerSetting {
            ticket: u64::MAX - 1,
            id: question.id,
            answer: Answer::No,
            words: None,
        }));
        assert_eq!(printed(&effects), ["      ✗ no, nothing changes"]);
    }

    /// What the person is asked by is whole on the screen, or the screen
    /// says that it is not and opens all of it.
    #[test]
    fn a_long_proposal_says_so_and_opens_whole() {
        let start = Instant::now();
        let mut screen = wide(80);
        screen.turn_began(None, start);
        let words = |count: usize| {
            let words: Vec<String> = (0..count).map(|n| format!("word{n:03}")).collect();
            words.join(" ")
        };

        // Longer than a row and short enough to read: all of it is there.
        let mut question = proposal(true);
        question.reason = words(30);
        let ticket = screen.asked_setting(&question, start);
        let lines = printed(&screen.take_effects());
        assert_eq!(lines[2], format!("      its reason: {}", words(30)));
        assert_eq!(lines.len(), 3);
        screen.withdrawn(ticket, start);
        screen.take_effects();

        let mut question = proposal(false);
        question.reason = words(200);
        let ticket = screen.asked_setting(&question, start);
        let asked = printed(&screen.take_effects()).join("\n");
        assert!(asked.contains("word000") && asked.contains("word199"));
        assert!(!asked.contains("word100") && asked.contains("characters not shown"));
        assert!(asked.contains("This is not all of it. Ctrl+O opens the whole request."));
        assert!(shown(&screen, start)
            .iter()
            .any(|row| row.contains("Answer y or n; Ctrl+O opens the whole request")));

        let at = |seconds| start + Duration::from_secs(seconds);
        screen.key(control('o'), at(2));
        let mut read = cover(&mut screen);
        assert!(read[0].contains("temperature") && read[0].ends_with("the whole request"));
        for _ in 0..4 {
            screen.key(press(KeyCode::Char(' ')), at(3));
            read.extend(cover(&mut screen));
        }
        let read = read.join("\n");
        assert!((0..200).all(|n| read.contains(&format!("word{n:03}"))));

        // No key over the proposal answers it.
        screen.key(press(KeyCode::Char('y')), at(4));
        screen.key(press(KeyCode::Esc), at(5));
        settle(&mut screen, at(6));
        assert!(screen.take_effects().is_empty() && screen.is_asking());
        screen.key(press(KeyCode::Char('n')), at(7));
        settle(&mut screen, at(8));
        assert!(screen.take_effects().contains(&Effect::AnswerSetting {
            ticket,
            id: question.id,
            answer: Answer::No,
            words: None,
        }));
        assert!(screen.kept.is_empty());
    }

    #[test]
    fn keys_from_before_the_question_do_not_answer_it() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start + Duration::from_millis(10));
        screen.take_effects();
        // Read from the terminal before the question was up.
        screen.key(press(KeyCode::Char('a')), start);
        // A burst right behind it, as a paste without brackets arrives.
        for step in 1..40 {
            screen.key(
                press(KeyCode::Char('a')),
                start + Duration::from_millis(10 + step * 5),
            );
        }
        assert!(screen.take_effects().is_empty());

        screen.key(
            press(KeyCode::Char('n')),
            start + Duration::from_millis(600),
        );
        settle(&mut screen, start + Duration::from_millis(1100));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::No,
            words: None,
        }));
    }

    #[test]
    fn keys_that_arrive_together_do_not_answer_even_after_a_silence() {
        // The end of a paste can sit unread in the terminal until the next
        // key arrives, and then comes in with it, long after the question.
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let late = start + Duration::from_secs(5);
        let mut together: Vec<(Event, Instant)> = (0..90)
            .map(|_| (Event::Key(press(KeyCode::Char('a'))), late))
            .collect();
        together.push((Event::Key(press(KeyCode::Char('n'))), late));
        screen.input(&together);
        assert!(screen.take_effects().is_empty());

        // The person sees nothing happened and presses the key again.
        screen.input(&[(
            Event::Key(press(KeyCode::Char('n'))),
            late + Duration::from_secs(2),
        )]);
        settle(&mut screen, late + Duration::from_secs(3));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::No,
            words: None,
        }));
    }

    #[test]
    fn a_message_begun_while_a_question_is_up_does_not_answer_it() {
        // The question has been up a while. They start typing "also run"
        // without having seen it.
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let began = start + Duration::from_secs(5);
        for (index, c) in "also run".chars().enumerate() {
            let at = began + Duration::from_millis(180 * index as u64);
            screen.key(press(KeyCode::Char(c)), at);
            screen.tick(at + Duration::from_millis(100));
        }
        settle(&mut screen, began + Duration::from_secs(10));
        assert!(
            screen.take_effects().is_empty(),
            "the first letter of \"also\" did not approve the tool"
        );

        // They look up, stop, and answer.
        screen.key(press(KeyCode::Char('n')), began + Duration::from_secs(12));
        settle(&mut screen, began + Duration::from_secs(13));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::No,
            words: None,
        }));
    }

    fn asked_with_a_draft(draft: &str, start: Instant) -> Screen {
        let mut screen = screen();
        screen.turn_began(None, start);
        type_text(&mut screen, draft, start);
        screen.tool_called(&call("call_1", "bash"), start);
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        screen
    }

    #[test]
    fn tab_says_no_with_the_words_written_and_gives_the_message_back() {
        let start = Instant::now();
        let mut screen = asked_with_a_draft("/he", start);
        let later = start + Duration::from_secs(5);
        assert!(shown(&screen, later)
            .iter()
            .any(|row| row.ends_with("n no   tab say why")));
        screen.resized(100, 24);
        assert!(shown(&screen, later)
            .iter()
            .any(|row| row.ends_with("n no   tab no, and say why")));

        screen.key(press(KeyCode::Tab), later);
        let rows = shown(&screen, later);
        assert!(rows
            .iter()
            .any(|row| row.contains("What should the model do instead?")));
        assert!(rows.iter().any(|row| row.contains("✗ Not bash")));
        assert!(status(&screen, later).contains("esc goes back"));
        assert!(!rows.iter().any(|row| row.contains("/help")), "{rows:?}");
        assert!(screen.frame(later).caret.is_some());

        // Neither a command, nor an answer: every key is text here.
        type_text(&mut screen, "!yan use ", later);
        screen.pasted("spaces\n", later);
        settle(&mut screen, later + Duration::from_secs(3));
        assert!(screen.take_effects().is_empty());
        screen.key(press(KeyCode::Enter), later + Duration::from_secs(4));

        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::No,
            words: Some("!yan use spaces".to_string()),
        }));
        assert_eq!(printed(&effects), ["      ✗ you said no: !yan use spaces"]);
        assert_eq!(screen.composer.text(), "/he");

        // The call's own line says who refused it and nothing meant for
        // the model.
        let mut result = finished("call_1", "bash", None);
        result.success = false;
        result.summary = "the person declined this 'bash' call and said: …".to_string();
        result.refused = Some(Refused::Declined {
            words: Some("!yan use spaces".to_string()),
        });
        screen.tool_finished(&result, later + Duration::from_secs(4));
        let said = printed(&screen.take_effects());
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].starts_with("  ✗ bash  cargo test"), "{said:?}");
        assert!(said[0].contains("you said no"), "{said:?}");
    }

    #[test]
    fn escape_goes_back_to_the_question_and_keeps_what_was_written() {
        let start = Instant::now();
        let mut screen = asked_with_a_draft("mine", start);
        let later = start + Duration::from_secs(5);
        screen.key(press(KeyCode::Tab), later);
        type_text(&mut screen, "use sp", later);
        screen.key(press(KeyCode::Esc), later);
        assert!(screen.is_asking());
        assert_eq!(screen.composer.text(), "mine");
        assert!(screen.take_effects().is_empty());

        // The words are there the next time, and with none it is a plain no.
        let later = later + Duration::from_secs(5);
        screen.key(press(KeyCode::Tab), later);
        assert_eq!(screen.composer.text(), "use sp");
        screen.key(control('u'), later);
        screen.key(press(KeyCode::Enter), later);
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::No,
            words: None,
        }));
        assert_eq!(printed(&effects), ["      ✗ not allowed"]);
        assert_eq!(screen.composer.text(), "mine");
    }

    #[test]
    fn words_for_a_call_that_went_away_stay_in_an_empty_box() {
        let start = Instant::now();
        let later = start + Duration::from_secs(5);
        for (draft, left) in [("", "use spaces"), ("mine", "mine")] {
            let mut screen = asked_with_a_draft(draft, start);
            screen.key(press(KeyCode::Tab), later);
            type_text(&mut screen, "use spaces", later);
            // What goes with a no is not the message they had begun.
            assert_eq!(screen.unsent().text, draft);
            screen.withdrawn(7, later);
            assert!(!screen.is_asking());
            assert_eq!(screen.composer.text(), left);
        }
    }

    #[test]
    fn a_quick_tab_has_no_words() {
        let start = Instant::now();
        let mut screen = asked_with_a_draft("", start);
        // Pressed for something else, as the question came up.
        screen.key(press(KeyCode::Tab), start + Duration::from_millis(20));
        assert!(!screen.is_saying());
    }

    /// The words go into the turn as the person's message, which prints
    /// them. The answer's own line leaves them out.
    #[test]
    fn a_no_to_a_proposed_setting_takes_words_too() {
        let start = Instant::now();
        let mut screen = super::tests::screen();
        let question = proposal(true);
        let ticket = screen.asked_setting(&question, start);
        screen.take_effects();
        let later = start + Duration::from_secs(5);
        screen.key(press(KeyCode::Tab), later);
        let rows = shown(&screen, later);
        assert!(rows.iter().any(|row| row.contains("✗ Not temperature")));
        assert!(rows
            .iter()
            .any(|row| row.contains("What should the model do instead?")));

        type_text(&mut screen, "0.3 is enough", later);
        screen.key(press(KeyCode::Enter), later);
        let effects = screen.take_effects();
        assert!(effects.contains(&Effect::AnswerSetting {
            ticket,
            id: question.id,
            answer: Answer::No,
            words: Some("0.3 is enough".to_string()),
        }));
        assert_eq!(printed(&effects), ["      ✗ no, nothing changes"]);
        assert!(!screen.is_asking() && screen.composer.is_empty());
    }

    #[test]
    fn a_call_that_is_asked_about_every_time_has_no_always() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        let question = AskedCall {
            each_time: true,
            ..call_to_ask(7, "bash")
        };
        screen.asked(&question, now);
        let row = shown(&screen, now)
            .into_iter()
            .find(|row| row.contains("Allow bash?"))
            .expect("the question's row");
        assert!(row.contains("y yes   n no"), "{row}");
        assert!(!row.contains("always"), "{row}");

        // The key for it is no answer.
        screen.take_effects();
        screen.key(press(KeyCode::Char('a')), now + Duration::from_secs(1));
        settle(&mut screen, now + Duration::from_secs(9));
        assert!(screen.take_effects().is_empty());
        screen.key(press(KeyCode::Char('y')), now + Duration::from_secs(10));
        settle(&mut screen, now + Duration::from_secs(19));
        let answered = |effect: &Effect| matches!(effect, Effect::Answer { ticket: 7, .. });
        assert!(screen.take_effects().iter().any(answered));
    }

    #[test]
    fn always_takes_longer_to_count_than_yes_or_no() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let pressed = start + Duration::from_secs(2);
        screen.key(press(KeyCode::Char('a')), pressed);
        for _ in 0..SETTLE_TICKS + 1 {
            screen.tick(pressed);
        }
        assert!(screen.take_effects().is_empty(), "long enough for a yes");
        for _ in 0..SETTLE_ALWAYS_TICKS {
            screen.tick(pressed);
        }
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Always,
            words: None,
        }));
    }

    #[test]
    fn keys_that_never_stop_never_answer() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        // A held key, or a burst the screen is slow to get through.
        for step in 1..200 {
            screen.key(
                press(KeyCode::Char('a')),
                start + Duration::from_millis(step * 50),
            );
        }
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn someone_typing_a_message_does_not_approve_a_tool_by_accident() {
        let start = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, start);
        type_text(&mut screen, "also check ", start);
        screen.asked(&call_to_ask(7, "bash"), start + Duration::from_millis(100));
        screen.take_effects();
        // They keep typing "any" at an ordinary pace.
        for (index, c) in "any".chars().enumerate() {
            let at = start + Duration::from_millis(300 + 250 * index as u64);
            screen.key(press(KeyCode::Char(c)), at);
        }
        assert!(
            screen.take_effects().is_empty(),
            "no key of the word answered"
        );

        // They stop, read the question, and answer it.
        screen.key(press(KeyCode::Char('y')), start + Duration::from_secs(3));
        settle(&mut screen, start + Duration::from_secs(4));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Yes,
            words: None,
        }));
        assert!(
            shown(&screen, start)
                .iter()
                .any(|row| row == "› also check "),
            "what they were writing is still in the box"
        );
    }

    #[test]
    fn a_paste_never_answers_a_question() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        screen.pasted("a", start + Duration::from_secs(5));
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn an_abandoned_call_takes_its_question_down() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        screen.withdrawn(7, start);
        assert_eq!(
            screen.take_effects(),
            [Effect::Answer {
                ticket: 7,
                answer: Answer::No,
                words: None,
            }]
        );
        assert!(screen.frame(start).caret.is_some());
        screen.withdrawn(7, start);
        assert!(screen.take_effects().is_empty(), "only answered once");
    }

    #[test]
    fn a_key_meant_for_a_question_that_left_does_not_answer_the_next_one() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.asked(&call_to_ask(8, "write_file"), start);
        screen.take_effects();

        // The first question goes just as they press y for it.
        let gone = start + Duration::from_secs(5);
        screen.withdrawn(7, gone);
        screen.take_effects();
        screen.key(press(KeyCode::Char('y')), gone + Duration::from_millis(300));
        settle(&mut screen, gone + Duration::from_secs(3));
        assert!(
            screen.take_effects().is_empty(),
            "the y was for the question that left"
        );

        // Once they have had time to read the new one, a key answers it.
        screen.key(press(KeyCode::Char('y')), gone + Duration::from_secs(4));
        settle(&mut screen, gone + Duration::from_secs(5));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 8,
            answer: Answer::Yes,
            words: None,
        }));
    }

    #[test]
    fn a_choice_made_for_a_question_that_left_is_dropped() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.asked(&call_to_ask(8, "write_file"), start);
        screen.take_effects();
        let pressed = start + Duration::from_secs(5);
        screen.key(press(KeyCode::Char('a')), pressed);
        screen.withdrawn(7, pressed);
        screen.take_effects();
        settle(&mut screen, pressed + Duration::from_secs(3));
        assert!(screen.take_effects().is_empty());
        assert!(screen.is_asking());
    }

    #[test]
    fn enter_after_a_choice_confirms_it_at_once() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let pressed = start + Duration::from_secs(2);
        screen.key(press(KeyCode::Char('y')), pressed);
        assert!(screen.take_effects().is_empty(), "not before the pause");
        screen.key(press(KeyCode::Enter), pressed + Duration::from_millis(120));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Yes,
            words: None,
        }));
        assert!(!screen.is_asking());
    }

    #[test]
    fn enter_alone_answers_nothing() {
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        screen.key(press(KeyCode::Enter), start + Duration::from_secs(2));
        settle(&mut screen, start + Duration::from_secs(4));
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn enter_that_arrives_with_other_keys_does_not_confirm() {
        // A choice is waiting out its pause when pasted text arrives on a
        // terminal that does not mark pastes: its line break is not a person
        // confirming.
        let start = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let pressed = start + Duration::from_secs(2);
        screen.key(press(KeyCode::Char('a')), pressed);
        let pasted = pressed + Duration::from_millis(200);
        screen.input(&[
            (Event::Key(press(KeyCode::Enter)), pasted),
            (Event::Key(press(KeyCode::Char('r'))), pasted),
            (Event::Key(press(KeyCode::Char('m'))), pasted),
        ]);
        settle(&mut screen, pasted + Duration::from_secs(3));
        assert!(screen.take_effects().is_empty());
        assert!(screen.is_asking());
    }

    #[test]
    fn the_status_row_says_what_esc_does_while_a_question_is_up() {
        let start = Instant::now();
        let mut screen = Screen::new(
            100,
            24,
            Facts {
                session: String::new(),
                model: "qwen3".to_string(),
                provider: "local".to_string(),
                safety: "sandbox on".to_string(),
                safety_short: "sandbox".to_string(),
                workspace: None,
                place: Place::Own,
            },
            Vec::new(),
        );
        screen.turn_began(None, start);
        assert!(status(&screen, start).contains("esc to stop"));
        assert!(status(&screen, start).contains("enter queues"));

        screen.asked(&call_to_ask(7, "bash"), start);
        let row = status(&screen, start + Duration::from_secs(3));
        assert!(row.contains("Waiting for your answer"), "{row}");
        assert!(row.contains("esc says no"), "{row}");
        assert!(!row.contains("esc to stop"), "{row}");
        assert!(!row.contains("enter queues"), "{row}");
    }

    #[test]
    fn tab_completes_a_command_and_the_matches_are_listed() {
        let now = Instant::now();
        let mut screen = screen();
        type_text(&mut screen, "/h", now);
        let rows = shown(&screen, now);
        assert!(rows.iter().any(|row| row.contains("/help")));
        assert!(rows.iter().any(|row| row.contains("/history")));

        type_text(&mut screen, "i", now);
        screen.key(press(KeyCode::Tab), now);
        assert!(shown(&screen, now).iter().any(|row| row == "› /history"));
    }

    /// A skill called like a command is listed below it, and Tab takes the
    /// command.
    #[test]
    fn tab_takes_the_command_before_a_skill_of_the_same_name() {
        let now = Instant::now();
        let mut screen = screen();
        screen.knows_skills(super::super::skills::tests::skills(&[
            ("clear", ""),
            ("notes", ""),
        ]));
        type_text(&mut screen, "/cl", now);
        let rows = shown(&screen, now);
        let at = |name: &str| rows.iter().position(|row| row.trim().starts_with(name));
        assert!(at("/clear").expect("the command") < at("/skill:clear").expect("the skill"));

        for (typed, taken) in [
            ("/cl", "› /clear"),
            ("/CL", "› /clear"),
            ("/NO", "› /notes"),
        ] {
            screen.composer.set(typed);
            screen.key(press(KeyCode::Tab), now);
            assert!(
                shown(&screen, now).iter().any(|row| row == taken),
                "{typed}"
            );
        }
    }

    #[test]
    fn a_look_for_skills_is_asked_for_once_as_a_name_is_begun() {
        let now = Instant::now();
        let mut screen = screen();
        let mut asks = |typed: &str| {
            screen.composer.set("");
            assert!(screen.looks_for_skills().is_none());
            type_text(&mut screen, typed, now);
            let asks = screen.looks_for_skills().is_some();
            assert!(screen.looks_for_skills().is_none(), "{typed}");
            asks
        };
        assert!(asks("/") && asks("/no") && !asks("see /") && !asks("no"));
    }

    #[test]
    fn a_command_result_is_set_apart_from_what_came_before() {
        let mut screen = screen();
        screen.show_message("/help");
        screen.say(vec![Line::plain("Commands:")]);
        assert_eq!(
            printed(&screen.take_effects()),
            ["› /help", "", "Commands:"]
        );
    }
    // ---------------------------------------------------------------------
    // A command's whole output
    // ---------------------------------------------------------------------

    fn long_output(lines: usize) -> serde_json::Value {
        let printed: String = (1..=lines).map(|n| format!("row {n}\n")).collect();
        serde_json::json!({ "exit_code": 0, "stdout": printed, "stderr": "" })
    }

    /// A screen on which a command has printed `lines` lines.
    fn after_a_command(lines: usize, now: Instant) -> Screen {
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.tool_called(&call("c1", "bash"), now);
        screen.tool_finished(&finished("c1", "bash", Some(long_output(lines))), now);
        screen.turn_over(Ended::Completed, now);
        screen
    }

    fn cover(screen: &mut Screen) -> Vec<String> {
        screen
            .cover()
            .expect("an output is open")
            .iter()
            .map(|row| row.text().trim_end().to_string())
            .collect()
    }

    #[test]
    fn the_row_that_stands_for_rows_left_out_names_the_key_that_shows_them() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        let lines = printed(&screen.take_effects());
        assert!(
            lines.contains(&"      … 26 more lines · ctrl+o shows all".to_string()),
            "{lines:?}"
        );
        // A call with nothing to say at the end of its line is not padded
        // out to where that would have gone.
        assert!(
            lines.contains(&"  ✓ bash  cargo test".to_string()),
            "{lines:?}"
        );
    }

    #[test]
    fn control_o_opens_the_whole_output_and_closes_it_again() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        assert!(screen.cover().is_none());
        screen.key(control('o'), now);
        let rows = cover(&mut screen);
        assert_eq!(rows.len(), screen.height());
        assert_eq!(rows[0], "  ✓ bash  cargo test");
        assert_eq!(rows[1], "  row 1");
        assert!(rows.last().is_some_and(|row| row.contains("esc close")));

        screen.key(press(KeyCode::Char('G')), now);
        let rows = cover(&mut screen);
        assert_eq!(rows[rows.len() - 2], "  row 30");

        screen.key(control('o'), now);
        assert!(screen.cover().is_none());
        screen.key(control('o'), now);
        screen.key(press(KeyCode::Esc), now);
        assert!(screen.cover().is_none());
        // Opening and closing printed nothing and asked nothing of the loop.
        screen.take_effects();
        screen.key(control('o'), now);
        screen.key(press(KeyCode::Char('q')), now);
        assert!(screen.take_effects().is_empty());
    }

    #[test]
    fn keys_pressed_over_an_open_output_are_not_typed_or_sent() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        screen.take_effects();
        screen.key(control('o'), now);
        type_text(&mut screen, "jjk", now);
        screen.key(press(KeyCode::Enter), now);
        screen.pasted("rm -rf /", now);
        assert!(screen.take_effects().is_empty());
        screen.key(press(KeyCode::Esc), now);
        // Esc closed the view. It did not stop anything, and nothing was
        // typed into the box meanwhile.
        assert!(screen.take_effects().is_empty());
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.contains("Message the model")));
    }

    #[test]
    fn p_adds_the_whole_output_to_the_chats_own_lines() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        screen.take_effects();
        screen.key(control('o'), now);
        screen.key(press(KeyCode::Char('p')), now);
        assert!(screen.cover().is_none());
        let lines = printed(&screen.take_effects());
        let from = lines
            .iter()
            .position(|line| line == "  ✓ bash  cargo test")
            .expect("the call's line");
        assert_eq!(lines[from + 1], "      row 1");
        assert_eq!(lines[from + 30], "      row 30");
        assert_eq!(lines.len(), from + 31);
    }

    #[test]
    fn with_nothing_to_open_control_o_says_what_it_is_for() {
        let now = Instant::now();
        let mut screen = screen();
        screen.key(control('o'), now);
        assert!(screen.cover().is_none());
        assert!(shown(&screen, now)
            .iter()
            .any(|row| row.contains("Ctrl+O shows the whole output")));
        // A command whose output was shown whole leaves nothing to open.
        let mut screen = after_a_command(3, now);
        screen.key(control('o'), now);
        assert!(screen.cover().is_none());
    }

    #[test]
    fn after_only_ones_own_commands_control_o_says_they_are_shown_in_full() {
        let now = Instant::now();
        let mut screen = screen();
        screen.command_began("make", now);
        screen.command_ended(&Ending::Exited(Some(0)), Shared::default(), now);
        screen.key(control('o'), now);
        assert!(screen.cover().is_none());
        let rows = shown(&screen, now);
        assert!(
            rows.iter()
                .any(|row| row.contains("Nothing to open: your own commands are already shown")),
            "{rows:?}"
        );

        // Once the model's command has left something to open, it opens.
        let mut screen = after_a_command(30, now);
        screen.command_began("make", now);
        screen.command_ended(&Ending::Exited(Some(0)), Shared::default(), now);
        screen.key(control('o'), now);
        assert!(screen.cover().is_some());
    }

    #[test]
    fn a_question_is_never_asked_behind_an_open_output() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        screen.key(control('o'), now);
        assert!(screen.cover().is_some());
        screen.turn_began(None, now);
        screen.asked(&call_to_ask(7, "bash"), now + Duration::from_secs(5));
        assert!(screen.cover().is_none());
        assert!(screen.is_asking());
    }

    /// A command that the question has to shorten.
    fn long_command(ticket: u64) -> AskedCall {
        let words: Vec<String> = (0..600).map(|n| format!("word{n:03}")).collect();
        AskedCall {
            arguments: serde_json::json!({ "command": words.join(" ") }).into(),
            ..call_to_ask(ticket, "bash")
        }
    }

    fn file_question(lines: usize) -> FileQuestion {
        let all: Vec<String> = (0..lines).map(|n| format!("rule {n}")).collect();
        let text: Vec<String> = all.iter().take(20).cloned().collect();
        FileQuestion {
            called: "AGENTS.md".to_string(),
            kind: agents_md::Kind::Instructions,
            why: "from this project has instructions for the model",
            places: vec!["/work/AGENTS.md".to_string()],
            whole: (text != all).then_some(all),
            text,
            answered: false,
        }
    }

    #[test]
    fn a_projects_file_is_shown_and_used_left_out_or_left_for_later() {
        for (key, said, line) in [
            (press(KeyCode::Char('y')), Said::Use, "used in chats here"),
            (press(KeyCode::Char('n')), Said::LeaveOut, "left out, until"),
            (press(KeyCode::Esc), Said::Later, "left out of this chat"),
            (control('c'), Said::Later, "left out of this chat"),
        ] {
            let start = Instant::now();
            let at = |seconds| start + Duration::from_secs(seconds);
            let mut screen = screen();
            screen.asked_file(9, &file_question(3), start);
            let asked = printed(&screen.take_effects()).join("\n");
            assert!(asked.contains("/work/AGENTS.md") && asked.contains("│ rule 2"));
            assert!(!asked.contains("Ctrl+O"), "{asked}");
            let rows = shown(&screen, start);
            assert!(rows.iter().any(|row| row.contains("Use AGENTS.md?")));

            // "Always" is not an answer to it.
            screen.key(press(KeyCode::Char('a')), at(2));
            settle(&mut screen, at(3));
            assert!(screen.is_asking());

            screen.key(key, at(5));
            settle(&mut screen, at(6));
            let effects = screen.take_effects();
            assert!(effects.contains(&Effect::SaidOfFile { ticket: 9, said }));
            assert!(printed(&effects).join("\n").contains(line));
            // It is no call, and the turn's receipt does not count it.
            assert!(!screen.is_asking() && screen.approved == 0);
        }
    }

    #[test]
    fn a_long_file_opens_whole_and_is_answered_after() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut screen = screen();
        screen.asked_file(9, &file_question(40), start);
        let asked = printed(&screen.take_effects()).join("\n");
        assert!(asked.contains(agents_md::SHORTENED) && !asked.contains("rule 39"));

        screen.key(control('o'), at(2));
        screen.key(press(KeyCode::End), at(3));
        let read = cover(&mut screen);
        assert!(read[0].ends_with("the whole file"), "{read:?}");
        assert!(read.join("\n").contains("rule 39"));
        screen.key(press(KeyCode::Char('y')), at(4));
        screen.key(press(KeyCode::Esc), at(5));
        settle(&mut screen, at(6));
        assert!(screen.is_asking(), "a key over the file is no answer");

        screen.key(press(KeyCode::Char('y')), at(8));
        settle(&mut screen, at(9));
        assert!(screen.take_effects().contains(&Effect::SaidOfFile {
            ticket: 9,
            said: Said::Use
        }));
        assert!(screen.kept.is_empty());
    }

    #[test]
    fn a_shortened_question_opens_the_whole_call_and_is_answered_after() {
        let start = Instant::now();
        let mut screen = after_a_command(30, start);
        screen.turn_began(None, start);
        screen.asked(&long_command(7), start);
        let asked = printed(&screen.take_effects()).join("\n");
        assert!(asked.contains("word000") && asked.contains("word599"));
        assert!(!asked.contains("word300"), "{asked}");
        assert!(asked.contains("This is not all of it. Ctrl+O opens the whole call."));
        assert!(shown(&screen, start)
            .iter()
            .any(|row| row.contains("Ctrl+O opens the whole call")));

        // The call opens, not the output of the command before it.
        let at = |seconds| start + Duration::from_secs(seconds);
        screen.key(control('o'), at(2));
        let mut read = cover(&mut screen);
        assert!(read[0].contains("bash") && read[0].ends_with("the whole call"));
        for _ in 0..40 {
            screen.key(press(KeyCode::Char(' ')), at(3));
            read.extend(cover(&mut screen));
        }
        let read = read.join("\n");
        for n in 0..600 {
            assert!(read.contains(&format!("word{n:03}")), "word{n:03}");
        }

        // An answer pressed over the call is not one.
        for (key, second) in [('y', 4), ('a', 5), ('n', 6)] {
            screen.key(press(KeyCode::Char(key)), at(second));
        }
        screen.key(press(KeyCode::Esc), at(7));
        settle(&mut screen, at(8));
        assert!(screen.take_effects().is_empty());
        assert!(screen.is_asking() && screen.cover().is_none());

        screen.key(press(KeyCode::Char('y')), at(9));
        settle(&mut screen, at(10));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Yes,
            words: None,
        }));
        // With the question gone, the key opens the last output again.
        screen.key(control('o'), at(11));
        assert!(!cover(&mut screen)[0].ends_with("the whole call"));
    }

    #[test]
    fn a_call_that_is_abandoned_closes_the_view_of_it_and_no_other() {
        let now = Instant::now();
        let mut screen = after_a_command(30, now);
        screen.asked(&long_command(7), now);
        screen.key(control('o'), now);
        screen.withdrawn(7, now);
        assert!(screen.cover().is_none());
        assert!(!screen.is_asking());

        screen.asked(&long_command(8), now);
        screen.key(control('o'), now);
        screen.key(press(KeyCode::Left), now);
        let before = cover(&mut screen);
        screen.withdrawn(8, now);
        let after = cover(&mut screen);
        assert_eq!(before[1..after.len() - 1], after[1..after.len() - 1]);
    }

    #[test]
    fn a_call_being_asked_about_is_kept_while_outputs_come_and_go() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        screen.asked(&long_command(7), now);
        for n in 0..2 * KEPT_OUTPUTS {
            let id = format!("c{n}");
            screen.tool_called(&call(&id, "bash"), now);
            screen.tool_finished(&finished(&id, "bash", Some(long_output(10))), now);
        }
        assert_eq!(screen.kept.len(), KEPT_OUTPUTS);
        screen.key(control('o'), now);
        assert!(cover(&mut screen)[0].ends_with("the whole call"));
    }

    #[test]
    fn a_call_shown_whole_says_nothing_of_opening_it() {
        let now = Instant::now();
        let mut screen = screen();
        screen.asked(&call_to_ask(7, "bash"), now);
        assert!(!printed(&screen.take_effects())
            .join("\n")
            .contains("Ctrl+O"));
        assert!(screen.kept.is_empty());
    }

    #[test]
    fn the_newest_output_opens_first_and_the_arrows_turn_to_the_others() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        for (id, lines) in [("c1", 10), ("c2", 20)] {
            screen.tool_called(&call(id, "bash"), now);
            screen.tool_finished(&finished(id, "bash", Some(long_output(lines))), now);
        }
        screen.key(control('o'), now);
        let rows = cover(&mut screen);
        assert!(rows[0].ends_with("output 2 of 2"), "{rows:?}");
        assert!(
            rows.last().is_some_and(|row| row.ends_with("of 20")),
            "{rows:?}"
        );
        screen.key(press(KeyCode::Left), now);
        let rows = cover(&mut screen);
        assert!(rows[0].ends_with("output 1 of 2"), "{rows:?}");
        assert!(
            rows.last().is_some_and(|row| row.ends_with("of 10")),
            "{rows:?}"
        );
    }

    #[test]
    fn only_so_many_outputs_are_kept_and_an_open_one_stays_the_same_one() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        let run = |screen: &mut Screen, n: usize| {
            let id = format!("c{n}");
            screen.tool_called(&call(&id, "bash"), now);
            screen.tool_finished(&finished(&id, "bash", Some(long_output(10 + n))), now);
        };
        for n in 0..KEPT_OUTPUTS {
            run(&mut screen, n);
        }
        screen.key(control('o'), now);
        screen.key(press(KeyCode::Left), now);
        let open = cover(&mut screen);
        assert!(open[0].ends_with(&format!("output {} of {KEPT_OUTPUTS}", KEPT_OUTPUTS - 1)));
        // One more finishes under the cover: the oldest goes, and the one
        // being read is still the one being read.
        run(&mut screen, KEPT_OUTPUTS);
        let after = cover(&mut screen);
        assert!(after[0].ends_with(&format!("output {} of {KEPT_OUTPUTS}", KEPT_OUTPUTS - 2)));
        assert_eq!(
            open.last().map(|row| row.rsplit("of ").next()),
            after.last().map(|row| row.rsplit("of ").next())
        );
    }
    #[test]
    fn opening_an_output_right_behind_an_answer_takes_the_answer_back() {
        let start = Instant::now();
        let mut screen = after_a_command(30, start);
        screen.turn_began(None, start);
        screen.asked(&call_to_ask(7, "bash"), start);
        screen.take_effects();
        let pressed = start + Duration::from_secs(2);
        screen.key(press(KeyCode::Char('y')), pressed);
        // Within the pause in which any other key would cancel the "y".
        screen.key(control('o'), pressed + Duration::from_millis(120));
        assert!(screen.cover().is_some());
        settle(&mut screen, pressed + Duration::from_secs(1));
        screen.key(press(KeyCode::Esc), pressed + Duration::from_secs(3));
        settle(&mut screen, pressed + Duration::from_secs(4));
        assert!(
            screen.take_effects().is_empty(),
            "neither the y nor the esc that closed the view answered"
        );
        assert!(screen.is_asking());

        // They read the output, come back, and answer.
        screen.key(press(KeyCode::Char('y')), pressed + Duration::from_secs(8));
        settle(&mut screen, pressed + Duration::from_secs(9));
        assert!(screen.take_effects().contains(&Effect::Answer {
            ticket: 7,
            answer: Answer::Yes,
            words: None,
        }));
    }

    #[test]
    fn the_kept_outputs_have_a_size_between_them_and_the_newest_always_stays() {
        let now = Instant::now();
        let mut screen = screen();
        screen.turn_began(None, now);
        // Each a little over a third of what may be kept.
        let line = "x".repeat(1_000);
        let big: String = (0..KEPT_BYTES / 3 / 1_000 + 20)
            .map(|_| format!("{line}\n"))
            .collect();
        let run = |screen: &mut Screen, id: &str, printed: &str| {
            screen.tool_called(&call(id, "bash"), now);
            let output = serde_json::json!({ "exit_code": 0, "stdout": printed, "stderr": "" });
            screen.tool_finished(&finished(id, "bash", Some(output)), now);
        };
        run(&mut screen, "c1", &big);
        run(&mut screen, "c2", &big);
        assert_eq!(screen.kept.len(), 2);
        run(&mut screen, "c3", &big);
        assert_eq!(screen.kept.len(), 2, "the oldest went to make room");
        // One output larger than the whole allowance is still kept: it is
        // the one the person is most likely to open.
        run(&mut screen, "c4", &big.repeat(4));
        assert_eq!(screen.kept.len(), 1);
        screen.key(control('o'), now);
        assert!(screen.cover().is_some());
    }
}
