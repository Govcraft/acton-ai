//! What an application keeps with each saved turn besides its messages.
//!
//! The session store keeps one text of the application's own with every
//! turn, a [`TurnNote`], and reads none of it. This module is a format for
//! that text: what the person saw of the turn and the messages do not hold.
//! That is how the turn ended, the tools it called and what came of each,
//! who let them run, what it took, and where it was answered from.
//!
//! Every application that writes this format can show a chat another one
//! saved. A [`Note`] is data: how it looks and what it says in words is up
//! to whoever draws it.
//!
//! ```rust,ignore
//! // When a turn is saved. Cleaning comes before cutting.
//! let note = note.cleaned(&|text| secrets.taken_out_of(text)).clipped();
//! let turn = SessionTurn::new(name, conversation, asked, answered);
//! let turn = match note.for_turn(turn_id, question) {
//!     Some(note) => turn.with_note(note),
//!     None => turn,
//! };
//!
//! // When a chat is opened again.
//! let notes = stored.iter().filter_map(note::read);
//! for (question, tries) in by_question(notes, note::questions(&said)).iter().enumerate() {
//!     window.show(question, tries);
//! }
//! ```
//!
//! # The format
//!
//! [`Note::for_turn`] writes it and [`read`] reads it. A later version has
//! to read what this one wrote, and this one has to open a chat a later one
//! wrote in, so:
//!
//! - A note says whose it is and which version of the format it is in
//!   (`app`, `v`). One that is somebody else's, or is in a version this
//!   library does not know, is skipped: [`read`] gives `None`, and the turn
//!   is drawn from its messages alone.
//! - A field this version does not know is ignored, and a field that is
//!   left out is absent. A word this version does not know for how a turn
//!   ended, or for who let a call run, reads as "not answered", and one
//!   for a place reads as "not known".
//! - Adding a field keeps the version. The version goes up only when an
//!   older reader would show something wrong from the note.
//!
//! Notes are written as [`APP`]. The desktop app wrote the same format
//! under its own name before it moved here, and those are read too.
//!
//! A note also says which question of the chat it belongs to (`turn`),
//! counted from 0 over the questions the store holds. The messages the
//! store gives back carry no name of their turn, and a turn saved by an
//! application that writes no notes has none, so the order of the notes
//! alone cannot say which turn each is about.

mod agents;
mod bill;
mod new_place;
mod sources;

pub use agents::{Agents, Share};
pub use bill::{Bill, Cost, Dollars, TokenCap};
pub use new_place::{new_place, NewPlace};
pub use sources::TurnSources;

use crate::memory::{note as said_note, TurnNote, COMPACTION_NOTICE, MAX_TURN_NOTE_BYTES};
use crate::messages::{Message, MessageRole, ToolCall};
use crate::policy::Refused;
use crate::prompt::{STOPPED_CALL_RESULT, UNDECIDED_CALL_RESULT};
use crate::providers::{ProviderInfo, ProviderLocation};
use crate::secrets::clean_value;
use crate::types::TurnId;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

/// Whose notes these are, as they are written.
pub const APP: &str = "acton-ai";

/// The name the desktop app wrote the same format under.
const APP_BEFORE: &str = "acton-ai-desktop";

/// The version of the format that is written, and the newest that is read.
pub const VERSION: u64 = 1;

/// The most of one call's arguments, or of what it returned, that is kept
/// whole, in bytes of JSON. A longer one is kept as its start.
pub const VALUE_MAX: usize = 16 * 1024;

/// How much of a longer one is kept, in bytes of text.
pub const HEAD_MAX: usize = 4 * 1024;

/// The longest name, summary or reason that is kept.
pub const LINE_MAX: usize = 1024;

/// The most of an answer's text that is kept in a note.
pub const SHOWN_MAX: usize = 64 * 1024;

/// The longest note [`Note::clipped`] leaves. The store takes twice that.
pub const NOTE_MAX: usize = 512 * 1024;

/// How a turn ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "String", into = "&'static str")]
#[non_exhaustive]
pub enum Ending {
    /// The model answered.
    Complete,
    /// The person stopped it.
    Stopped,
    /// The person left the chat while it ran.
    Left,
    /// It failed. The note says why.
    Failed,
    /// The program ended while it ran: it was killed or crashed, or its
    /// terminal was closed. The note of a turn that still runs says this too,
    /// from when it begins. Whoever has the chat [open] knows that no other
    /// program runs it. Anybody else has to look [where it is open].
    ///
    /// [open]: crate::session::open::OpenChat
    /// [where it is open]: crate::memory::OpenIn
    CutOff,
    /// Nothing says how.
    #[default]
    Unanswered,
}

impl From<String> for Ending {
    fn from(word: String) -> Self {
        match word.as_str() {
            "complete" => Self::Complete,
            "stopped" => Self::Stopped,
            "left" => Self::Left,
            "failed" => Self::Failed,
            "cut_off" => Self::CutOff,
            _ => Self::Unanswered,
        }
    }
}

impl From<Ending> for &'static str {
    fn from(ending: Ending) -> Self {
        match ending {
            Ending::Complete => "complete",
            Ending::Stopped => "stopped",
            Ending::Left => "left",
            Ending::Failed => "failed",
            Ending::CutOff => "cut_off",
            Ending::Unanswered => "unanswered",
        }
    }
}

/// Who let a call run, or did not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "String", into = "&'static str")]
#[non_exhaustive]
pub enum Consent {
    /// Nobody was asked.
    NotAsked,
    /// The person said yes to this call.
    Allowed,
    /// The person said "always" for this tool.
    AlwaysAllowed,
    /// The person said no.
    Declined,
    /// The turn ended before the person answered.
    Unanswered,
}

impl From<String> for Consent {
    fn from(word: String) -> Self {
        match word.as_str() {
            "not_asked" => Self::NotAsked,
            "allowed" => Self::Allowed,
            "always_allowed" => Self::AlwaysAllowed,
            "declined" => Self::Declined,
            _ => Self::Unanswered,
        }
    }
}

impl From<Consent> for &'static str {
    fn from(consent: Consent) -> Self {
        match consent {
            Consent::NotAsked => "not_asked",
            Consent::Allowed => "allowed",
            Consent::AlwaysAllowed => "always_allowed",
            Consent::Declined => "declined",
            Consent::Unanswered => "unanswered",
        }
    }
}

/// Where a turn was sent to be answered.
///
/// These are the format's own words for a place, apart from whatever an
/// application calls it. So a screen can be reworded without changing
/// which two places count as the same.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "PlaceWritten", into = "PlaceWritten")]
#[non_exhaustive]
pub enum Sent {
    /// Nowhere: the model runs on this machine.
    Here,
    /// Nowhere: the model is part of the application.
    BuiltIn,
    /// To another machine or a service, by the name of its host.
    Host(String),
    /// To OpenAI, on the person's ChatGPT plan.
    ChatGptPlan,
    /// Nothing says where. Two such places are never the same place.
    #[default]
    Unknown,
}

impl Sent {
    /// Whether a chat that was sent here last is known to be at `other`
    /// already. A place nothing is known about is never the same as
    /// another, and not as itself either.
    #[must_use]
    pub fn is(&self, other: &Self) -> bool {
        !matches!(self, Self::Unknown) && self == other
    }
}

#[derive(Serialize, Deserialize)]
struct PlaceWritten {
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    host: Option<String>,
}

impl From<PlaceWritten> for Sent {
    fn from(place: PlaceWritten) -> Self {
        match (place.kind.as_str(), place.host) {
            ("here", _) => Self::Here,
            ("built_in", _) => Self::BuiltIn,
            ("chatgpt_plan", _) => Self::ChatGptPlan,
            ("host", Some(host)) if !host.trim().is_empty() => Self::Host(host),
            _ => Self::Unknown,
        }
    }
}

impl From<Sent> for PlaceWritten {
    fn from(sent: Sent) -> Self {
        let (kind, host) = match sent {
            Sent::Here => ("here", None),
            Sent::BuiltIn => ("built_in", None),
            Sent::ChatGptPlan => ("chatgpt_plan", None),
            Sent::Host(host) => ("host", Some(host)),
            Sent::Unknown => ("unknown", None),
        };
        Self {
            kind: kind.to_owned(),
            host,
        }
    }
}

/// What answered a turn.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AnsweredBy {
    /// The engine's name for the provider.
    #[serde(default)]
    pub provider: String,
    /// The model it served.
    #[serde(default)]
    pub model: String,
    /// Where the turn was sent.
    #[serde(default)]
    pub place: Sent,
    /// The [agent](crate::agents) the chat ran as.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
}

impl AnsweredBy {
    /// An answer of `model`, served by `provider`, for a turn sent to
    /// `place`.
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>, place: Sent) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            place,
            agent: None,
        }
    }

    /// An answer of `provider`, as the runtime describes it.
    #[must_use]
    pub fn of(provider: &ProviderInfo) -> Self {
        let place = match &provider.location {
            _ if provider.uses_chatgpt_plan => Sent::ChatGptPlan,
            ProviderLocation::ThisMachine => Sent::Here,
            ProviderLocation::PrivateNetwork { host } | ProviderLocation::Hosted { host } => {
                Sent::Host(host.clone())
            }
            ProviderLocation::Unknown => Sent::Unknown,
        };
        Self::new(provider.name.as_str(), provider.model.as_str(), place)
    }
}

/// What a turn took. The tokens and the cost are those of
/// the whole turn, with the agents that worked for it, unless
/// [`agents`](Self::agents) says that they may not be.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Receipt {
    /// From sending the question to the end of the answer.
    pub elapsed_ms: u64,
    /// Tokens sent to the model, cached or not.
    pub input_tokens: u64,
    /// How many of those a prompt cache served.
    pub cached_tokens: u64,
    /// Tokens the model wrote.
    pub output_tokens: u64,
    /// Whether more tokens were used than the counts above say, as far as
    /// anybody can tell: a request broke off, was stopped, or its provider
    /// reported none. The counts are a least then, and all zeros mean that
    /// nothing is known. `false` in a note from before version 0.45.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub incomplete: bool,
    /// Where the provider's tokens stood against the setup's cap on them
    /// when the turn had ended, if it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<TokenCap>,
    /// What the answer cost, and where the dollars stood against the
    /// setup's spend cap. Nothing is written when there is nothing to
    /// say.
    #[serde(default, skip_serializing_if = "Bill::is_empty")]
    pub bill: Bill,
    /// What agents that worked for the turn had to do with these figures.
    #[serde(
        default,
        deserialize_with = "agents::known",
        skip_serializing_if = "Agents::is_not_said"
    )]
    pub agents: Agents,
}

/// The start of something too long to keep whole.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Clipped {
    /// How long all of it was, in bytes of JSON.
    pub bytes: usize,
    /// How it began, as text. Empty when not even that was kept.
    #[serde(default)]
    pub head: String,
}

/// How a call ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Returned {
    /// Whether the tool ran and returned a value.
    pub success: bool,
    /// One line on what came of it.
    #[serde(default)]
    pub summary: String,
    /// Everything the tool returned, when that is known and short enough
    /// to keep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    /// The start of what it returned, when all of it was too long.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_clipped: Option<Clipped>,
}

impl Returned {
    /// A call that ended, with one line on what came of it.
    #[must_use]
    pub fn new(success: bool, summary: impl Into<String>) -> Self {
        Self {
            success,
            summary: summary.into(),
            output: None,
            output_clipped: None,
        }
    }

    /// What the model reads of it.
    fn as_text(&self) -> String {
        match (&self.output, &self.output_clipped) {
            (Some(Value::String(text)), _) => text.clone(),
            (Some(output), _) => output.to_string(),
            (None, Some(cut)) if !cut.head.is_empty() => {
                format!("{}\n[cut short, {} bytes in all]", cut.head, cut.bytes)
            }
            (None, _) => self.summary.clone(),
        }
    }

    /// The same, with everything the tool returned.
    #[must_use]
    pub fn with_output(mut self, output: Value) -> Self {
        self.output = Some(output);
        self
    }
}

/// One call the model made to a tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Tool {
    /// The engine's name for the call.
    pub call: String,
    /// The tool.
    pub name: String,
    /// The arguments the model gave. Null when they were too long to
    /// keep.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub arguments: Value,
    /// Their start, when all of them were too long.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_clipped: Option<Clipped>,
    /// How much of the answer's text had arrived when the call was made,
    /// in bytes.
    #[serde(default)]
    pub at: usize,
    /// Who let it run.
    pub consent: Consent,
    /// Why it did not run, when it was refused: the words the person gave
    /// with their no, or that they were not asked again. [`Consent`] is
    /// what a version without this field shows, so a call that was refused
    /// because the person had declined it before is
    /// [`Declined`](Consent::Declined) too.
    #[serde(
        default,
        deserialize_with = "known",
        skip_serializing_if = "Option::is_none"
    )]
    pub refused: Option<Refused>,
    /// How it ended. Absent for a call whose turn ended first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Returned>,
}

impl Tool {
    /// A call that has not returned.
    #[must_use]
    pub fn new(
        call: impl Into<String>,
        name: impl Into<String>,
        arguments: Value,
        consent: Consent,
    ) -> Self {
        Self {
            call: call.into(),
            name: name.into(),
            arguments,
            arguments_clipped: None,
            at: 0,
            consent,
            refused: None,
            result: None,
        }
    }

    /// The call, refused for this reason. A call the person said no to, now
    /// or earlier in the turn, is one they declined.
    #[must_use]
    pub fn refused(mut self, why: Refused) -> Self {
        if matches!(why, Refused::Declined { .. } | Refused::DeclinedAlready) {
            self.consent = Consent::Declined;
        }
        self.refused = Some(why);
        self
    }
}

/// A call an agent made while it worked for a turn, and of which the person
/// was asked.
///
/// An agent's other calls are its own work, and are not kept with the chat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AgentCall {
    /// The agent, by the name in its configuration.
    pub agent: String,
    /// The agent's own turn.
    pub turn: TurnId,
    /// The call. It was let run only when its [`consent`](Tool::consent)
    /// says so: a question nobody answered is
    /// [`Unanswered`](Consent::Unanswered). What the call returned went to
    /// the agent, so [`result`](Tool::result) is always `None`.
    pub tool: Tool,
}

impl AgentCall {
    /// A call `agent` made in its turn `turn`.
    #[must_use]
    pub fn new(agent: impl Into<String>, turn: TurnId, tool: Tool) -> Self {
        Self {
            agent: agent.into(),
            turn,
            tool,
        }
    }
}

/// Reads why a call was refused. A reason a later version wrote, which this
/// one does not know, reads as none, and costs the note nothing else.
fn known<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Refused>, D::Error> {
    let why = Value::deserialize(from)?;
    Ok(serde_json::from_value(why).ok())
}

/// What is kept of one turn besides its messages.
///
/// ```
/// use acton_ai::session::note::{Ending, Note};
///
/// let mut note = Note::ended(Ending::Stopped);
/// note.shown = Some("The first half of an ans".to_string());
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Note {
    /// How the turn ended.
    pub ending: Ending,
    /// Why, for a turn that failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    /// The answer's text as the person saw it, when the messages do
    /// not give the same: a turn that was stopped leaves no answer among
    /// them, and an answer that called tools is kept there in pieces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shown: Option<String>,
    /// How long that text was, in bytes, when only its start was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shown_clipped: Option<usize>,
    /// What was asked for the answer, and where the turn was sent for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answered_by: Option<AnsweredBy>,
    /// Who answered in its place, when another one did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stand_in: Option<AnsweredBy>,
    /// What the turn took, as far as that is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<Receipt>,
    /// Whether the token limit for one answer ended it, so that it breaks
    /// off. Absent for one that it did not, and in a note from before this
    /// was kept.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut_at_limit: bool,
    /// How long the turn took, for one without a receipt to say it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// The tools the answer called, in the order it called them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    /// How many more calls there were that the note had no room for,
    /// when there were any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools_dropped: Option<usize>,
    /// The calls of agents that worked for the turn, as far as the person
    /// was asked about them, in the order they were asked. The last are left
    /// out when the note has no room for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub for_agents: Vec<AgentCall>,
    /// Where in the answer's text each message was given to the model that
    /// the person added while the turn ran, in bytes and in order. The
    /// messages themselves are the questions saved right after the turn's
    /// own, which count as questions like any other.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_at: Vec<usize>,
    /// How many of the answer's calls came before each of those messages.
    /// Empty in a note from before that was kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_after: Vec<usize>,
    /// The web pages those calls drew on. What a long page returned is cut
    /// above, so the list is kept apart from the calls.
    #[serde(default, skip_serializing_if = "TurnSources::is_empty")]
    pub sources: TurnSources,
    /// How many message rows the store held of the chat when this was
    /// written, for a turn that still ran. Nothing of what it did is among
    /// the messages while there are no more of them than that, and only
    /// this note tells of it. Absent once the turn is over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub so_far_at: Option<usize>,
}

/// A note as it is written: with whose it is, its version and its turn.
#[derive(Serialize)]
struct Written<'a> {
    app: &'static str,
    v: u64,
    turn: usize,
    #[serde(flatten)]
    note: &'a Note,
}

/// The part of a note that says whether the rest can be read.
#[derive(Deserialize)]
struct Head {
    app: String,
    v: u64,
    turn: usize,
}

/// A note that was read, with the turn it says it is about.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Kept {
    /// Which question of the chat it belongs to, counted from 0.
    pub question: usize,
    /// The turn the store kept the note under.
    pub turn_id: TurnId,
    /// The note.
    pub note: Note,
}

impl Kept {
    /// `note`, about the turn `turn_id` that tried the question numbered
    /// `question`.
    #[must_use]
    pub const fn new(question: usize, turn_id: TurnId, note: Note) -> Self {
        Self {
            question,
            turn_id,
            note,
        }
    }
}

/// Reads a note the store kept.
///
/// `None` for anything that is not a note this version can read: text
/// that is not a JSON object, a note of another application, one in a
/// newer version of the format, and one with a field of the wrong kind.
/// The chat can be opened all the same, with the turn drawn from its
/// messages.
#[must_use]
pub fn read(stored: &TurnNote) -> Option<Kept> {
    let (question, note) = read_text(&stored.text)?;
    Some(Kept::new(question, stored.turn_id.clone(), note))
}

/// Reads a note's text: the question it belongs to, and what it holds.
fn read_text(text: &str) -> Option<(usize, Note)> {
    let value: Value = serde_json::from_str(text).ok()?;
    if !value.is_object() {
        return None;
    }
    let head = Head::deserialize(&value).ok()?;
    if ![APP, APP_BEFORE].contains(&head.app.as_str()) || head.v == 0 || head.v > VERSION {
        return None;
    }
    let note = Note::deserialize(&value).ok()?;
    Some((head.turn, note))
}

/// The notes of a chat, each at the place of the question it belongs to.
///
/// A chat with `questions` questions gets as many places. A note that
/// names a question the chat does not have is left out. A question that
/// was tried more than once has a note for each try, in the order `kept`
/// has them, which is the order they were saved in.
#[must_use]
pub fn by_question(kept: impl IntoIterator<Item = Kept>, questions: usize) -> Vec<Vec<Kept>> {
    let mut placed: Vec<Vec<Kept>> = vec![Vec::new(); questions];
    for note in kept {
        if let Some(place) = placed.get_mut(note.question) {
            place.push(note);
        }
    }
    placed
}

/// Where a chat's latest question was sent, when its note says so.
///
/// The latest try at it counts. `None` when it has no note that could be
/// read, and when that note names no place. An earlier question's place does not
/// count: what was said since may never have been sent there.
///
/// It goes by the provider that was asked, not by one that
/// [stood in](Note::stand_in) for it: the asked one is where the person
/// agreed to send the chat.
#[must_use]
pub fn last_sent(notes: &[Vec<Kept>]) -> Option<&Sent> {
    let by = notes.last()?.last()?.note.answered_by.as_ref()?;
    (!matches!(by.place, Sent::Unknown)).then_some(&by.place)
}

/// Where a saved chat's latest question was sent, from everything the
/// store holds of the chat and the notes it holds.
///
/// This is [`last_sent`] over the notes as [`by_question`] places them, up
/// to the last question that [`began_a_turn`]. What the person added to that
/// turn went where the question went, and has no note to say so.
#[must_use]
pub fn latest(said: &[Message], notes: &[Kept]) -> Option<Sent> {
    let last = began_a_turn(said, notes).iter().rposition(|began| *began)?;
    let mut placed = by_question(notes.iter().cloned(), questions(said));
    placed.truncate(last + 1);
    last_sent(&placed).cloned()
}

/// For each question of a saved chat, whether it began a turn. One that did
/// not was added while the turn before it ran, and is part of that one.
///
/// `said` is everything the store holds of the chat, and `notes` are the
/// notes it holds. A turn's note says how many messages were added to it,
/// in [`Note::added_at`]. A note from before that was kept does not, so
/// after a turn with such a note a question counts as added when it has no
/// note of its own and stands behind what a tool returned, or behind another
/// that was added there. Nothing is known about a turn without a note.
#[must_use]
pub fn began_a_turn(said: &[Message], notes: &[Kept]) -> Vec<bool> {
    let placed = by_question(notes.iter().cloned(), questions(said));
    let mut tries = placed.iter();
    // What is known of the turn that the last question began.
    let (mut to_come, mut may_have_more) = (0, false);
    let mut after_a_tool = false;
    let mut began = Vec::with_capacity(placed.len());
    for message in said {
        match message.role {
            MessageRole::Tool => after_a_tool = true,
            MessageRole::Assistant => after_a_tool = false,
            _ if !is_question(message) => {}
            _ => {
                let own = tries.next().map_or(&[][..], Vec::as_slice);
                let added = to_come > 0 || (may_have_more && after_a_tool && own.is_empty());
                began.push(!added);
                if added {
                    to_come = usize::saturating_sub(to_come, 1);
                } else {
                    to_come = own.iter().map(|kept| kept.note.added_at.len()).sum();
                    may_have_more = to_come == 0 && !own.is_empty();
                    after_a_tool = false;
                }
            }
        }
    }
    began
}

/// The questions at the end of `history` that no answer follows. Tool work
/// is none.
pub(super) fn asked_since_an_answer(history: &[Message]) -> Vec<&Message> {
    let is_answer = |message: &&Message| {
        let calls = message.tool_calls.as_ref();
        message.role == MessageRole::Assistant && calls.is_none_or(Vec::is_empty)
    };
    let mut asked: Vec<_> = history
        .iter()
        .rev()
        .take_while(|message| !is_answer(message))
        .filter(|message| is_question(message))
        .collect();
    asked.reverse();
    asked
}

/// What the person added to a chat's last question while the model worked,
/// when that question got no answer. Another try at it says all of this
/// again.
///
/// `history` is what the model is sent, or everything the store holds of the
/// chat, and `began` is what [`began_a_turn`] says of the chat.
#[must_use]
pub fn added_last(history: &[Message], began: &[bool]) -> Vec<Message> {
    let asked = asked_since_an_answer(history);
    let added = began.iter().rev().take_while(|began| !**began).count();
    let before = asked.len().saturating_sub(added);
    asked.into_iter().skip(before).cloned().collect()
}

/// The tool work of a chat's last turn that only its note tells of, because
/// the program ended while the turn ran. It reads as what a turn leaves that
/// was stopped, so the model knows what it did and what may have partly run.
///
/// `rows` is how many message rows the store holds.
pub(super) fn work_of_a_cut_turn(notes: &[Kept], questions: usize, rows: usize) -> Vec<Message> {
    let of_the_last = notes.last().filter(|kept| {
        let is_the_last = kept.question.checked_add(1) == Some(questions);
        is_the_last && kept.note.so_far_at == Some(rows)
    });
    let Some(note) = of_the_last.map(|kept| &kept.note) else {
        return Vec::new();
    };
    let mut work: Vec<Message> = note.tools.iter().flat_map(Tool::as_messages).collect();
    if let (Some(last), Some(more)) = (work.last_mut(), note.tools_dropped) {
        let told = format!(
            "{}\n[{more} more calls of this turn are not on record]",
            last.text()
        );
        last.content = told.into();
    }
    work
}

/// Whether a message of a saved chat is a question the person asked.
///
/// A summary of older messages is kept among the messages, worded as a
/// note to the model. It is not a question, whatever role the store gives
/// it back with. Neither is a message that holds only notes, such as the
/// one about a command the person ran: see
/// [`memory::note::read`](crate::memory::note::read).
#[must_use]
pub fn is_question(message: &Message) -> bool {
    said_note::read(message).is_some_and(|said| said.asks)
        && !message.text().starts_with(COMPACTION_NOTICE)
}

/// How many questions a saved chat holds.
#[must_use]
pub fn questions(said: &[Message]) -> usize {
    said.iter().filter(|message| is_question(message)).count()
}

/// The longest start of `text` that is at most `most` bytes and ends
/// between two characters.
fn start(text: &str, most: usize) -> &str {
    if text.len() <= most {
        return text;
    }
    let mut end = most;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn shorten(text: &mut String, most: usize) {
    let kept = start(text, most).len();
    text.truncate(kept);
}

/// How long a value is as JSON, in bytes.
fn size(value: &Value) -> usize {
    serde_json::to_string(value).map_or(0, |json| json.len())
}

/// How long a call is in a written note, in bytes.
fn written(tool: &Tool) -> usize {
    serde_json::to_string(tool).map_or(0, |json| json.len())
}

/// A value's start as text: a text as it is, anything else as JSON over
/// several lines.
fn head(value: &Value) -> String {
    let whole = match value {
        Value::String(text) => text.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    };
    start(&whole, HEAD_MAX).to_owned()
}

/// A value that is short enough to keep, or its start.
fn kept(value: Value) -> (Value, Option<Clipped>) {
    let bytes = size(&value);
    if bytes <= VALUE_MAX {
        return (value, None);
    }
    let head = head(&value);
    (Value::Null, Some(Clipped { bytes, head }))
}

fn clean_text(text: &mut String, clean: &impl Fn(&str) -> Option<String>) {
    if let Some(cleaned) = clean(text) {
        *text = cleaned;
    }
}

impl Tool {
    /// How much room the call's arguments take in the note.
    fn arguments_size(&self) -> usize {
        size(&self.arguments)
            + self
                .arguments_clipped
                .as_ref()
                .map_or(0, |cut| cut.head.len())
    }

    /// How much room what the call returned takes in the note.
    fn output_size(&self) -> usize {
        self.result.as_ref().map_or(0, |result| {
            result.output.as_ref().map_or(0, size)
                + result
                    .output_clipped
                    .as_ref()
                    .map_or(0, |cut| cut.head.len())
        })
    }

    /// Keeps nothing of what the call returned but how long it was.
    fn drop_output(&mut self) {
        let Some(result) = &mut self.result else {
            return;
        };
        let bytes = match (&result.output, &result.output_clipped) {
            (_, Some(cut)) => cut.bytes,
            (Some(output), None) => size(output),
            (None, None) => return,
        };
        result.output = None;
        result.output_clipped = Some(Clipped {
            bytes,
            head: String::new(),
        });
    }

    /// The call and what came of it, as a conversation holds them.
    fn as_messages(&self) -> [Message; 2] {
        let arguments = match (&self.arguments, &self.arguments_clipped) {
            (Value::Null, Some(cut)) => json!({ "cut_short": cut.head, "bytes": cut.bytes }),
            (Value::Null, None) => json!({}),
            (whole, _) => whole.clone(),
        };
        let call = ToolCall {
            id: self.call.clone(),
            name: self.name.clone(),
            arguments,
        };
        let result = match &self.result {
            Some(returned) => returned.as_text(),
            None if self.consent == Consent::Unanswered => UNDECIDED_CALL_RESULT.to_string(),
            None => STOPPED_CALL_RESULT.to_string(),
        };
        [
            Message::assistant_with_tools("", vec![call]),
            Message::tool(&self.call, result),
        ]
    }

    /// Keeps nothing of the call's arguments but how long they were.
    fn drop_arguments(&mut self) {
        let bytes = self
            .arguments_clipped
            .as_ref()
            .map_or_else(|| size(&self.arguments), |cut| cut.bytes);
        self.arguments = Value::Null;
        self.arguments_clipped = Some(Clipped {
            bytes,
            head: String::new(),
        });
    }
}

impl Note {
    /// A note that says only how the turn ended.
    #[must_use]
    pub fn ended(ending: Ending) -> Self {
        Self {
            ending,
            ..Self::default()
        }
    }

    /// The note with `clean` applied to every text in it. `clean` gives
    /// `None` for a text it leaves as it is.
    ///
    /// This is how keys and the tokens of a sign-in are taken out. It comes before
    /// [`clipped`](Self::clipped): a text that is cut first can end in
    /// half a token, which nothing recognises any more.
    #[must_use]
    pub fn cleaned(mut self, clean: &impl Fn(&str) -> Option<String>) -> Self {
        if let Some(why) = &mut self.why {
            clean_text(why, clean);
        }
        if let Some(shown) = &mut self.shown {
            clean_text(shown, clean);
        }
        for by in [&mut self.answered_by, &mut self.stand_in]
            .into_iter()
            .flatten()
        {
            clean_text(&mut by.provider, clean);
            clean_text(&mut by.model, clean);
            if let Some(agent) = &mut by.agent {
                clean_text(agent, clean);
            }
            if let Sent::Host(host) = &mut by.place {
                clean_text(host, clean);
            }
        }
        self.sources = self.sources.cleaned(clean);
        for call in &mut self.for_agents {
            clean_text(&mut call.agent, clean);
        }
        let for_agents = self.for_agents.iter_mut().map(|call| &mut call.tool);
        for tool in self.tools.iter_mut().chain(for_agents) {
            clean_text(&mut tool.call, clean);
            clean_text(&mut tool.name, clean);
            clean_value(&mut tool.arguments, clean);
            if let Some(cut) = &mut tool.arguments_clipped {
                clean_text(&mut cut.head, clean);
            }
            if let Some(Refused::Declined { words: Some(words) }) = &mut tool.refused {
                clean_text(words, clean);
            }
            if let Some(result) = &mut tool.result {
                clean_text(&mut result.summary, clean);
                if let Some(output) = &mut result.output {
                    clean_value(output, clean);
                }
                if let Some(cut) = &mut result.output_clipped {
                    clean_text(&mut cut.head, clean);
                }
            }
        }
        self
    }

    /// The note cut down to what is kept: each long text as its start,
    /// and the whole within [`NOTE_MAX`].
    ///
    /// The arguments of a call and what it returned are kept whole up to
    /// [`VALUE_MAX`], and as their first [`HEAD_MAX`] bytes beyond it,
    /// with how long they were. If the note is still too long, what the
    /// calls returned goes first, the largest first, then their
    /// arguments, and then calls from the end, which are counted. The
    /// result is always well-formed.
    #[must_use]
    pub fn clipped(mut self) -> Self {
        if let Some(why) = &mut self.why {
            shorten(why, LINE_MAX);
        }
        if let Some(shown) = &mut self.shown {
            if shown.len() > SHOWN_MAX {
                self.shown_clipped = Some(shown.len());
                shorten(shown, SHOWN_MAX);
            }
        }
        for by in [&mut self.answered_by, &mut self.stand_in]
            .into_iter()
            .flatten()
        {
            shorten(&mut by.provider, LINE_MAX);
            shorten(&mut by.model, LINE_MAX);
            if let Some(agent) = &mut by.agent {
                shorten(agent, LINE_MAX);
            }
            if let Sent::Host(host) = &mut by.place {
                shorten(host, LINE_MAX);
            }
        }
        self.sources = self.sources.clipped();
        for call in &mut self.for_agents {
            shorten(&mut call.agent, LINE_MAX);
        }
        let for_agents = self.for_agents.iter_mut().map(|call| &mut call.tool);
        for tool in self.tools.iter_mut().chain(for_agents) {
            shorten(&mut tool.call, LINE_MAX);
            shorten(&mut tool.name, LINE_MAX);
            if tool.arguments_clipped.is_none() {
                let (arguments, cut) = kept(std::mem::take(&mut tool.arguments));
                tool.arguments = arguments;
                tool.arguments_clipped = cut;
            }
            if let Some(result) = &mut tool.result {
                shorten(&mut result.summary, LINE_MAX);
                if let Some(output) = result.output.take() {
                    let (output, cut) = kept(output);
                    result.output = (!output.is_null()).then_some(output);
                    result.output_clipped = cut;
                }
            }
        }
        self.fit();
        self
    }

    /// Makes room until the note is within [`NOTE_MAX`].
    ///
    /// The note is written out once to see how far over it is. After that
    /// each call is measured alone, before and after it gives something
    /// up, so a turn with thousands of calls is not written out again
    /// for each one.
    fn fit(&mut self) {
        let over = self.size().saturating_sub(NOTE_MAX);
        // What the calls returned, the largest first.
        let over = self.shed(over, 0, Tool::output_size, Tool::drop_output);
        // Then what they were given.
        let over = self.shed(
            over,
            size(&Value::Null),
            Tool::arguments_size,
            Tool::drop_arguments,
        );
        if over > 0 {
            for call in &mut self.for_agents {
                call.tool.drop_arguments();
            }
        }
        let over = self.size().saturating_sub(NOTE_MAX).min(over);
        // Then the calls themselves, the last first. Each takes its own
        // length and the comma before it.
        let mut over = over;
        while over > 0 {
            let Some(tool) = self.tools.pop() else {
                break;
            };
            over = over.saturating_sub(written(&tool) + 1);
            self.count_dropped();
        }
        // The count of the calls that went takes a little room itself.
        while self.size() > NOTE_MAX && self.tools.pop().is_some() {
            self.count_dropped();
        }
        while self.size() > NOTE_MAX && self.for_agents.pop().is_some() {}
    }

    /// One more call that the note has no room for.
    fn count_dropped(&mut self) {
        self.tools_dropped = Some(self.tools_dropped.map_or(1, |dropped| dropped + 1));
    }

    /// Has the calls with the most of `weight` give it up with `drop`,
    /// the heaviest first, until that made up for `over` bytes. A call
    /// with no more than `least` has nothing to give. Says how far over
    /// the note still is.
    fn shed(
        &mut self,
        mut over: usize,
        least: usize,
        weight: impl Fn(&Tool) -> usize,
        drop: impl Fn(&mut Tool),
    ) -> usize {
        if over == 0 {
            return 0;
        }
        let mut heaviest: Vec<(usize, usize)> = self
            .tools
            .iter()
            .enumerate()
            .map(|(index, tool)| (weight(tool), index))
            .filter(|(weight, _)| *weight > least)
            .collect();
        heaviest.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, index) in heaviest {
            if over == 0 {
                break;
            }
            let Some(tool) = self.tools.get_mut(index) else {
                continue;
            };
            let before = written(tool);
            drop(tool);
            over = over.saturating_sub(before.saturating_sub(written(tool)));
        }
        over
    }

    /// How long the note is when written, in bytes.
    fn size(&self) -> usize {
        self.written(usize::MAX).len()
    }

    fn written(&self, turn: usize) -> String {
        serde_json::to_string(&Written {
            app: APP,
            v: VERSION,
            turn,
            note: self,
        })
        .unwrap_or_default()
    }

    /// The note as the store keeps it, about the turn `turn_id` that tried
    /// the question numbered `question`, counted from 0. See
    /// [`questions`].
    ///
    /// `None` for a note the store would refuse for its length: it would
    /// take the whole turn with it. A note that went through
    /// [`clipped`](Self::clipped) is never that long.
    #[must_use]
    pub fn for_turn(&self, turn_id: TurnId, question: usize) -> Option<TurnNote> {
        let text = self.written(question);
        (!text.is_empty() && text.len() <= MAX_TURN_NOTE_BYTES)
            .then(|| TurnNote::new(turn_id, text))
    }
}

#[cfg(test)]
mod tests {
    use crate::memory::summary_message;
    use serde_json::json;

    use super::*;

    impl Note {
        /// The note's text for a question, which has to fit.
        fn written_for(&self, question: usize) -> Option<String> {
            Some(self.written(question)).filter(|text| text.len() <= NOTE_MAX)
        }
    }

    fn tool(call: &str, arguments: Value, output: Option<Value>) -> Tool {
        Tool {
            call: call.to_owned(),
            name: "read_file".to_owned(),
            arguments,
            arguments_clipped: None,
            at: 12,
            consent: Consent::Allowed,
            refused: None,
            result: output.map(|output| Returned {
                success: true,
                summary: "read 14 lines".to_owned(),
                output: Some(output),
                output_clipped: None,
            }),
        }
    }

    fn whole() -> Note {
        Note {
            ending: Ending::Complete,
            why: None,
            shown: Some("First this.Then that.".to_owned()),
            shown_clipped: None,
            cut_at_limit: false,
            answered_by: Some(AnsweredBy {
                provider: "local".to_owned(),
                model: "gemma3:27b".to_owned(),
                place: Sent::Here,
                agent: Some("reviewer".to_owned()),
            }),
            stand_in: None,
            elapsed_ms: None,
            receipt: Some(Receipt {
                elapsed_ms: 4_210,
                input_tokens: 1_200,
                cached_tokens: 800,
                output_tokens: 310,
                incomplete: false,
                cap: Some(TokenCap::exact(412_300, 2_000_000)),
                bill: Bill::default(),
                agents: Agents::NoneWorked,
            }),
            tools: vec![
                tool(
                    "call_a",
                    json!({ "path": "notes.txt" }),
                    Some(json!({ "text": "fourteen lines" })),
                ),
                // Its turn ended before it returned.
                tool("call_b", json!({ "path": "more.txt" }), None),
            ],
            tools_dropped: None,
            for_agents: vec![AgentCall::new(
                "scout",
                TurnId::new(),
                tool("call_c", json!({ "to": "blue" }), None),
            )],
            added_at: vec![12],
            added_after: vec![1],
            so_far_at: None,
            sources: TurnSources::default(),
        }
    }

    #[test]
    fn a_note_is_read_back_as_it_was_written() {
        let note = whole();
        let text = note.written_for(3).expect("a short note is written");

        assert_eq!(read_text(&text), Some((3, note)));
    }

    #[test]
    fn a_note_is_written_with_whose_it_is_its_version_and_its_turn() {
        let text = whole().written_for(3).expect("a short note is written");
        let value: Value = serde_json::from_str(&text).expect("a note is JSON");

        assert_eq!(value["app"], "acton-ai");
        assert_eq!(value["v"], 1);
        assert_eq!(value["turn"], 3);
        assert_eq!(value["ending"], "complete");
        assert_eq!(value["answered_by"]["place"], json!({ "kind": "here" }));
        assert_eq!(value["receipt"]["elapsed_ms"], 4_210);
        assert_eq!(
            value["receipt"]["cap"],
            json!({ "used": 412_300, "cap": 2_000_000 })
        );
        assert_eq!(value["tools"][0]["consent"], "allowed");
        assert_eq!(
            value["tools"][0]["result"]["output"]["text"],
            "fourteen lines"
        );
        // What is not there is not written.
        assert!(value.get("why").is_none());
        assert!(value["tools"][1].get("result").is_none());
        assert!(value.get("tools_dropped").is_none());
    }

    #[test]
    fn a_receipt_from_before_caps_were_kept_is_read_as_one_without() {
        let text = r#"{"app":"acton-ai-desktop","v":1,"turn":0,"ending":"complete",
            "receipt":{"elapsed_ms":900,"input_tokens":12,"cached_tokens":0,"output_tokens":3}}"#;
        let (_, note) = read_text(text).expect("a note of an earlier build");

        assert_eq!(
            note.receipt,
            Some(Receipt {
                elapsed_ms: 900,
                input_tokens: 12,
                cached_tokens: 0,
                output_tokens: 3,
                incomplete: false,
                cap: None,
                bill: Bill::default(),
                // Nobody counted what agents used then.
                agents: Agents::NotSaid,
            })
        );
        // And a receipt with no cap is written as it always was.
        let written = note.written_for(0).expect("a short note is written");
        assert!(!written.contains("\"cap\""), "{written}");
        // The same goes for what the answer cost.
        assert!(!written.contains("\"bill\""), "{written}");
        assert!(!written.contains("\"agents\""), "{written}");
    }

    #[test]
    fn what_an_answer_cost_is_kept_with_its_receipt_and_read_back() {
        let bill = Bill::of(
            Cost::Micros(42_100),
            Some(Dollars::exact(420_000, Some(5_000_000)).about()),
        );
        let mut note = whole();
        note.receipt.as_mut().expect("a receipt").bill = bill;

        let written = note.written_for(3).expect("a short note is written");
        assert!(
            written.contains(
                r#""bill":{"cost":{"micros":42100},"spend":{"spent":420000,"cap":5000000,"estimated":true}}"#
            ),
            "{written}"
        );
        let (turn, back) = read_text(&written).expect("the note is read back");
        assert_eq!(turn, 3);
        assert_eq!(back.receipt.expect("a receipt").bill, bill);

        // A missing price is kept as that, not as a number.
        note.receipt.as_mut().expect("a receipt").bill = Bill::of(Cost::NoPrice, None);
        let written = note.written_for(3).expect("a short note is written");
        assert!(
            written.contains(r#""bill":{"cost":"no_price"}"#),
            "{written}"
        );
        let (_, back) = read_text(&written).expect("the note is read back");
        assert_eq!(back.receipt.expect("a receipt").bill.cost, Cost::NoPrice);
    }

    #[test]
    fn what_agents_used_is_kept_and_what_a_later_version_says_is_not_taken_for_whole() {
        let share = Share {
            input_tokens: 700,
            cost: Cost::Micros(9),
            ..Share::default()
        };
        for agents in [Agents::NoneWorked, Agents::LeftOut, Agents::Counted(share)] {
            let mut note = whole();
            note.receipt.as_mut().expect("a receipt").agents = agents;
            let written = note.written_for(3).expect("a short note is written");
            assert_eq!(read_text(&written), Some((3, note)), "{written}");
        }

        let text = r#"{"app":"acton-ai","v":1,"turn":0,"ending":"complete","receipt":{"elapsed_ms":9,
            "input_tokens":1,"cached_tokens":0,"output_tokens":3,"agents":{"counted_twice":1}}}"#;
        let (_, note) = read_text(text).expect("the rest is read");
        assert_eq!(note.receipt.expect("a receipt").agents, Agents::NotSaid);
    }

    #[test]
    fn the_least_a_note_can_say_is_read() {
        let text = r#"{"app":"acton-ai-desktop","v":1,"turn":0,"ending":"stopped"}"#;
        let (turn, note) = read_text(text).expect("a note with nothing optional in it");

        assert_eq!(turn, 0);
        assert_eq!(
            note,
            Note {
                ending: Ending::Stopped,
                ..Note::default()
            }
        );
    }

    #[test]
    fn a_note_this_version_cannot_read_is_skipped() {
        let with = |change: &dyn Fn(&mut Value)| {
            let mut value: Value =
                serde_json::from_str(&whole().written_for(0).expect("written")).expect("JSON");
            change(&mut value);
            value.to_string()
        };

        // A later version of the format, which may mean something else by
        // the same fields.
        assert_eq!(read_text(&with(&|note| note["v"] = json!(2))), None);
        assert_eq!(read_text(&with(&|note| note["v"] = json!(0))), None);
        assert_eq!(read_text(&with(&|note| note["v"] = json!("1"))), None);
        // Somebody else's note in the same store.
        assert_eq!(
            read_text(&with(&|note| note["app"] = json!("my-app"))),
            None
        );
        // No word on which question it belongs to.
        assert_eq!(
            read_text(&with(&|note| {
                note.as_object_mut().expect("an object").remove("turn");
            })),
            None
        );
        // A field of the wrong kind.
        assert_eq!(
            read_text(&with(&|note| note["tools"] = json!("none"))),
            None
        );
        // Not a note at all.
        assert_eq!(read_text(""), None);
        assert_eq!(read_text("the tools ran fine"), None);
        assert_eq!(read_text("[1, 2, 3]"), None);
        assert_eq!(read_text("null"), None);
    }

    #[test]
    fn what_a_later_version_adds_is_ignored_and_its_new_words_are_not_guessed() {
        let text = json!({
            "app": "acton-ai-desktop",
            "v": 1,
            "turn": 2,
            "ending": "paused",
            "mood": "added later",
            "answered_by": {
                "provider": "far",
                "model": "far-model",
                "place": { "kind": "orbit", "station": "added later" },
                "region": "added later",
            },
            "tools": [{
                "call": "call_a",
                "name": "read_file",
                "consent": "delegated",
                "result": { "success": true, "cost": 3 },
            }],
        })
        .to_string();
        let (turn, note) =
            read_text(&text).expect("a note with more in it than this version knows");

        assert_eq!(turn, 2);
        // A word for an ending that this version does not know says
        // nothing about how the turn ended.
        assert_eq!(note.ending, Ending::Unanswered);
        assert_eq!(note.tools[0].consent, Consent::Unanswered);
        // And a kind of place it does not know is no known place.
        let by = note.answered_by.expect("who answered");
        assert_eq!(by.place, Sent::Unknown);
        assert_eq!(by.model, "far-model");
        assert_eq!(note.tools[0].arguments, Value::Null);
    }

    #[test]
    fn a_place_is_kept_by_its_kind_and_a_host_by_its_name() {
        let kept = |sent: Sent| {
            let note = Note {
                answered_by: Some(AnsweredBy {
                    place: sent,
                    ..AnsweredBy::default()
                }),
                ..Note::default()
            };
            let text = note.written_for(0).expect("written");
            read_text(&text)
                .expect("read")
                .1
                .answered_by
                .expect("kept")
                .place
        };

        for sent in [
            Sent::Here,
            Sent::BuiltIn,
            Sent::ChatGptPlan,
            Sent::Host("api.example.com".to_owned()),
            Sent::Unknown,
        ] {
            assert_eq!(kept(sent.clone()), sent);
        }
        // A host with no name is no known place.
        let nameless = r#"{"app":"acton-ai-desktop","v":1,"turn":0,"ending":"complete",
            "answered_by":{"place":{"kind":"host","host":" "}}}"#;
        let by = read_text(nameless)
            .expect("read")
            .1
            .answered_by
            .expect("kept");
        assert_eq!(by.place, Sent::Unknown);
    }

    #[test]
    fn a_place_nothing_is_known_about_is_not_the_same_as_any_place() {
        let host = Sent::Host("api.example.com".to_owned());

        assert!(host.is(&host.clone()));
        assert!(Sent::ChatGptPlan.is(&Sent::ChatGptPlan));
        assert!(!host.is(&Sent::Host("api.example.org".to_owned())));
        assert!(!host.is(&Sent::ChatGptPlan));
        assert!(!Sent::Unknown.is(&Sent::Unknown));
        assert!(!Sent::Unknown.is(&host));
    }

    fn kept_note(turn: usize, place: Sent) -> Kept {
        Kept {
            question: turn,
            turn_id: TurnId::new(),
            note: Note {
                ending: Ending::Complete,
                answered_by: Some(AnsweredBy {
                    place,
                    ..AnsweredBy::default()
                }),
                ..Note::default()
            },
        }
    }

    #[test]
    fn each_note_goes_to_the_question_it_names() {
        let away = Sent::Host("api.example.com".to_owned());
        let notes = [
            kept_note(2, Sent::Here),
            kept_note(0, away.clone()),
            // A second try at the question.
            kept_note(2, away.clone()),
            // A question the chat does not have.
            kept_note(7, away.clone()),
        ];

        let placed = by_question(notes, 4);
        let places: Vec<Vec<Sent>> = placed
            .iter()
            .map(|notes| {
                notes
                    .iter()
                    .filter_map(|kept| kept.note.answered_by.clone())
                    .map(|by| by.place)
                    .collect()
            })
            .collect();
        // The turns at 1 and 3 were saved before the app kept notes, or
        // their notes could not be read.
        assert_eq!(
            places,
            [
                vec![away.clone()],
                Vec::new(),
                vec![Sent::Here, away],
                Vec::new()
            ]
        );
    }

    #[test]
    fn only_the_latest_question_says_where_a_chat_was_sent_last() {
        let away = Sent::Host("api.example.com".to_owned());

        // Sent away, then answered here: what was said since has never
        // been sent away.
        let then_here = by_question([kept_note(0, away.clone()), kept_note(1, Sent::Here)], 2);
        assert_eq!(last_sent(&then_here), Some(&Sent::Here));

        let still_away = by_question([kept_note(0, Sent::Here), kept_note(1, away.clone())], 2);
        assert_eq!(last_sent(&still_away), Some(&away));

        // The latest question was tried again somewhere else.
        let moved = by_question([kept_note(0, away.clone()), kept_note(0, Sent::Here)], 1);
        assert_eq!(last_sent(&moved), Some(&Sent::Here));

        // The latest question has no note, so nothing says where it went.
        let unnoted = by_question([kept_note(0, away)], 2);
        assert_eq!(last_sent(&unnoted), None);
        // Nor does a note that names no known place.
        let unknown = by_question([kept_note(0, Sent::Unknown)], 1);
        assert_eq!(last_sent(&unknown), None);
        assert_eq!(last_sent(&[]), None);
    }

    /// A chat in which a turn called a tool and took `added` in after it.
    fn with_added(added: &[&str]) -> Vec<Message> {
        let mut said = vec![
            Message::user("how tall is it?"),
            Message::assistant("Let me measure."),
            Message::tool("call_1", "3 m"),
        ];
        said.extend(added.iter().map(|text| Message::user(*text)));
        said
    }

    #[test]
    fn what_was_added_to_a_turn_was_sent_where_its_question_was() {
        let away = Sent::Host("api.example.com".to_owned());
        let mut said = with_added(&["in feet", "and metres"]);
        let mut counted = kept_note(0, away.clone());
        counted.note.added_at = vec![15, 15];
        // One that says how many were added, and one from before.
        for notes in [[counted.clone()], [kept_note(0, away.clone())]] {
            assert_eq!(began_a_turn(&said, &notes), [true, false, false]);
            assert_eq!(latest(&said, &notes), Some(away.clone()));
            let again = added_last(&said, &began_a_turn(&said, &notes));
            assert_eq!(again, said[3..]);
        }

        // Without any note nothing is known.
        assert_eq!(began_a_turn(&said, &[]), [true, true, true]);
        assert_eq!(latest(&said, &[]), None);

        // The next question has its own.
        said.push(Message::assistant("10 ft."));
        said.push(Message::user("how wide?"));
        let notes = [counted, kept_note(3, Sent::Here)];
        assert_eq!(began_a_turn(&said, &notes), [true, false, false, true]);
        assert_eq!(latest(&said, &notes), Some(Sent::Here));
    }

    #[test]
    fn a_question_with_a_note_began_a_turn_wherever_it_stands() {
        // The first turn was stopped while its tool worked.
        let said = with_added(&["never mind, how wide?"]);
        let notes = [kept_note(0, Sent::Here), kept_note(1, Sent::Here)];
        assert_eq!(began_a_turn(&said, &notes), [true, true]);

        // And one that follows an answer did, with a note or without.
        let said = [
            Message::user("one"),
            Message::assistant("First."),
            Message::user("two"),
        ];
        let notes = [kept_note(0, Sent::Here)];
        assert_eq!(began_a_turn(&said, &notes), [true, true]);
        assert_eq!(latest(&said, &notes), None);
    }

    #[test]
    fn a_summary_and_a_note_alone_are_not_questions() {
        let said = [
            Message::system("Be brief."),
            Message::user("one"),
            Message::assistant("First."),
            summary_message("They asked for one."),
            Message::user("two"),
            // A command the person ran, on its own and before a question.
            Message::user(said_note::wrap("$ ls")),
            Message::user(format!("{}\n\nthree", said_note::wrap("$ pwd"))),
            Message::assistant("Third."),
        ];

        assert_eq!(questions(&said), 3);
        // Whatever role the store gives a summary back with.
        let as_system = Message::system(summary_message("In short.").text());
        let as_assistant = Message::assistant(summary_message("In short.").text());
        assert!(!is_question(&as_system));
        assert!(!is_question(&as_assistant));
        assert_eq!(questions(&[]), 0);
    }

    /// A stand-in for the sign-in's scrub: it takes this token out.
    const TOKEN: &str = "rt_made_up_refresh_token_0123456789";

    fn without_token(text: &str) -> Option<String> {
        text.contains(TOKEN)
            .then(|| text.replace(TOKEN, "[removed]"))
    }

    #[test]
    fn every_text_of_a_note_is_cleaned() {
        let mut note = whole();
        note.why = Some(format!("refused {TOKEN}"));
        note.shown = Some(format!("the token is {TOKEN}."));
        note.tools[0].arguments = json!({ TOKEN: [format!("Bearer {TOKEN}"), 7, null] });
        note.tools[0].result = Some(Returned {
            success: false,
            summary: format!("saw {TOKEN}"),
            output: Some(json!({ "headers": { "authorization": TOKEN } })),
            output_clipped: Some(Clipped {
                bytes: 99,
                head: TOKEN.to_owned(),
            }),
        });
        note.tools[1].arguments_clipped = Some(Clipped {
            bytes: 99,
            head: format!("{TOKEN} and more"),
        });

        let text = note
            .cleaned(&without_token)
            .written_for(0)
            .expect("written");
        assert!(!text.contains(TOKEN), "{text}");
        assert_eq!(text.matches("[removed]").count(), 8);
    }

    #[test]
    fn a_token_across_the_place_where_a_text_is_cut_is_taken_out_first() {
        // The token lies across the end of what is kept of the output:
        // cut first, half of it would stay and nothing would know it.
        let before = "x".repeat(HEAD_MAX - 6);
        let output = format!("{before}{TOKEN}{}", "y".repeat(VALUE_MAX));
        let mut note = whole();
        note.tools[0].result = Some(Returned {
            success: true,
            summary: String::new(),
            output: Some(Value::String(output)),
            output_clipped: None,
        });
        let half = &TOKEN[..6];

        let kept = note.clone().cleaned(&without_token).clipped();
        let cut = kept.tools[0]
            .result
            .as_ref()
            .and_then(|result| result.output_clipped.as_ref())
            .expect("an output this long is kept as its start");
        assert!(!cut.head.contains(half), "{}", &cut.head[HEAD_MAX - 40..]);
        assert!(cut.head.ends_with("[remov"));

        // The other way round keeps half of the token, which is why the
        // order is what it is.
        let wrong = note.clipped().cleaned(&without_token);
        let cut = wrong.tools[0]
            .result
            .as_ref()
            .and_then(|result| result.output_clipped.as_ref())
            .expect("an output this long is kept as its start");
        assert!(cut.head.ends_with(half));
    }

    #[test]
    fn a_long_value_is_kept_as_its_start_with_how_long_it_was() {
        let long = "é".repeat(VALUE_MAX);
        let mut note = whole();
        note.tools[0].arguments = json!({ "content": long, "path": "notes.txt" });
        note.tools[0].result = Some(Returned {
            success: true,
            summary: "s".repeat(LINE_MAX + 50),
            output: Some(Value::String(long.clone())),
            output_clipped: None,
        });
        note.why = Some("w".repeat(LINE_MAX + 50));

        let kept = note.clipped();
        let first = &kept.tools[0];
        assert_eq!(first.arguments, Value::Null);
        let given = first.arguments_clipped.as_ref().expect("the start is kept");
        assert!(given.bytes > VALUE_MAX);
        assert!(given.head.len() <= HEAD_MAX);
        // Anything but a text starts as JSON over several lines.
        assert!(given.head.starts_with("{\n  \"content\": \"éé"));
        let result = first.result.as_ref().expect("the call returned");
        assert_eq!(result.output, None);
        let returned = result.output_clipped.as_ref().expect("the start is kept");
        // A text starts as itself, and is cut between two characters.
        assert_eq!(returned.bytes, long.len() + 2);
        assert_eq!(returned.head, "é".repeat(HEAD_MAX / 2));
        assert_eq!(result.summary.len(), LINE_MAX);
        assert_eq!(kept.why.map(|why| why.len()), Some(LINE_MAX));
        // What is short enough stays whole.
        assert_eq!(kept.tools[1].arguments, json!({ "path": "more.txt" }));
        assert_eq!(kept.tools[1].arguments_clipped, None);

        // And it is still a note.
        let text = whole().clipped().written_for(0).expect("written");
        assert!(read_text(&text).is_some());
    }

    #[test]
    fn an_answer_too_long_to_keep_says_how_long_it_was() {
        let mut note = whole();
        note.shown = Some("a".repeat(SHOWN_MAX + 7));

        let kept = note.clipped();
        assert_eq!(kept.shown.map(|shown| shown.len()), Some(SHOWN_MAX));
        assert_eq!(kept.shown_clipped, Some(SHOWN_MAX + 7));
        assert_eq!(whole().clipped().shown_clipped, None);
    }

    #[test]
    fn a_note_with_many_long_calls_stays_within_what_is_kept() {
        // Each call's output is just short enough to be kept whole, and
        // together they are far more than a note holds.
        let nearly = "o".repeat(VALUE_MAX - 100);
        let mut note = whole();
        note.tools = (0..60)
            .map(|index| {
                tool(
                    &format!("call_{index}"),
                    json!({ "path": "p".repeat(VALUE_MAX - 100) }),
                    Some(Value::String(nearly.clone())),
                )
            })
            .collect();
        // One is larger than the others, kept as its start.
        note.tools[7].result = Some(Returned {
            success: true,
            summary: String::new(),
            output: Some(Value::String("L".repeat(VALUE_MAX * 4))),
            output_clipped: None,
        });

        let kept = note.clipped();
        let text = kept.written_for(0).expect("the note fits");
        assert!(text.len() <= NOTE_MAX);
        // What the calls returned went first, and every call is still
        // there with how long its output was.
        assert_eq!(kept.tools.len(), 60);
        assert_eq!(kept.tools_dropped, None);
        let dropped = kept
            .tools
            .iter()
            .filter(|tool| {
                tool.result
                    .as_ref()
                    .and_then(|result| result.output_clipped.as_ref())
                    .is_some_and(|cut| cut.head.is_empty() && cut.bytes > 0)
            })
            .count();
        assert!(dropped > 0);
        assert!(read_text(&text).is_some());
    }

    #[test]
    fn a_note_with_more_calls_than_it_holds_counts_the_ones_it_leaves_out() {
        let mut note = whole();
        note.tools = (0..2_000)
            .map(|index| {
                let mut tool = tool(&format!("call_{index}"), Value::Null, None);
                tool.name = "n".repeat(LINE_MAX);
                tool
            })
            .collect();

        let kept = note.clipped();
        let dropped = kept.tools_dropped.expect("some calls had no room");
        assert_eq!(kept.tools.len() + dropped, 2_000);
        // The first calls are the ones that stay.
        assert_eq!(kept.tools[0].call, "call_0");
        let text = kept.written_for(0).expect("the note fits");
        assert!(text.len() <= NOTE_MAX);
    }

    #[test]
    fn a_note_the_store_would_refuse_is_not_written() {
        // Not cut down first, so it is as long as it is.
        let mut note = whole();
        note.shown = Some("a".repeat(MAX_TURN_NOTE_BYTES));

        assert_eq!(note.for_turn(TurnId::new(), 0), None);
        assert!(note.clipped().for_turn(TurnId::new(), 0).is_some());
    }

    #[test]
    fn a_kept_note_names_its_turn_and_its_question() {
        let turn = TurnId::new();
        let note = whole();
        let stored = note
            .clone()
            .for_turn(turn.clone(), 4)
            .expect("a short note is written");

        assert_eq!(stored.turn_id, turn);
        assert_eq!(read(&stored), Some(Kept::new(4, turn.clone(), note)));
        assert_eq!(read(&TurnNote::new(turn, "the tools ran fine")), None);
    }

    #[test]
    fn what_the_person_said_with_a_no_is_cleaned_and_reads_back() {
        let declined = |words: &str| Refused::Declined {
            words: Some(words.to_owned()),
        };
        let call = || tool("call_a", json!({}), None);
        let mut note = whole();
        note.tools = vec![
            call().refused(declined("not with sk-made-up-key")),
            call().refused(Refused::DeclinedAlready),
        ];

        let clean = |text: &str| {
            let cleaned = text.replace("sk-made-up-key", "[redacted]");
            (cleaned != text).then_some(cleaned)
        };
        let note = note.cleaned(&clean).clipped();
        let text = note.written_for(0).expect("it fits");

        let (_, again) = read_text(&text).expect("it is read");
        assert_eq!(
            again.tools[0].refused,
            Some(declined("not with [redacted]"))
        );
        assert_eq!(again.tools[1].refused, Some(Refused::DeclinedAlready));
        // What a version that knows no words for a no goes by.
        assert_eq!(text.matches(r#""consent":"declined""#).count(), 2);
    }

    #[test]
    fn a_reason_this_version_does_not_know_costs_the_note_nothing_else() {
        let mut note = whole();
        note.tools = vec![tool("call_a", json!({}), None).refused(Refused::DeclinedAlready)];
        let text = note.written_for(0).expect("it fits");
        let later = text.replace(r#""declined_already""#, r#"{"asleep":{"for":3}}"#);
        assert_ne!(later, text);

        let (_, again) = read_text(&later).expect("it is read");

        assert_eq!(again.tools[0].refused, None);
        assert_eq!(again.tools[0].consent, Consent::Declined);
    }
}
