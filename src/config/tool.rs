//! A tool that lets a model look up the runtime's settings and propose a
//! change to a few of them, for any front end.
//!
//! A model asked "which file are you configured from?" has only the files
//! it can see to go by. [`SettingsTool`] gives it the configuration
//! keeper's own answer instead: every setting with a control, its value and
//! where the value came from. A credential is never in it.
//!
//! With an *asker*, the same tool takes a proposal: one setting, one
//! value, a reason. The proposal changes nothing. It goes to the
//! actor [`SettingsTool::start`] starts, which holds the rules and puts the proposal to the asker as a [`ProposeSetting`]. The
//! asker is the front end's own actor: it shows a person the question and
//! sends their answer back as a [`ProposalAnswered`]. Only that answer
//! carries a change out.
//!
//! The rules, which hold whatever the approval mode is:
//!
//! - A model may propose only what [`SettingsTool::may_propose`] names.
//!   For anything else nobody is asked, and the model is told what to tell
//!   the person.
//! - One question at a time.
//! - After a no, the same proposal is refused without a question, and
//!   after two noes to one setting every value for it is, until the front
//!   end sends [`PersonSpoke`]. A front end that never sends it keeps
//!   those refusals for as long as the tool lives.
//! - A turn that is cancelled while its question is open withdraws it: the
//!   asker gets a [`ProposalWithdrawn`], and an answer that arrives
//!   afterwards changes nothing. A turn cancelled after the person's yes
//!   is another matter: they agreed, so the change is still made. The
//!   setting's news is [`ConfigChanged`](super::ConfigChanged) and the
//!   list, never the closed card.
//! - An asker that has stopped cannot be asked. The model is told that
//!   nobody could be asked and nothing changed.
//! - The person agreed to go from one value to another. When the setting
//!   is no longer at the value they were shown, the change is not made.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use serde_json::{json, Value};
use tokio::sync::watch;

use super::effort_proposal;
use super::keeper::{model_may_propose, Caller, ChangeIfStill, WithdrawChange};
use super::list::{
    number, same, ListSettings, SettingEntry, SettingKind, SettingsList, Untaken, TEMPERATURE,
};
use super::{KeepSetting, SettingChange, SettingWhen, SettingsOutcome};
use crate::approval::desk::said;
use crate::approval::{cannot_be_seen, SETTINGS_TOOL};
use crate::conversation::ConversationBuilder;
use crate::error::ActonAIError;
use crate::facade::roster::RosterView;
use crate::facade::ActonAI;
use crate::llm::{AskThinking, ReasoningEffort, ThinkingDefault, ThinkingLearned};
use crate::messages::ToolDefinition;
use crate::providers::ProviderLocation;
use crate::secrets::SecretSource;
use crate::tools::{PersonSaid, ToolError, ToolExecutionFuture, ToolExecutorTrait};
use crate::types::ProposalId;

mod parts;

pub use parts::{proposal_parts, ProposalPart, ProposalParts};

/// How long the proposals actor has to answer a read. It asks the
/// configuration keeper, which answers from memory.
const READ_REPLY: Duration = Duration::from_secs(5);

/// How long a person has to answer a proposal: as long as they like, as
/// for a call that waits for their yes.
pub(crate) const PERSON_REPLY: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// How often an open question checks that its asker is still there.
const ASKER_CHECK: Duration = Duration::from_secs(5);

/// The longest reason a person is asked to read, in characters. The tool
/// asks for one short sentence.
pub(crate) const REASON_MAX_CHARS: usize = 2000;

/// How much of what a model named is said back to it, in characters.
const SAID_BACK_MAX_CHARS: usize = 120;

/// How every text begins that tells a model of a person's no. A result is
/// known by it.
const SAID_NO: &str = "The person said no to this, so everything stays as it was.";

/// What a model is told when the person said no: this, then either
/// [`NO_MORE`] or what they wrote. [`THEIR_REPLY_FOLLOWS`] takes its place
/// when they wrote something that is their next message.
///
/// Chosen by trying four texts with a live model, ten times each. The
/// others had it tell the person that something else had refused, or that
/// the setting was changed. It is not asked to leave the proposal alone: a
/// repeat is turned away here. A change to it needs a new try.
pub(crate) const DECLINED: &str = "The person said no to this, so everything stays as it was. \
                                   Tell them in one short sentence that you leave it as it is \
                                   because they said no.";

/// What ends the text when the person wrote nothing with their no.
const NO_MORE: &str = " Say no more about it.";

/// What stands between [`DECLINED`] and the person's own words.
const THEY_WROTE: &str = " They wrote: ";

/// What a model is told of a no when what the person wrote with it is their
/// next message.
///
/// Told with [`DECLINED`] to say one sentence and no more, a live model gave
/// no reason at "why?" in 8 tries of 8. With this one it did in 24 replays of
/// 24, and other replies went as before. A change to it needs a new try.
const THEIR_REPLY_FOLLOWS: &str = "The person said no to this, so everything stays as it was. \
                                   Their next message is their reply to your proposal. If it \
                                   asks why, say why you proposed the change.";

/// Stands in a result, and is false, when the tool itself stopped the
/// proposal.
const ASKED: &str = "asked";

/// Holds, in a result, what the person wrote with their no.
const WORDS: &str = "words";

/// What a model is told when it proposes again what was just declined.
pub(crate) const DECLINED_ALREADY: &str = "The person said no to this change a moment ago, so \
                                           they were not asked again. Nothing changed.";

/// What a model is told when it goes on proposing values for a setting
/// the person has said no to twice.
pub(crate) const DECLINED_TWICE: &str = "The person said no to two values for this setting, \
                                         so they were not asked again. Nothing changed. Leave \
                                         it as it is unless they ask for a change.";

/// What the list calls the reasoning effort.
const EFFORT_ROW: &str = "reasoning effort";

/// How many times the person says no to one setting before every value
/// for it is turned away, until they have spoken.
const NOES_PER_SETTING: usize = 2;

/// What the person said no to since they last spoke, by setting and the
/// value they were shown.
#[derive(Debug, Clone)]
pub(crate) struct Noes<S>(Vec<(S, String, Closes)>);

/// Whether a no counts toward closing its setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Closes {
    Yes,
    /// They wrote something with it, which may well ask for another value.
    No,
}

impl<S> Default for Noes<S> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<S: Copy + PartialEq> Noes<S> {
    /// Why the person is not asked about this value again, if they are
    /// not. One value after another is one question after another, so two
    /// noes to a setting close it until the person has spoken.
    pub(crate) fn why_not(&self, setting: S, shown: &str) -> Option<&'static str> {
        let noes = self.0.iter().filter(|(of, ..)| *of == setting);
        if noes.clone().any(|(_, value, _)| value == shown) {
            return Some(DECLINED_ALREADY);
        }
        let bare = noes.filter(|(.., closes)| *closes == Closes::Yes);
        (bare.count() >= NOES_PER_SETTING).then_some(DECLINED_TWICE)
    }

    pub(crate) fn add(&mut self, setting: S, shown: String, closes: Closes) {
        self.0.push((setting, shown, closes));
    }

    /// The person spoke: what they said no to may be asked again.
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

const NOBODY_TO_ASK: &str = "Nobody could be asked, so nothing changed. Tell the person that \
                             you could not ask them here.";

const OWN_COMES_FIRST: &str = "This conversation has a value of its own for the setting, which \
                               comes first, so nothing changed. Tell the person to change it \
                               where they picked it.";

const WITHDRAWN: &str = "The proposal was withdrawn. Nothing changed.";

/// A model's reason as a person is shown it, all of it. One too long to
/// read is an error, which says what the model is told: what a person is
/// asked by is never cut without their knowing.
pub(crate) fn reason_in_full(reason: &str) -> Result<String, String> {
    let plain = on_one_line(reason);
    let chars = plain.chars().count();
    if chars > REASON_MAX_CHARS {
        return Err(format!(
            "The reason is {chars} characters long, more than a person is asked to read. \
             Nothing changed, and they were not asked. Give the reason in one short sentence."
        ));
    }
    Ok(plain)
}

/// What a model named, to say back to it: one line, cut short.
pub(crate) fn said_back(named: &str) -> String {
    let mut plain = on_one_line(named);
    if plain.chars().count() > SAID_BACK_MAX_CHARS {
        plain = plain.chars().take(SAID_BACK_MAX_CHARS - 1).collect();
        plain.push('…');
    }
    plain
}

/// A model's text as one line of printable text, so that it cannot draw a
/// second question, an answer, or anything else a screen would act on.
fn on_one_line(reason: &str) -> String {
    let mut plain = String::new();
    for word in reason
        .split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|word| !word.is_empty())
    {
        if !plain.is_empty() {
            plain.push(' ');
        }
        plain.extend(word.chars().filter(|c| !cannot_be_seen(*c)));
    }
    plain
}

// =============================================================================
// What a front end sees
// =============================================================================

/// A setting a model may propose a change to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Proposable {
    /// How much the model reasons before it answers, for the provider the
    /// conversation is on.
    Effort,
    /// How varied the model's wording is, for the provider the
    /// conversation is on.
    Temperature,
    /// A move of the conversation to another configured provider on this
    /// machine or the person's own network. Never to a hosted one.
    ///
    /// The library cannot move a front end's conversation. The asker
    /// moves it and answers [`ProposalAnswer::Done`].
    Provider,
}

impl Proposable {
    /// What the model calls it, and what the question calls it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Effort => "reasoning effort",
            Self::Temperature => "temperature",
            Self::Provider => "provider",
        }
    }

    /// What the setting does, for a person who wants that and does not
    /// name it. Without it a model promises to do so and changes nothing.
    fn meant(self) -> String {
        match self {
            Self::Effort => {
                "`reasoning_effort`: how much you think. Lower for quicker answers, higher for \
                 deeper ones."
            }
            Self::Temperature => {
                "`temperature`: how varied your answers are. Lower for steadier ones."
            }
            Self::Provider => "`default_provider`: which service answers.",
        }
        .to_string()
    }

    /// What it takes, in the words a wrong value is refused with.
    fn takes(self) -> String {
        match self {
            Self::Effort => format!(
                "one of {}",
                ReasoningEffort::ALL.map(ReasoningEffort::as_str).join(", ")
            ),
            Self::Temperature => {
                let (least, most) = (TEMPERATURE.start(), TEMPERATURE.end());
                format!("a number from {least} to {most}")
            }
            Self::Provider => "the name of a configured provider".to_string(),
        }
    }

    fn named(word: &str) -> Option<Self> {
        match word {
            "effort" | "reasoning effort" | "reasoning_effort" => Some(Self::Effort),
            "temperature" => Some(Self::Temperature),
            "provider" | "default_provider" => Some(Self::Provider),
            _ => None,
        }
    }
}

/// A model's proposal, sent to the asker to put in front of a person.
///
/// Answer with a [`ProposalAnswered`], through the reply envelope or to
/// [`StartedSettingsTool::proposals`]. Nothing has changed when this
/// arrives, and nothing changes unless the answer says so.
///
/// Every field but `reason` is the library's own text. `reason` is the
/// model's, made one printable line and otherwise all of it: show it as the
/// model's words, never as part of the question. It can take up to 2,000
/// characters. Where you have no room for that, [`parts`](Self::parts)
/// shortens it and says so.
#[acton_message]
#[derive(PartialEq)]
#[non_exhaustive]
pub struct ProposeSetting {
    /// Names the proposal in the answer.
    pub id: ProposalId,
    /// Which setting.
    pub setting: Proposable,
    /// What a list calls the setting.
    pub name: &'static str,
    /// The provider the setting belongs to, for one kept under a provider.
    pub provider: Option<String>,
    /// Its key in the configuration, as
    /// [`SettingChange`](super::SettingChange) takes it.
    pub key: Vec<String>,
    /// The value in force. `None` when nothing sets it.
    pub value_now: Option<toml::Value>,
    /// The value proposed.
    pub value: toml::Value,
    /// The value in force, as a list shows it.
    pub shown_now: String,
    /// The value proposed, as a list shows it.
    pub shown: String,
    /// Why, in the model's words.
    pub reason: String,
    /// Whether [`ProposalAnswer::Keep`] may be
    /// [`KeepSetting::Saved`]: the runtime has a file to write to, and the
    /// setting is one that is kept in it.
    pub can_save: bool,
    /// Whether the value in force is one the conversation holds itself, as
    /// [`ConversationOn`] said. It comes before the setting's, so only the
    /// front end can change it: do so and answer
    /// [`ProposalAnswer::Done`]. [`ProposalAnswer::Keep`] is refused.
    pub conversations_own: bool,
    /// Where a yes sends the whole conversation with the next message, when
    /// that is another machine than now: one on the person's own network.
    /// Name it in the question. `None` when it stays where it is, or comes
    /// to this machine.
    pub goes_to: Option<ProviderLocation>,
}

impl ProposeSetting {
    /// A proposal to give `setting` this value, with nothing else said of it.
    /// The library makes the ones a person is asked about; a front end can
    /// for its own tests, and fill in the fields it shows.
    #[must_use]
    pub fn new(setting: Proposable, value: impl Into<toml::Value>) -> Self {
        let value = value.into();
        Self {
            id: ProposalId::new(),
            setting,
            name: setting.name(),
            provider: None,
            key: Vec::new(),
            value_now: None,
            shown_now: String::new(),
            shown: value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_string),
            value,
            reason: String::new(),
            can_save: false,
            conversations_own: false,
            goes_to: None,
        }
    }
}

/// What became of a proposal in front of a person.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProposalAnswer {
    /// The person said no.
    Declined,
    /// The person said yes and the front end has made the change itself.
    /// The only yes for [`Proposable::Provider`], and for a value the
    /// conversation holds itself.
    Done {
        /// Whether it was saved as the default.
        saved: bool,
    },
    /// The person said yes: the library makes the change, through the
    /// configuration keeper, as [`Caller::Model`](super::Caller). It is
    /// made only if the setting is still at the value the person was
    /// shown. It counts from the provider's next request, unless the
    /// conversation or the prompt sets a value of its own, which comes
    /// first.
    Keep(KeepSetting),
    /// The question was taken away without an answer: the screen closed,
    /// or the front end has no person to ask just now. Not a no.
    Withdrawn,
}

/// The asker's answer to a [`ProposeSetting`].
#[acton_message]
#[non_exhaustive]
pub struct ProposalAnswered {
    /// The proposal it answers.
    pub id: ProposalId,
    /// What the person decided.
    pub answer: ProposalAnswer,
    /// What they wrote with a no, for the model to act on. It counts with
    /// [`ProposalAnswer::Declined`] alone.
    pub words: Option<String>,
    /// Whether the front end adds the words to the turn itself. See
    /// [`saying_next`](Self::saying_next).
    pub words_go_next: bool,
}

impl ProposalAnswered {
    /// The answer to the proposal `id` names.
    #[must_use]
    pub const fn new(id: ProposalId, answer: ProposalAnswer) -> Self {
        Self {
            id,
            answer,
            words: None,
            words_go_next: false,
        }
    }

    /// Adds what the person wrote with their no. It reaches the model as
    /// [`Answered::saying`](crate::approval::desk::Answered::saying) says.
    #[must_use]
    pub fn saying(mut self, words: impl Into<String>) -> Self {
        self.words = Some(words.into());
        self
    }

    /// The same, for a front end that adds the words to the running turn as
    /// the person's next message. A model acts on them there, and seldom
    /// when it reads them in a tool's result.
    ///
    /// The tool's result leaves the words to that message. The asker gets
    /// them back cleaned, in a [`SaidWithNo`], and before the call has its
    /// result. So a turn begun with
    /// [`TurnOptions::add_from`](crate::conversation::TurnOptions::add_from)
    /// takes them in at its next pause.
    #[must_use]
    pub fn saying_next(self, words: impl Into<String>) -> Self {
        Self {
            words_go_next: true,
            ..self.saying(words)
        }
    }
}

/// Sent to the asker: what the person wrote with their no, without the keys
/// of any provider, to be the next message of the turn. It follows
/// [`ProposalAnswered::saying_next`].
#[acton_message]
#[non_exhaustive]
pub struct SaidWithNo {
    /// The proposal they said no to.
    pub id: ProposalId,
    /// Their words.
    pub words: String,
}

/// Sent to the asker when a proposal is no longer open: the turn that
/// made it was cancelled. Take the question down. An answer sent
/// afterwards changes nothing.
#[acton_message]
#[non_exhaustive]
pub struct ProposalWithdrawn {
    /// The proposal that was withdrawn.
    pub id: ProposalId,
}

/// Sent to the asker now and then while a proposal is open, to find out
/// whether it is still there. An asker does nothing with it.
#[acton_message]
#[non_exhaustive]
pub struct ProposalStillOpen {
    /// The open proposal.
    pub id: ProposalId,
}

/// Tells the proposals actor that the person sent a message. What they
/// said no to may be proposed again.
#[acton_message]
#[derive(Default)]
pub struct PersonSpoke;

/// Tells the proposals actor which provider the conversation is on, and
/// which values it holds itself.
///
/// Reasoning effort and temperature are kept per provider, so the provider
/// decides which entry a proposal for one is about. A front end can also
/// send a value of the conversation's own with each message, as
/// [`SamplingParams`](crate::llm::SamplingParams), and that one comes
/// before the provider's. Name it here, or the model is told a value that
/// is not in force.
///
/// Each message states all of it: a value it does not name is the
/// setting's own again. Send one whenever any of it changes. Until the
/// first, the runtime's default provider is assumed, with nothing of the
/// conversation's own.
///
/// ```rust
/// use acton_ai::config::tool::ConversationOn;
///
/// let picked = Some("high");
/// let now = ConversationOn::provider("local").effort(picked).temperature(None);
/// assert_eq!(now.effort.as_deref(), Some("high"));
/// ```
#[acton_message]
#[derive(Default)]
#[non_exhaustive]
pub struct ConversationOn {
    /// The provider's name in the configuration.
    pub provider: String,
    /// The reasoning effort the conversation sends itself, as the
    /// configuration spells it.
    pub effort: Option<String>,
    /// The temperature the conversation sends itself.
    pub temperature: Option<f64>,
}

impl ConversationOn {
    /// The conversation is on `provider` and holds no value itself.
    #[must_use]
    pub fn provider(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            effort: None,
            temperature: None,
        }
    }

    /// The conversation sends this reasoning effort. `None` is the
    /// setting's own.
    #[must_use]
    pub fn effort(mut self, effort: Option<&str>) -> Self {
        self.effort = effort.map(str::to_string);
        self
    }

    /// The conversation sends this temperature. `None` is the setting's
    /// own.
    #[must_use]
    pub const fn temperature(mut self, temperature: Option<f64>) -> Self {
        self.temperature = temperature;
        self
    }

    /// The value the conversation holds itself for this setting, with how
    /// a list shows it.
    fn own(&self, setting: Proposable) -> Option<(toml::Value, String)> {
        match setting {
            Proposable::Effort => {
                let effort = self.effort.clone()?;
                Some((toml::Value::String(effort.clone()), effort))
            }
            Proposable::Temperature => {
                let temperature = self.temperature?;
                Some((toml::Value::Float(temperature), number(temperature)))
            }
            Proposable::Provider => None,
        }
    }

    /// Takes a value the front end has put in force.
    fn take(&mut self, judged: &Judged) {
        match judged.setting {
            Proposable::Provider => self.provider.clone_from(&judged.shown),
            Proposable::Effort if judged.conversations_own => {
                self.effort = judged.value.as_str().map(str::to_string);
            }
            Proposable::Temperature if judged.conversations_own => {
                self.temperature = judged.value.as_float();
            }
            Proposable::Effort | Proposable::Temperature => {}
        }
    }
}

/// A change a model asked for that nobody was asked about, because it is
/// the person's own to make. Given to [`SettingsTool::for_the_person`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Unasked {
    /// The setting as the model named it, made one printable line.
    pub setting: String,
    /// The value it asked for, made one printable line.
    pub value: String,
    /// The setting's key in the configuration, when the name is one the
    /// list knows.
    pub key: Option<Vec<String>>,
}

type HowToChange = dyn Fn(&Unasked) -> String + Send + Sync;

/// Words for the model, given by the front end.
#[derive(Clone)]
struct Words(Arc<HowToChange>);

impl fmt::Debug for Words {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Words")
    }
}

impl Default for Words {
    fn default() -> Self {
        Self(Arc::new(|_| {
            "Tell them to change it in this application's settings.".to_string()
        }))
    }
}

/// Builds the settings tool for one runtime.
///
/// Without an asker the tool only reads. A complete asker, here one that
/// hands the question to a screen and answers for it when it is told what
/// the person pressed:
///
/// ```rust,no_run
/// use acton_ai::config::tool::{
///     PersonSpoke, ProposalAnswer, ProposalAnswered, ProposalWithdrawn, ProposeSetting,
///     SettingsTool,
/// };
/// use acton_ai::config::KeepSetting;
/// use acton_ai::prelude::*;
/// use acton_ai::types::ProposalId;
///
/// /// The card on the screen: one open question, and whom to answer.
/// #[acton_actor]
/// struct Card {
///     open: Option<(ProposalId, OutboundEnvelope)>,
/// }
///
/// /// The person pressed a button on the card. `None` is no.
/// #[acton_message]
/// struct Pressed(Option<KeepSetting>);
///
/// # async fn example(ai: ActonAI) -> Result<(), ActonAIError> {
/// let mut runtime = ai.runtime().clone();
/// let mut card = runtime.new_actor::<Card>();
/// card.mutate_on_sync::<ProposeSetting>(|actor, ctx| {
///     let asked = ctx.message();
///     println!(
///         "The model asks to change the {} from {} to {}. It says: \"{}\"",
///         asked.name, asked.shown_now, asked.shown, asked.reason
///     );
///     actor.model.open = Some((asked.id.clone(), ctx.reply_envelope()));
/// });
/// card.mutate_on::<Pressed>(|actor, ctx| {
///     let answer = match ctx.message().0 {
///         Some(keep) => ProposalAnswer::Keep(keep),
///         None => ProposalAnswer::Declined,
///     };
///     let open = actor.model.open.take();
///     Reply::pending(async move {
///         if let Some((id, tool)) = open {
///             tool.send(ProposalAnswered::new(id, answer)).await;
///         }
///     })
/// });
/// card.mutate_on_sync::<ProposalWithdrawn>(|actor, ctx| {
///     // The turn was cancelled: take the card down.
///     actor.model.open.take_if(|(id, _)| *id == ctx.message().id);
/// });
/// let card = card.start().await;
///
/// let tool = SettingsTool::for_runtime(&ai).asker(card).start().await;
/// let conversation = tool.install(ai.conversation())?.build().await;
///
/// // With every message the person sends, so that what they said no to
/// // may be proposed again. Without it a no lasts for the whole chat.
/// tool.proposals().send(PersonSpoke).await;
/// conversation.send("Be more consistent, please.").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
#[must_use = "the tool does nothing until it is started and installed"]
pub struct SettingsTool {
    runtime: ActonAI,
    asker: Option<Asker>,
    may: Vec<Proposable>,
    words: Words,
    how: Option<String>,
    app: Option<String>,
    also: Vec<(String, String)>,
    check_asker_every: Duration,
}

impl SettingsTool {
    /// A tool that answers from `runtime`'s configuration keeper.
    pub fn for_runtime(runtime: &ActonAI) -> Self {
        Self {
            runtime: runtime.clone(),
            asker: None,
            may: vec![Proposable::Effort, Proposable::Temperature],
            words: Words::default(),
            how: None,
            app: None,
            also: Vec::new(),
            check_asker_every: ASKER_CHECK,
        }
    }

    /// The actor that puts a proposal in front of a person. It handles
    /// [`ProposeSetting`] and [`ProposalWithdrawn`], and sends a
    /// [`ProposalAnswered`] back.
    ///
    /// A plain handle names one run of an actor. For an asker that a
    /// supervisor starts again, give its [`SupervisedChild`]: the next
    /// proposal then goes to the one that runs now. A question that was
    /// open when the asker ended is closed, and the model is told that
    /// nobody could be asked.
    pub fn asker(mut self, asker: impl Into<Asker>) -> Self {
        self.asker = Some(asker.into());
        self
    }

    /// The settings a model may propose a change to. Reasoning effort and
    /// temperature unless this says otherwise.
    ///
    /// The configuration keeper has a list of its own for
    /// [`Caller::Model`](super::Caller), which this cannot widen.
    pub fn may_propose(mut self, settings: impl IntoIterator<Item = Proposable>) -> Self {
        self.may = settings.into_iter().collect();
        self
    }

    /// What the model is to tell the person about a change that is theirs
    /// to make: where in this front end they make it. One sentence, such
    /// as "Tell them to open Settings and change it under Safety."
    pub fn for_the_person(
        mut self,
        words: impl Fn(&Unasked) -> String + Send + Sync + 'static,
    ) -> Self {
        self.words = Words(Arc::new(words));
        self
    }

    /// What the model is told with the list about how a person changes a
    /// setting in this front end, such as "The person changes one under
    /// Settings." It reads this before anybody asks for a change, and
    /// [`for_the_person`](Self::for_the_person) once somebody has.
    pub fn how_to_change(mut self, words: impl Into<String>) -> Self {
        self.how = Some(words.into());
        self
    }

    /// What people call this application. A model that is asked about its
    /// settings by that name then knows that this is the tool for them.
    pub fn of_app(mut self, name: impl Into<String>) -> Self {
        self.app = Some(name.into());
        self
    }

    /// A row of the front end's own that the model is told with the
    /// settings: the name of the open chat, say. Never a credential.
    pub fn also_tell(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.also.push((name.into(), value.into()));
        self
    }

    /// How often an open question checks that its asker is still there.
    #[cfg(test)]
    pub(crate) fn check_asker_every(mut self, every: Duration) -> Self {
        self.check_asker_every = every;
        self
    }

    /// Starts the actor that holds the rules, and returns the tool.
    pub async fn start(self) -> StartedSettingsTool {
        let places = self
            .runtime
            .providers()
            .into_iter()
            .map(|provider| (provider.name, provider.location))
            .collect();
        let may = if self.asker.is_some() {
            self.may
        } else {
            Vec::new()
        };
        let mut runtime = self.runtime.runtime().clone();
        let mut builder =
            runtime.new_actor_with_name::<SettingProposals>("setting_proposals".to_string());
        builder.model = SettingProposals {
            keeper: Some(self.runtime.config_keeper().clone()),
            asker: self.asker,
            may: may.clone(),
            places,
            roster: Some(self.runtime.inner.roster.clone()),
            shown: HashMap::new(),
            on: ConversationOn::provider(self.runtime.default_provider_name()),
            words: self.words,
            how: self.how,
            also: self.also,
            secrets: self.runtime.secret_source(),
            check_asker_every: self.check_asker_every,
            declined: Noes::default(),
            open: None,
            reading: Vec::new(),
            stopping: watch::Sender::new(()),
        };
        handlers(&mut builder);
        builder.after_start(|actor| {
            let me = actor.handle().clone();
            Reply::pending(async move { me.send(LearnThinking).await })
        });
        StartedSettingsTool {
            proposals: builder.start().await,
            may,
            app: self.app,
        }
    }
}

/// An actor the library asks something: the one [`SettingsTool::asker`]
/// names, [`TurnOptions::add_from`](crate::conversation::TurnOptions::add_from),
/// `PicturesConfig::in_folder`
/// or [`OpenSession::with_instructions`](crate::session::sessions::OpenSession::with_instructions).
/// An [`ActorHandle`], or a [`SupervisedChild`] for an actor that may be
/// started again.
#[derive(Debug, Clone)]
pub struct Asker(Reached);

/// How an asker is reached.
#[derive(Debug, Clone)]
enum Reached {
    Plain(ActorHandle),
    Child(SupervisedChild),
    Supervisor(SupervisedChild<Supervising>),
    /// An open chat, which says itself who that is, and for how long.
    Chat,
}

impl Asker {
    /// Whoever is there to answer in the open chat that is given the tool,
    /// with
    /// [`OpenSession::with_settings_tool`](crate::session::sessions::OpenSession::with_settings_tool).
    /// Its conversation, and so the tool, has to be there before the chat
    /// is.
    #[must_use]
    pub const fn of_the_chat() -> Self {
        Self(Reached::Chat)
    }

    /// The asker that runs now, or `None` while a supervised one is down.
    pub(crate) fn current(&self) -> Option<ActorHandle> {
        match &self.0 {
            Reached::Plain(asker) => Some(asker.clone()),
            Reached::Child(child) => child.status().handle().cloned(),
            Reached::Supervisor(child) => child.status().handle().cloned(),
            Reached::Chat => None,
        }
    }

    /// Asks whoever runs now, and waits no longer than `limit`. A
    /// supervised one that ends before it answers is asked again once its
    /// supervisor has started it again, so ask only what may be asked
    /// twice.
    pub(crate) async fn ask<Q>(&self, question: Q, limit: Duration) -> Result<Q::Response, AskError>
    where
        Q: Request + Clone,
    {
        let asked = async {
            match &self.0 {
                Reached::Plain(asker) => asker.ask_with_timeout(question, limit).await,
                Reached::Child(child) => ask_child(child.clone(), &question, limit).await,
                Reached::Supervisor(child) => ask_child(child.clone(), &question, limit).await,
                Reached::Chat => Err(AskError::Undeliverable),
            }
        };
        runtime::time::timeout(limit, asked)
            .await
            .unwrap_or(Err(AskError::TimedOut { after: limit }))
    }
}

/// Asks one incarnation after another until one answers, or its supervisor
/// has given up.
async fn ask_child<Q, R>(
    mut child: SupervisedChild<R>,
    question: &Q,
    limit: Duration,
) -> Result<Q::Response, AskError>
where
    Q: Request + Clone,
    R: ActorRole,
{
    let mut from = RestartGeneration::FIRST;
    loop {
        let there = child
            .wait_for(|status| {
                (status.generation() >= from && status.handle().is_some())
                    || status.state().is_terminal()
            })
            .await;
        let Ok(there) = there else {
            return Err(AskError::Undeliverable);
        };
        let Some(asker) = there.handle().filter(|_| !there.state().is_terminal()) else {
            return Err(AskError::Undeliverable);
        };
        match asker.ask_with_timeout(question.clone(), limit).await {
            Ok(answer) => return Ok(answer),
            Err(late @ AskError::TimedOut { .. }) => return Err(late),
            // It ended. The next one is asked, never the same one again.
            Err(_) => from = there.generation().next(),
        }
    }
}

impl From<ActorHandle> for Asker {
    fn from(asker: ActorHandle) -> Self {
        Self(Reached::Plain(asker))
    }
}

impl From<&ActorHandle> for Asker {
    fn from(asker: &ActorHandle) -> Self {
        asker.clone().into()
    }
}

impl From<SupervisedChild> for Asker {
    fn from(asker: SupervisedChild) -> Self {
        Self(Reached::Child(asker))
    }
}

impl From<SupervisedChild<Supervising>> for Asker {
    fn from(asker: SupervisedChild<Supervising>) -> Self {
        Self(Reached::Supervisor(asker))
    }
}

/// The settings tool, with its rules running.
#[derive(Debug, Clone)]
pub struct StartedSettingsTool {
    proposals: ActorHandle,
    /// What the model may propose. Empty without an asker.
    may: Vec<Proposable>,
    app: Option<String>,
}

impl StartedSettingsTool {
    /// Gives `builder`'s conversation the tool.
    ///
    /// # Errors
    ///
    /// When the conversation already has a tool of this name.
    pub fn install(
        &self,
        builder: ConversationBuilder,
    ) -> Result<ConversationBuilder, ActonAIError> {
        builder.with_tool_executor(self.definition(), self.executor())
    }

    /// The tool as a model is told about it, for a front end that
    /// registers tools itself.
    #[must_use]
    pub fn definition(&self) -> ToolDefinition {
        definition(&self.may, self.app.as_deref())
    }

    /// What runs when the model calls the tool.
    #[must_use]
    pub fn executor(&self) -> impl ToolExecutorTrait + 'static {
        Executor {
            proposals: self.proposals.clone(),
        }
    }

    /// The actor that holds the rules. Send it [`PersonSpoke`] when the
    /// person sends a message, [`ConversationOn`] when the conversation
    /// moves to another provider, and a [`ProposalAnswered`] when the
    /// asker did not keep the reply envelope.
    #[must_use]
    pub const fn proposals(&self) -> &ActorHandle {
        &self.proposals
    }

    /// Stops the actor. An open question is withdrawn.
    pub async fn stop(&self) {
        if let Err(error) = self.proposals.stop().await {
            tracing::debug!(%error, "the setting proposals actor did not stop cleanly");
        }
    }
}

/// Whether `tool` is the settings tool, offered so that a model can propose
/// a change with it.
pub(crate) fn may_propose_with(tool: &ToolDefinition) -> bool {
    tool.name == SETTINGS_TOOL && tool.input_schema["properties"].get("propose").is_some()
}

/// The tool as the model is told about it. The settings it may propose
/// are named one by one: a model asked to change one that is not named
/// does not call the tool.
///
/// A wish in a person's own words, such as for quicker answers, was met
/// with a promise and no call until the text began with when to propose and
/// the schema said what each setting does and takes. This wording was
/// chosen by trying four with a live model: a change to it needs a new try.
fn definition(may: &[Proposable], app: Option<&str>) -> ToolDefinition {
    let whose = app.map_or_else(
        || "this application's own settings".to_string(),
        |app| format!("the settings of {app}, the application you run in"),
    );
    let look = format!(
        "Look up {whose}: the config file in use, provider, model, approval mode, sandbox and \
         the rest, each with where its value came from. Use it for any question \
         about them instead of searching for files: a config file in the workspace may not be \
         the one in use."
    );
    let description = if may.is_empty() {
        look
    } else {
        format!(
            "Call this with `propose` when the person wants you to work differently from now \
             on, such as quicker or steadier. It asks them to change your {}. A promise in \
             words changes nothing. Not for a wish about one task. For any other setting, such \
             as the sandbox, call it with `propose` too: it tells you what to tell them. {look}",
            one_of(may, |setting| setting.name().to_string())
        )
    };
    let mut properties = json!({});
    if !may.is_empty() {
        properties = json!({
            "propose": {
                "type": "object",
                "description": "Leave out to read. The person is asked and may say no.",
                "properties": {
                    "setting": {"type": "string", "description": meanings(may)},
                    "value": {"type": "string", "description": values(may)},
                    "reason": {"type": "string", "description": "One short sentence."}
                },
                "required": ["setting", "value", "reason"]
            }
        });
    }
    ToolDefinition {
        name: SETTINGS_TOOL.to_string(),
        description,
        input_schema: json!({
            "type": "object",
            "properties": properties,
            "required": []
        }),
        // A proposal asks a person something, so a call is not repeated
        // for free and two are not put to them side by side.
        idempotent: false,
        parallel: false,
    }
}

/// What `say` says of each of `may`, as a sentence lists them: `a, b or c`.
fn one_of(may: &[Proposable], say: impl Fn(Proposable) -> String) -> String {
    let said: Vec<String> = may.iter().copied().map(say).collect();
    match said.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        [first @ .., last] => format!("{} or {last}", first.join(", ")),
    }
}

/// What `value` may be for each of `may`, from what the settings take.
fn values(may: &[Proposable]) -> String {
    let takes: Vec<String> = may
        .iter()
        .map(|setting| format!("{}: {}.", setting.name(), setting.takes()))
        .collect();
    takes.join(" ")
}

/// What each of `may` is for, so that a wish finds its setting.
fn meanings(may: &[Proposable]) -> String {
    let meant: Vec<String> = may.iter().map(|setting| setting.meant()).collect();
    format!("Its `name` in the list. {}", meant.join(" "))
}

#[derive(Debug)]
struct Executor {
    proposals: ActorHandle,
}

impl ToolExecutorTrait for Executor {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let proposals = self.proposals.clone();
        Box::pin(async move {
            let failed = |what: &str, error: &dyn fmt::Display| {
                ToolError::execution_failed(SETTINGS_TOOL, format!("{what}: {error}"))
            };
            if let Some(asked) = proposal_in(&args) {
                let (named, value, reason) = asked?;
                // Held until the answer is here. A cancelled turn drops
                // this future, which closes the leash and withdraws the
                // question.
                let (_held, leash) = watch::channel(());
                let outcome = proposals
                    .ask_with_timeout(
                        Propose {
                            named,
                            value,
                            reason,
                            leash,
                        },
                        PERSON_REPLY,
                    )
                    .await
                    .map_err(|error| failed("the proposal could not be made", &error))?;
                return Ok(outcome.into_result());
            }
            let told = proposals
                .ask_with_timeout(Read, READ_REPLY)
                .await
                .map_err(|error| failed("the settings could not be read", &error))?;
            Ok(told.0)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        proposal_in(args).map_or(Ok(()), |asked| asked.map(|_| ()))
    }

    /// A proposal waits for the person, for as long as they take. A read
    /// is answered from memory and keeps the turn's limit.
    fn waits_for_person(&self, args: &Value) -> bool {
        proposal_in(args).is_some()
    }

    fn person_said(&self, result: &Value) -> Option<PersonSaid> {
        said_in(result)
    }

    /// The person's no, which a live model took for a failure more often as
    /// JSON than as plain words. What else a result holds for the record is
    /// not the model's to read.
    fn in_words(&self, result: &Value) -> Option<String> {
        let answer = result.get("answer")?.as_str()?;
        if answer.starts_with(SAID_NO) {
            return Some(answer.to_string());
        }
        result.get(ASKED)?;
        Some(json!({ "changed": result.get("changed"), "answer": answer }).to_string())
    }
}

/// What the person said to a proposal, from what the model was told of it.
/// A no they gave a moment ago stands for a proposal they were not asked
/// about again. `None` when nothing was put to them, or they agreed to what
/// could not be done.
fn said_in(result: &Value) -> Option<PersonSaid> {
    let answer = result.get("answer")?.as_str()?;
    if result.get("changed") == Some(&Value::Bool(true)) {
        return Some(PersonSaid::Yes);
    }
    if [WITHDRAWN, NOBODY_TO_ASK].contains(&answer) {
        return Some(PersonSaid::Nothing);
    }
    if [DECLINED_ALREADY, DECLINED_TWICE].contains(&answer) {
        return Some(PersonSaid::No { words: None });
    }
    if result.get(ASKED) == Some(&Value::Bool(false)) {
        return Some(PersonSaid::NotAsked);
    }
    let words = result.get(WORDS).and_then(Value::as_str);
    answer.starts_with(SAID_NO).then(|| PersonSaid::No {
        words: words.map(ToString::to_string),
    })
}

/// The proposal a call carries, when it carries one: the setting, the
/// value and the reason.
pub(crate) fn proposal_in(args: &Value) -> Option<Result<(String, String, String), ToolError>> {
    let propose = args.get("propose").filter(|propose| !propose.is_null())?;
    let text = |field: &str| match propose.get(field) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        // A number is how a model writes a temperature.
        Some(Value::Number(number)) => Ok(number.to_string()),
        _ => Err(ToolError::validation_failed(
            SETTINGS_TOOL,
            format!("`propose` needs `{field}` as text"),
        )),
    };
    Some((|| Ok((text("setting")?, text("value")?, text("reason")?)))())
}

// =============================================================================
// The actor that holds the rules
// =============================================================================

/// The tool asks for one setting to change.
#[acton_message]
struct Propose {
    named: String,
    value: String,
    reason: String,
    /// Closes when the call is abandoned, as a cancelled turn does.
    leash: watch::Receiver<()>,
}

impl Request for Propose {
    type Response = Proposed;
}

/// What the model is told became of its proposal.
#[acton_message]
struct Proposed {
    changed: bool,
    answer: String,
    /// False when the tool itself stopped the proposal.
    asked: bool,
    /// What the person wrote with their no.
    words: Option<String>,
}

impl Proposed {
    fn unchanged(answer: impl Into<String>) -> Self {
        Self {
            changed: false,
            answer: answer.into(),
            asked: true,
            words: None,
        }
    }

    /// A rule of the tool's own stopped it, and the person never saw it.
    fn stopped(why: impl Into<String>) -> Self {
        Self {
            asked: false,
            ..Self::unchanged(why)
        }
    }

    /// The person said no.
    fn declined() -> Self {
        Self::unchanged(format!("{DECLINED}{NO_MORE}"))
    }

    /// The person said no and wrote `words`. With `they_follow` the model
    /// reads those in a message of theirs.
    fn declined_with(words: String, they_follow: bool) -> Self {
        let declined = if they_follow {
            Self::unchanged(THEIR_REPLY_FOLLOWS)
        } else {
            Self::unchanged(format!("{DECLINED}{THEY_WROTE}{words}"))
        };
        Self {
            words: Some(words),
            ..declined
        }
    }

    /// The tool's result.
    fn into_result(self) -> Value {
        let mut result = json!({ "changed": self.changed, "answer": self.answer });
        if !self.asked {
            result[ASKED] = Value::Bool(false);
        }
        if let Some(words) = self.words {
            result[WORDS] = Value::String(words);
        }
        result
    }
}

/// The tool asks for the settings.
#[acton_message]
struct Read;

impl Request for Read {
    type Response = Told;
}

/// The actor is there, and can ask what the first provider's model does.
#[acton_message]
struct LearnThinking;

/// The settings as the model reads them.
#[acton_message]
struct Told(Value);

/// The call that made the open proposal went away.
#[acton_message]
struct Abandoned {
    id: ProposalId,
}

/// Time to see whether the open proposal's asker is still there.
#[acton_message]
struct CheckAsker {
    id: ProposalId,
}

/// A proposal that passed the rules, as the person is asked about it.
#[derive(Debug, Clone)]
struct Judged {
    setting: Proposable,
    name: &'static str,
    provider: Option<String>,
    key: Vec<String>,
    value_now: Option<toml::Value>,
    value: toml::Value,
    shown_now: String,
    shown: String,
    can_save: bool,
    conversations_own: bool,
    goes_to: Option<ProviderLocation>,
}

/// Where an open proposal stands.
#[derive(Debug, Clone)]
enum Stage {
    /// The keeper is asked for the list, to judge the proposal by.
    Judging,
    /// The asker has the question. The handle is the one it was sent to:
    /// an asker that was started again since knows nothing of it.
    Asking(Judged, ActorHandle),
    /// The keeper is asked to make the change.
    Changing(Judged, KeepSetting),
}

#[derive(Debug)]
struct Open {
    id: ProposalId,
    named: String,
    value: String,
    reason: String,
    stage: Stage,
    /// Who is told what became of it: the tool call that proposed it.
    reply: OutboundEnvelope,
    leash: watch::Receiver<()>,
}

#[acton_actor]
struct SettingProposals {
    keeper: Option<ActorHandle>,
    asker: Option<Asker>,
    may: Vec<Proposable>,
    /// Where each provider sends a conversation.
    places: HashMap<String, ProviderLocation>,
    /// The providers that run, for what their servers say of their models.
    roster: Option<RosterView>,
    /// What the servers of local providers showed when asked for it alone,
    /// and how often each was asked.
    shown: HashMap<String, (u8, Option<ThinkingDefault>)>,
    /// The provider the conversation is on, and what it holds itself.
    on: ConversationOn,
    words: Words,
    how: Option<String>,
    also: Vec<(String, String)>,
    /// Asked for what the person's words are cleaned of, each time.
    secrets: SecretSource,
    check_asker_every: Duration,
    /// What the person said no to since they last spoke.
    declined: Noes<Proposable>,
    open: Option<Open>,
    /// The reads waiting for the keeper's list.
    reading: Vec<OutboundEnvelope>,
    /// Tells the tasks that watch a call that this actor is stopping.
    stopping: watch::Sender<()>,
}

/// Why nobody is asked about a proposal.
enum Unjudged {
    /// Something the model can put right, or should know.
    Say(String),
    /// The change is the person's own to make.
    ThePersons(Option<Vec<String>>),
}

impl SettingProposals {
    /// What the model is told about a change that is the person's to make.
    fn for_the_person(&self, named: &str, value: &str, key: Option<Vec<String>>) -> String {
        let unasked = Unasked {
            setting: said_back(named),
            value: said_back(value),
            key,
        };
        format!(
            "Only the person can change this, and they were not asked. Nothing changed. {}",
            (self.words.0)(&unasked)
        )
    }

    /// The entries that are about the conversation's provider or about no
    /// provider at all.
    fn in_view<'a>(&'a self, list: &'a SettingsList) -> impl Iterator<Item = &'a SettingEntry> {
        list.entries.iter().filter(|entry| {
            entry
                .provider
                .as_ref()
                .is_none_or(|provider| provider.name == self.on.provider)
        })
    }

    /// Judges a proposal by the list as it stands.
    fn judge(&self, list: &SettingsList, named: &str, value: &str) -> Result<Judged, Unjudged> {
        let word = named.trim().to_ascii_lowercase();
        let Some(setting) = Proposable::named(&word) else {
            let known = self
                .in_view(list)
                .find(|entry| entry.name.eq_ignore_ascii_case(&word) || entry.key.join(".") == word)
                .map(|entry| entry.key.clone());
            return Err(match known {
                Some(key) => Unjudged::ThePersons(Some(key)),
                None => Unjudged::Say(format!(
                    "No setting is called `{}`. Nothing changed. Call this tool with no \
                     arguments for the list.",
                    said_back(named)
                )),
            });
        };
        let entry = match setting {
            Proposable::Effort => list.of_provider(&self.on.provider, "reasoning_effort"),
            Proposable::Temperature => list.of_provider(&self.on.provider, "temperature"),
            Proposable::Provider => list.get("default_provider"),
        };
        let Some(entry) = entry else {
            return Err(Unjudged::ThePersons(None));
        };
        let key = entry.key.clone();
        if !self.may.contains(&setting) {
            return Err(Unjudged::ThePersons(Some(key)));
        }
        if let SettingKind::Fixed { why } = &entry.kind {
            return Err(Unjudged::Say(format!("{why} Nothing changed.")));
        }
        let (value, shown) = match read_as(&entry.kind, value) {
            Ok(read) => read,
            Err(takes) => {
                return Err(Unjudged::Say(format!(
                    "`{}` takes {takes}. Nothing changed.",
                    setting.name()
                )))
            }
        };
        let own = self.on.own(setting);
        let conversations_own = own.is_some();
        let (value_now, shown_now) = match (setting, own) {
            // Where the conversation is, which is not always the default.
            (Proposable::Provider, _) => (
                Some(toml::Value::String(self.on.provider.clone())),
                self.on.provider.clone(),
            ),
            (_, Some((value, shown))) => (Some(value), shown),
            (_, None) => (entry.value.clone(), entry.shown.clone()),
        };
        if value_now.as_ref().is_some_and(|now| same(now, &value)) {
            return Err(Unjudged::Say(format!(
                "The {} is already {shown}. Nothing changed.",
                setting.name()
            )));
        }
        let allowed = match setting {
            // Never to a provider that sends the conversation elsewhere.
            Proposable::Provider => value.as_str().is_some_and(|name| self.is_near(name)),
            Proposable::Effort | Proposable::Temperature => model_may_propose(&key),
        };
        if !allowed {
            return Err(Unjudged::ThePersons(Some(key)));
        }
        if let Some(why) = self.declined.why_not(setting, &shown) {
            return Err(Unjudged::Say(why.to_string()));
        }
        if setting == Proposable::Effort {
            let now = value_now
                .as_ref()
                .and_then(|now| now.clone().try_into().ok());
            self.check_effort(&value, now).map_err(Unjudged::Say)?;
        }
        let goes_to = match setting {
            Proposable::Provider => value.as_str().and_then(|name| self.sent_elsewhere(name)),
            Proposable::Effort | Proposable::Temperature => None,
        };
        Ok(Judged {
            setting,
            goes_to,
            name: setting.name(),
            provider: entry
                .provider
                .as_ref()
                .map(|provider| provider.name.clone()),
            key,
            value_now,
            value,
            shown_now,
            shown,
            // A provider is where the conversation goes. The person makes
            // one the default themselves.
            can_save: setting != Proposable::Provider && !conversations_own && list.file.is_some(),
            conversations_own,
        })
    }

    /// Whether the provider `name` keeps a conversation on this machine or
    /// the person's own network. The model may propose no other.
    fn is_near(&self, name: &str) -> bool {
        matches!(
            self.places.get(name),
            Some(ProviderLocation::ThisMachine | ProviderLocation::PrivateNetwork { .. })
        )
    }

    /// Where the provider `name` would send the conversation, when that is
    /// neither where it goes now nor this machine.
    fn sent_elsewhere(&self, name: &str) -> Option<ProviderLocation> {
        let place = self.places.get(name)?;
        let stays = *place == ProviderLocation::ThisMachine
            || self.places.get(&self.on.provider) == Some(place);
        (!stays).then(|| place.clone())
    }

    /// What the server of the conversation's provider says its model does
    /// unasked.
    fn thinking(&self) -> Option<ThinkingDefault> {
        let name = &self.on.provider;
        let told = self.roster.as_ref().and_then(|roster| roster.get(name));
        told.and_then(|running| running.facts.thinking.clone())
            .or_else(|| self.shown.get(name)?.1.clone())
    }

    /// Whether another effort would do what the model means by it. The
    /// error is what the model is told.
    fn check_effort(
        &self,
        value: &toml::Value,
        now: Option<ReasoningEffort>,
    ) -> Result<(), String> {
        let running = self
            .roster
            .as_ref()
            .and_then(|roster| roster.get(&self.on.provider));
        let (Some(running), Ok(asked)) = (running, value.clone().try_into::<ReasoningEffort>())
        else {
            return Ok(());
        };
        let thinking = self.thinking();
        let known = effort_proposal::Thinking {
            levels: &running.facts.reasoning_efforts,
            default: thinking.as_ref(),
            now,
        };
        effort_proposal::check(asked, known).map_err(|unhelpful| {
            let mut told = format!("{} Nothing changed.", unhelpful.why);
            if unhelpful.least_already {
                told.push_str(" No setting makes its thinking quicker.");
                told.push_str(&self.other_models());
            }
            told
        })
    }

    /// The providers the model could propose in place of a quicker setting.
    /// How fast one is nobody has measured, and the sentence says so.
    fn other_models(&self) -> String {
        if !self.may.contains(&Proposable::Provider) {
            return String::new();
        }
        let mut others: Vec<String> = self
            .places
            .keys()
            .filter(|name| **name != self.on.provider && self.is_near(name))
            .map(|name| format!("`{name}`"))
            .collect();
        if others.is_empty() {
            return String::new();
        }
        others.sort();
        format!(
            " Another provider may answer sooner, but how fast they are is not known: {}. You \
             can propose one as `default_provider`.",
            others.join(", ")
        )
    }

    /// One setting as the model reads it: the conversation's own value
    /// where it holds one, since that is the one in force.
    fn told_of(&self, entry: &SettingEntry) -> Value {
        let mut told = row(entry);
        let own = Proposable::named(entry.name).and_then(|setting| self.on.own(setting));
        if let (Value::Object(map), Some((_, shown))) = (&mut told, own) {
            map.insert("value".to_string(), json!(shown));
            map.insert("from".to_string(), json!("this conversation"));
        } else if entry.name == EFFORT_ROW && entry.value.is_none() {
            let default = self.thinking().and_then(|thinking| thinking.unset);
            if let (Value::Object(map), Some(unset)) = (&mut told, default) {
                map.insert(
                    "when_not_set".to_string(),
                    json!(effort_proposal::told(unset)),
                );
            }
        }
        told
    }

    /// The settings as the model reads them.
    fn told(&self, list: &SettingsList) -> Value {
        let mut settings: Vec<Value> = self
            .in_view(list)
            .map(|entry| self.told_of(entry))
            .collect();
        settings.extend(
            self.also
                .iter()
                .map(|(name, value)| json!({ "name": name, "value": value })),
        );
        let mut propose = if self.asker.is_some() && !self.may.is_empty() {
            format!(
                "You cannot change a setting. Call this tool with `propose` to ask the \
                 person for another {}. For anything else, tell them how to change it \
                 themselves.",
                one_of(&self.may, |setting| setting.name().to_string())
            )
        } else {
            "You cannot change a setting, and nobody can be asked from here. Tell the person \
             how to change it themselves."
                .to_string()
        };
        if let Some(how) = &self.how {
            propose.push(' ');
            propose.push_str(how);
        }
        json!({
            "config_file": match &list.file {
                Some(file) => json!({
                    "path": file.display().to_string(),
                    "exists": list.file_exists,
                    "note": "The file these settings were read from and the one a saved \
                             change is written to. Another config file in the workspace is \
                             not in use.",
                }),
                None => match &list.only_read {
                    Some(file) => json!({
                        "path": file.display().to_string(),
                        "note": "The file these settings were read from. This program never \
                                 writes to it. Nothing is saved.",
                    }),
                    None => json!({
                        "note": "There is no configuration file. Nothing is saved.",
                    }),
                },
            },
            "settings": settings,
            "to_change": propose,
        })
    }
}

/// Reads a model's text as a value of this kind, with how a list shows it.
/// The error is what the kind takes, as the end of "it takes …".
fn read_as(kind: &SettingKind, text: &str) -> Result<(toml::Value, String), String> {
    let text = text.trim();
    let value = match kind {
        SettingKind::Choice(choices) => choices
            .iter()
            .find(|choice| choice.label.eq_ignore_ascii_case(text))
            .map_or_else(
                || toml::Value::String(text.to_string()),
                |choice| choice.value.clone(),
            ),
        SettingKind::Decimal { .. } => text
            .parse::<f64>()
            .ok()
            .filter(|amount| amount.is_finite())
            .map_or_else(|| toml::Value::String(text.to_string()), toml::Value::Float),
        _ => toml::Value::String(text.to_string()),
    };
    match kind.takes(&value) {
        Ok(()) => {}
        Err(Untaken::Takes(what) | Untaken::Fixed(what)) => return Err(what),
    }
    let shown = match (&value, kind) {
        (toml::Value::Float(amount), _) => number(*amount),
        (value, SettingKind::Choice(choices)) => choices
            .iter()
            .find(|choice| &choice.value == value)
            .map_or_else(|| text.to_string(), |choice| choice.label.clone()),
        _ => text.to_string(),
    };
    Ok((value, shown))
}

fn row(entry: &SettingEntry) -> Value {
    let changes = match (&entry.kind, entry.when) {
        (SettingKind::Fixed { why }, _) => why.clone(),
        (_, SettingWhen::AtOnce) => "can change while running".to_string(),
        (_, SettingWhen::NextStart) => "a change counts from the next start".to_string(),
    };
    let mut told = json!({
        "name": entry.name,
        // What the list shows. For an API key that is whether one is set,
        // never the key.
        "value": entry.shown,
        "from": entry.source.shown(),
        "config_key": entry.key.join("."),
        "changes": changes,
    });
    if let (Value::Object(map), Some(next)) = (&mut told, &entry.next) {
        map.insert("at_the_next_start".to_string(), json!(next.shown));
    }
    told
}

type Proposals = ManagedActor<Started, SettingProposals>;

/// How often a server that did not say what its model does unasked is asked
/// for it: it may be loading the model, and may be one that never says.
const THINKING_ASKED: u8 = 3;

/// Asks the server of the conversation's provider what its model does
/// unasked, when nothing is known of it. Nobody waits for the answer. Only
/// a server on this machine or the person's own network is asked.
fn learn_thinking(actor: &mut Proposals) -> Step {
    let name = actor.model.on.provider.clone();
    if !actor.model.is_near(&name) || actor.model.thinking().is_some() {
        return Reply::ready();
    }
    let roster = actor.model.roster.as_ref();
    let Some(running) = roster.and_then(|roster| roster.get(&name)) else {
        return Reply::ready();
    };
    let asked = &mut actor.model.shown.entry(name.clone()).or_default().0;
    if *asked == THINKING_ASKED {
        return Reply::ready();
    }
    *asked += 1;
    let ask = envelope_to(actor, &running.handle);
    Reply::pending(async move { ask.send(AskThinking { name }).await })
}

/// What a handler has left to send once the actor's state is settled.
type Step = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

/// Sends `message` to `to` so that the answer comes back here as a
/// message of its own.
fn envelope_to(actor: &Proposals, to: &ActorHandle) -> OutboundEnvelope {
    actor.handle().create_envelope(Some(to.reply_address()))
}

/// Tells the asker that a proposal which is no longer open was withdrawn,
/// when it had the question.
fn take_down(open: Option<Open>) -> Step {
    let Some(Open {
        id,
        stage: Stage::Asking(_, asker),
        ..
    }) = open
    else {
        return Reply::ready();
    };
    Reply::pending(async move { asker.send(ProposalWithdrawn { id }).await })
}

/// Ends the open proposal, telling the tool call `answer`.
fn close(actor: &mut Proposals, answer: Proposed) -> Step {
    let Some(open) = actor.model.open.take() else {
        return Reply::ready();
    };
    Reply::pending(async move { open.reply.send(answer).await })
}

fn handlers(builder: &mut ManagedActor<Idle, SettingProposals>) {
    builder.mutate_on::<Read>(|actor, ctx| -> Step {
        let Some(keeper) = actor.model.keeper.clone() else {
            return Reply::ready();
        };
        actor.model.reading.push(ctx.reply_envelope());
        let ask = envelope_to(actor, &keeper);
        Reply::pending(async move { ask.send(ListSettings).await })
    });

    builder.mutate_on::<Propose>(|actor, ctx| -> Step {
        let reply = ctx.reply_envelope();
        let ask = ctx.message();
        // A proposal whose call was abandoned is nobody's any more. The
        // message that says so may still be behind this one, so the
        // person's question is taken down from here.
        let abandoned = actor
            .model
            .open
            .take_if(|open| open.leash.has_changed().is_err());
        let taken_down = take_down(abandoned);
        let refusal = if actor.model.open.is_some() {
            Some(
                "Another proposal is in front of the person. Nothing changed. Wait for their \
                 answer."
                    .to_string(),
            )
        } else if actor.model.asker.is_none() {
            Some(actor.model.for_the_person(&ask.named, &ask.value, None))
        } else {
            None
        };
        let (Some(keeper), None) = (actor.model.keeper.clone(), &refusal) else {
            let answer = Proposed::stopped(refusal.unwrap_or_else(|| NOBODY_TO_ASK.to_string()));
            return Reply::pending(async move {
                taken_down.await;
                reply.send(answer).await;
            });
        };
        let id = ProposalId::new();
        actor.model.open = Some(Open {
            id: id.clone(),
            named: ask.named.clone(),
            value: ask.value.clone(),
            reason: ask.reason.clone(),
            stage: Stage::Judging,
            reply,
            leash: ask.leash.clone(),
        });
        // The call's future is dropped when its turn is cancelled. That
        // closes the leash, and the question is withdrawn from here. The
        // task ends with the call or with this actor, whichever is first.
        let me = actor.handle().clone();
        let mut leash = ask.leash.clone();
        let mut stopping = actor.model.stopping.subscribe();
        actor.handle().tracker().spawn(async move {
            // Nothing is ever sent on the leash: it only closes. The stop
            // waits for this task, so it must not wait for the call.
            tokio::select! {
                _ = leash.changed() => me.send(Abandoned { id }).await,
                _ = stopping.changed() => {}
            }
        });
        let list = envelope_to(actor, &keeper);
        Reply::pending(async move {
            taken_down.await;
            list.send(ListSettings).await;
        })
    });

    builder.mutate_on::<SettingsList>(|actor, ctx| -> Step {
        let list = ctx.message().clone();
        let readers = std::mem::take(&mut actor.model.reading);
        let told = (!readers.is_empty()).then(|| Told(actor.model.told(&list)));
        let step = listed(actor, &list);
        Reply::pending(async move {
            if let Some(told) = told {
                for reader in readers {
                    reader.send(told.clone()).await;
                }
            }
            step.await;
        })
    });

    builder.mutate_on::<ProposalAnswered>(|actor, ctx| -> Step {
        let answered = ctx.message().clone();
        let Some(open) = actor
            .model
            .open
            .as_mut()
            .filter(|open| open.id == answered.id)
        else {
            // Withdrawn, answered before, or never asked: nothing changes.
            return Reply::ready();
        };
        let Stage::Asking(judged, asker) = open.stage.clone() else {
            return Reply::ready();
        };
        match answered.answer {
            ProposalAnswer::Declined => {
                let words = answered.words.filter(|words| !words.trim().is_empty());
                let closes = words.as_ref().map_or(Closes::Yes, |_| Closes::No);
                let declined = &mut actor.model.declined;
                declined.add(judged.setting, judged.shown.clone(), closes);
                let Some(words) = words else {
                    return close(actor, Proposed::declined());
                };
                let next = answered.words_go_next.then(|| envelope_to(actor, &asker));
                let Some(open) = actor.model.open.take() else {
                    return Reply::ready();
                };
                // Sign-in tokens are read from the disk, and the next
                // proposal does not wait for that. This one is closed
                // already. The stop waits until the call is answered.
                let secrets = actor.model.secrets.clone();
                actor.handle().tracker().spawn(async move {
                    let Some(words) = said(&words, &secrets.now().await) else {
                        open.reply.send(Proposed::declined()).await;
                        return;
                    };
                    let mut they_follow = false;
                    if let Some(next) = next {
                        let id = open.id.clone();
                        let words = words.clone();
                        // Ahead of the result, so that the turn finds it. One
                        // the asker can't take stays in the result.
                        they_follow = next.try_send(SaidWithNo { id, words }).await.is_ok();
                    }
                    let declined = Proposed::declined_with(words, they_follow);
                    open.reply.send(declined).await;
                });
                Reply::ready()
            }
            ProposalAnswer::Withdrawn => close(actor, Proposed::unchanged(WITHDRAWN)),
            ProposalAnswer::Done { saved } => {
                actor.model.on.take(&judged);
                close(actor, agreed(&judged, saved))
            }
            // The conversation's own value, held when the person was asked
            // or since, would go on winning over the one that is kept.
            ProposalAnswer::Keep(_) if actor.model.on.own(judged.setting).is_some() => {
                tracing::warn!(
                    setting = judged.name,
                    "a proposal was answered with `Keep` while the conversation holds a value \
                     of its own, which comes first; the asker changes that one and answers \
                     `Done`"
                );
                close(actor, Proposed::unchanged(OWN_COMES_FIRST))
            }
            ProposalAnswer::Keep(keep) => {
                let (Some(keeper), false) = (
                    actor.model.keeper.clone(),
                    judged.setting == Proposable::Provider,
                ) else {
                    // Only the front end can move its conversation.
                    tracing::warn!(
                        "a proposal to move to another provider was answered with `Keep`; \
                         the asker moves the conversation and answers `Done`"
                    );
                    return close(actor, Proposed::unchanged(NOBODY_TO_ASK));
                };
                let keep = if judged.can_save {
                    keep
                } else {
                    KeepSetting::ThisRun
                };
                // The keeper compares the value itself when the change's
                // turn comes, so nothing fits in between.
                let change = ChangeIfStill {
                    change: SettingChange::set(judged.key.clone(), judged.value.clone()),
                    was: judged.value_now.clone(),
                    keep,
                    by: Caller::Model,
                };
                open.stage = Stage::Changing(judged, keep);
                let ask = envelope_to(actor, &keeper);
                Reply::pending(async move { ask.send(change).await })
            }
        }
    });

    builder.mutate_on::<SettingsOutcome>(|actor, ctx| -> Step {
        let Some(Stage::Changing(judged, keep)) =
            actor.model.open.as_ref().map(|open| open.stage.clone())
        else {
            return Reply::ready();
        };
        match ctx.message().clone() {
            SettingsOutcome::Changed { .. } => {
                close(actor, agreed(&judged, keep == KeepSetting::Saved))
            }
            SettingsOutcome::Refused { why } => close(
                actor,
                Proposed::unchanged(format!("{why} Nothing changed.")),
            ),
            // The keeper holds nothing for a model. If it did, the word
            // stays with the person and the held change is dropped.
            SettingsOutcome::Held { ticket, .. } => {
                let keeper = actor.model.keeper.clone();
                let answer = actor.model.open.as_ref().map_or_else(String::new, |open| {
                    actor
                        .model
                        .for_the_person(&open.named, &open.value, Some(judged.key.clone()))
                });
                let closed = close(actor, Proposed::unchanged(answer));
                Reply::pending(async move {
                    if let Some(keeper) = keeper {
                        keeper.send(WithdrawChange { ticket }).await;
                    }
                    closed.await;
                })
            }
        }
    });

    builder.mutate_on::<Abandoned>(|actor, ctx| -> Step {
        let id = &ctx.message().id;
        let abandoned = actor.model.open.take_if(|open| open.id == *id);
        take_down(abandoned)
    });

    builder.mutate_on::<CheckAsker>(|actor, ctx| -> Step {
        let id = ctx.message().id.clone();
        let asked = actor.model.open.as_ref().filter(|open| open.id == id);
        let Some(Stage::Asking(_, asker)) = asked.map(|open| open.stage.clone()) else {
            return Reply::ready();
        };
        let me = actor.handle().clone();
        let every = actor.model.check_asker_every;
        let probe = envelope_to(actor, &asker);
        Reply::pending(async move {
            if probe
                .try_send(ProposalStillOpen { id: id.clone() })
                .await
                .is_ok()
            {
                me.send_after(CheckAsker { id }, every);
            } else {
                me.send(AskerGone { id }).await;
            }
        })
    });

    builder.mutate_on::<AskerGone>(|actor, ctx| -> Step {
        let id = &ctx.message().id;
        if actor.model.open.as_ref().is_some_and(|open| open.id == *id) {
            return close(actor, Proposed::unchanged(NOBODY_TO_ASK));
        }
        Reply::ready()
    });

    builder.mutate_on::<AskThrough>(|actor, ctx| -> Step {
        let asker = ctx.message().0.clone();
        actor.model.asker = Some(asker.map_or(Asker::of_the_chat(), Asker::from));
        // Whoever had the question is not there any more.
        let is_asked = |open: &mut Open| matches!(open.stage, Stage::Asking(..));
        let Some(open) = actor.model.open.take_if(is_asked) else {
            return Reply::ready();
        };
        let reply = open.reply.clone();
        let taken_down = take_down(Some(open));
        Reply::pending(async move {
            reply.send(Proposed::unchanged(NOBODY_TO_ASK)).await;
            taken_down.await;
        })
    });
    builder.mutate_on::<PersonSpoke>(|actor, _| {
        actor.model.declined.clear();
        learn_thinking(actor)
    });
    builder.mutate_on::<ConversationOn>(|actor, ctx| {
        actor.model.on = ctx.message().clone();
        learn_thinking(actor)
    });
    builder.mutate_on::<LearnThinking>(|actor, _| learn_thinking(actor));
    builder.mutate_on_sync::<ThinkingLearned>(|actor, ctx| {
        let ThinkingLearned { name, thinking } = ctx.message().clone();
        actor.model.shown.entry(name).or_default().1 = thinking;
    });

    builder.before_stop(|actor| {
        actor.model.stopping.send_replace(());
        // Whoever is waiting for an answer gets one.
        let open = actor.model.open.as_ref().map(|open| {
            let asker = match &open.stage {
                Stage::Asking(_, asker) => Some(asker.clone()),
                Stage::Judging | Stage::Changing(..) => None,
            };
            (open.id.clone(), open.reply.clone(), asker)
        });
        Reply::pending(async move {
            if let Some((id, reply, asker)) = open {
                reply.send(Proposed::unchanged(WITHDRAWN)).await;
                if let Some(asker) = asker {
                    asker.send(ProposalWithdrawn { id }).await;
                }
            }
        })
    });
}

/// From an open chat: this actor asks its person from now on, or nobody is
/// there.
#[acton_message]
pub(crate) struct AskThrough(pub(crate) Option<ActorHandle>);

/// The asker of the open proposal could not be reached.
#[acton_message]
struct AskerGone {
    id: ProposalId,
}

/// What the model is told when the person agreed and the change is made.
fn agreed(judged: &Judged, saved: bool) -> Proposed {
    let kept = if saved {
        "saved as the default"
    } else {
        "for now, not saved"
    };
    Proposed {
        changed: true,
        asked: true,
        words: None,
        answer: format!(
            "The person agreed. The {} is now {} (it was {}), {kept}. It counts from their \
             next message.",
            judged.name, judged.shown, judged.shown_now
        ),
    }
}

/// Takes the keeper's list for the open proposal, at whichever stage
/// asked for it.
fn listed(actor: &mut Proposals, list: &SettingsList) -> Step {
    let Some(open) = actor.model.open.as_ref() else {
        return Reply::ready();
    };
    match open.stage.clone() {
        Stage::Judging => {
            let judged = match actor.model.judge(list, &open.named, &open.value) {
                Ok(judged) => judged,
                Err(Unjudged::Say(why)) => return close(actor, Proposed::stopped(why)),
                Err(Unjudged::ThePersons(key)) => {
                    let why = actor.model.for_the_person(&open.named, &open.value, key);
                    return close(actor, Proposed::stopped(why));
                }
            };
            let reason = match reason_in_full(&open.reason) {
                Ok(reason) => reason,
                Err(why) => return close(actor, Proposed::stopped(why)),
            };
            let Some(asker) = actor.model.asker.as_ref().and_then(Asker::current) else {
                return close(actor, Proposed::unchanged(NOBODY_TO_ASK));
            };
            let question = ProposeSetting {
                id: open.id.clone(),
                setting: judged.setting,
                name: judged.name,
                provider: judged.provider.clone(),
                key: judged.key.clone(),
                value_now: judged.value_now.clone(),
                value: judged.value.clone(),
                shown_now: judged.shown_now.clone(),
                shown: judged.shown.clone(),
                reason,
                can_save: judged.can_save,
                conversations_own: judged.conversations_own,
                goes_to: judged.goes_to.clone(),
            };
            let id = open.id.clone();
            let me = actor.handle().clone();
            let every = actor.model.check_asker_every;
            let ask = envelope_to(actor, &asker);
            if let Some(open) = actor.model.open.as_mut() {
                open.stage = Stage::Asking(judged, asker);
            }
            Reply::pending(async move {
                if ask.try_send(question).await.is_ok() {
                    me.send_after(CheckAsker { id }, every);
                } else {
                    me.send(AskerGone { id }).await;
                }
            })
        }
        Stage::Asking(..) | Stage::Changing(..) => Reply::ready(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot;

    async fn launched(app: &str) -> ActonAI {
        let config = crate::config::from_str(
            "default_provider = \"local\"\n[providers.local]\ntype = \"openai-compatible\"\n\
             base_url = \"http://127.0.0.1:9/v1\"\nmodel = \"m\"\ncontext_window_tokens = 8192\n",
        )
        .unwrap();
        ActonAI::builder()
            .app_name(app)
            .apply_config(config)
            .unwrap()
            .launch()
            .await
            .unwrap()
    }

    /// An asker that takes the question and says so.
    #[acton_actor]
    struct Mute {
        has_it: Option<oneshot::Sender<()>>,
    }

    #[tokio::test]
    async fn an_asker_that_stops_with_the_question_open_is_not_waited_for() {
        let ai = launched("asker-gone").await;
        let (has_it, asked) = oneshot::channel();
        let mut runtime = ai.runtime().clone();
        let mut mute = runtime.new_actor::<Mute>();
        mute.model.has_it = Some(has_it);
        mute.mutate_on_sync::<ProposeSetting>(|actor, _| {
            if let Some(has_it) = actor.model.has_it.take() {
                let _ = has_it.send(());
            }
        });
        let mute = mute.start().await;
        let tool = SettingsTool::for_runtime(&ai)
            .asker(mute.clone())
            .check_asker_every(Duration::from_millis(10))
            .start()
            .await;

        let call = tool.executor().execute(json!({"propose": {
            "setting": "temperature", "value": 0.2, "reason": "steadier"
        }}));
        let call = tokio::spawn(call);
        asked.await.unwrap();
        mute.stop().await.unwrap();
        let answer = call.await.unwrap().unwrap();
        assert_eq!(answer["changed"], false);
        assert_eq!(answer["answer"], NOBODY_TO_ASK);
        // The proposal is closed: the next one is not told to wait for it.
        let next = tool
            .executor()
            .execute(json!({"propose": {
                "setting": "temperature", "value": 0.3, "reason": "steadier"
            }}))
            .await
            .unwrap();
        assert_eq!(next["answer"], NOBODY_TO_ASK);

        tool.stop().await;
        ai.shutdown().await.unwrap();
    }

    /// Hands the test each question and each withdrawal, by proposal.
    #[acton_actor]
    struct Told {
        news: Option<tokio::sync::mpsc::UnboundedSender<(&'static str, ProposalId)>>,
    }

    /// The next call can reach the actor before the news that the last one
    /// was abandoned. The last one's card is taken down first all the same.
    /// Nothing yields between the two lines that make the race, so the
    /// order is always this one.
    #[tokio::test]
    async fn a_question_left_behind_is_taken_down_before_the_next_is_asked() {
        let ai = launched("left-behind").await;
        let (news, mut hears) = tokio::sync::mpsc::unbounded_channel();
        let mut runtime = ai.runtime().clone();
        let mut told = runtime.new_actor::<Told>();
        told.model.news = Some(news);
        told.mutate_on_sync::<ProposeSetting>(|actor, ctx| {
            if let Some(news) = &actor.model.news {
                let _ = news.send(("asked", ctx.message().id.clone()));
            }
        });
        told.mutate_on_sync::<ProposalWithdrawn>(|actor, ctx| {
            if let Some(news) = &actor.model.news {
                let _ = news.send(("withdrawn", ctx.message().id.clone()));
            }
        });
        let told = told.start().await;
        let tool = SettingsTool::for_runtime(&ai)
            .asker(told.clone())
            .start()
            .await;
        let propose = |value: &str, leash: watch::Receiver<()>| Propose {
            named: "temperature".to_string(),
            value: value.to_string(),
            reason: "steadier".to_string(),
            leash,
        };

        let (held, leash) = watch::channel(());
        tool.proposals().send(propose("0.2", leash)).await;
        let (what, first) = hears.recv().await.unwrap();
        assert_eq!(what, "asked");

        let (_held, leash) = watch::channel(());
        drop(held);
        tool.proposals().send(propose("0.3", leash)).await;
        assert_eq!(hears.recv().await.unwrap(), ("withdrawn", first.clone()));
        let (what, second) = hears.recv().await.unwrap();
        assert_eq!(what, "asked");
        assert_ne!(first, second);

        tool.stop().await;
        // Withdrawn once, and the stop withdraws the second.
        assert_eq!(hears.recv().await.unwrap(), ("withdrawn", second));
        told.stop().await.unwrap();
        ai.shutdown().await.unwrap();
    }

    #[test]
    fn a_reason_is_one_printable_line() {
        assert_eq!(on_one_line("a\n\u{1b}[2Jb \u{202e}c\u{e0041}"), "a [2Jb c");
        // Nor can it carry anything the person is not shown.
        assert_eq!(
            on_one_line("lower\u{3164}\u{fe01} cost\u{e0101}\u{fff9}"),
            "lower cost"
        );
        assert_eq!(said_back(&"x".repeat(500)).chars().count(), 120);
    }

    /// A person is asked by all of the reason or not at all.
    #[tokio::test]
    async fn a_reason_is_shown_in_full_or_nobody_is_asked() {
        let ai = launched("long-reason").await;
        let (news, mut hears) = tokio::sync::mpsc::unbounded_channel();
        let mut runtime = ai.runtime().clone();
        let mut told = runtime.new_actor::<Reasons>();
        told.model.news = Some(news);
        told.mutate_on::<ProposeSetting>(|actor, ctx| {
            let asked = ctx.message();
            if let Some(news) = &actor.model.news {
                let _ = news.send(asked.reason.clone());
            }
            let answer = ProposalAnswered::new(asked.id.clone(), ProposalAnswer::Declined);
            let tool = ctx.reply_envelope();
            Reply::pending(async move { tool.send(answer).await })
        });
        let told = told.start().await;
        let tool = SettingsTool::for_runtime(&ai)
            .asker(told.clone())
            .start()
            .await;
        let propose = |reason: &str| {
            tool.executor().execute(json!({"propose": {
                "setting": "temperature", "value": 0.2, "reason": reason
            }}))
        };

        let refused = propose(&"x".repeat(REASON_MAX_CHARS + 1)).await.unwrap();
        let said = refused["answer"].as_str().unwrap();
        assert!(
            said.contains("2001 characters") && said.contains("not asked"),
            "{said}"
        );
        assert!(hears.try_recv().is_err());

        // The refusal was not the person's no, so this one is put to them.
        let long = "x".repeat(REASON_MAX_CHARS);
        assert_eq!(
            propose(&long).await.unwrap()["answer"],
            Proposed::declined().answer
        );
        assert_eq!(hears.recv().await.unwrap(), long);

        tool.stop().await;
        told.stop().await.unwrap();
        ai.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn an_asker_that_was_started_again_is_the_one_asked_next() {
        let ai = launched("asker-again").await;
        let mut runtime = ai.runtime().clone();
        let supervisor = runtime
            .new_supervisor::<Mute>(SupervisionStrategy::OneForOne)
            .start()
            .await;
        let (asks, mut asked) = tokio::sync::mpsc::unbounded_channel();
        let config =
            ActorConfig::for_supervised_child("card", supervisor.clone(), Some(runtime.broker()))
                .unwrap();
        let mut card = supervisor
            .supervise_with::<Mute, _>(&runtime, config, move |card| {
                let asks = asks.clone();
                card.mutate_on::<ProposeSetting>(move |_, ctx| {
                    asks.send((ctx.message().clone(), ctx.reply_envelope()))
                        .unwrap();
                    Reply::ready()
                });
            })
            .await
            .unwrap();
        let first = card.wait_running().await.unwrap();
        let tool = SettingsTool::for_runtime(&ai)
            .asker(card.clone())
            .check_asker_every(Duration::from_millis(10))
            .start()
            .await;
        let propose = |value: f64| {
            tokio::spawn(tool.executor().execute(json!({"propose": {
                "setting": "temperature", "value": value, "reason": "steadier"
            }})))
        };

        // The one that had the question is gone, and the one that runs now
        // never saw it. The model is not left waiting for an answer.
        let lost = propose(0.2);
        asked.recv().await.unwrap();
        let again = card.status().generation().next();
        // Its supervisor starts it again.
        first.stop().await.unwrap();
        assert_eq!(lost.await.unwrap().unwrap()["answer"], NOBODY_TO_ASK);

        // The next question goes to the asker that runs now.
        card.wait_generation(again).await.unwrap();
        let second = propose(0.3);
        let (question, reply) = asked.recv().await.unwrap();
        assert_eq!(question.value, toml::Value::Float(0.3));
        reply
            .send(ProposalAnswered::new(question.id, ProposalAnswer::Declined))
            .await;
        assert_eq!(
            second.await.unwrap().unwrap()["answer"],
            Proposed::declined().answer
        );

        tool.stop().await;
        supervisor.stop().await.unwrap();
        ai.shutdown().await.unwrap();
    }

    /// Hands the test each reason, and says no.
    #[acton_actor]
    struct Reasons {
        news: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    }
}
