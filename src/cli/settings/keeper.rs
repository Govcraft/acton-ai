//! The actor a chat's settings belong to.
//!
//! One keeper per chat holds the [`Sheet`]: what every setting is now and
//! where it came from. A change is a message to it. The keeper checks the
//! change, writes the file when the change is to be saved, and then tells
//! the actor that owns what changed: the approval desk for the approval
//! mode, the open chat for its provider and how the model is sampled. Nothing else
//! writes the configuration file while the chat runs, and nothing reaches
//! into the desk or the chat to change them from outside.
//!
//! A change that loosens what holds the model back is not carried out when
//! it is asked for. The keeper keeps it, answers with a [`Pending`] that
//! says what it means and which word confirms it, and carries it out only
//! when [`Confirm`] names that same change. What is confirmed is therefore
//! exactly what was shown, and a confirmation for anything else does
//! nothing.
//!
//! Each change that takes effect is also broadcast as a
//! [`SettingChanged`], for whoever shows or records the setup.

use std::fmt;
use std::path::PathBuf;

use tokio::sync::watch;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use mti::prelude::*;

use super::{ConversationSettings, Id, Keep, Live, Proposal, Sheet, Source, When};
use crate::approval::desk::{Answer, Answered, Approvals};
use crate::config::config_file;
use crate::config::conversation::{ChosenProvider, ConversationChoice};
use crate::config::keeper::{ConfigHeld, FileRead};
use crate::config::redact::Unprinted;
use crate::config::tool::{reason_in_full, said_back, Noes, DECLINED};
use crate::config::{
    ApprovalMode, Caller, ChangeSettings, ConfirmChange, SettingChange, SettingsOutcome,
    WithdrawChange,
};
use crate::facade::{AddModel, ModelAdded};
use crate::memory::{OperationCompleted, SaveSessionSettings};
use crate::session::choices::{ChoiceMade, ChooseForConversation};
use crate::session::sessions::Session as OpenChat;
use crate::types::SettingsTicket;

/// Names one change that is waiting to be confirmed.
///
/// Example: `change_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ChangeId(MagicTypeId);

impl ChangeId {
    const PREFIX: &'static str = "change";

    fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }
}

impl fmt::Display for ChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Asks for the settings as they stand.
#[acton_message]
pub(crate) struct Look;

impl Request for Look {
    type Response = Sheet;
}

/// Asks for one setting to change.
#[acton_message]
#[derive(PartialEq)]
pub(crate) struct Change {
    /// The setting, as the person named it.
    pub(crate) named: String,
    /// The value, as they typed it.
    pub(crate) value: String,
    /// Where the person said to keep it. `None` when they did not say:
    /// the keeper then decides, as [`Sheet::keeps`] describes, and the
    /// answer says which it was.
    pub(crate) keep: Option<Keep>,
}

impl Request for Change {
    type Response = Outcome;
}

/// Goes ahead with the change a [`Pending`] described.
#[acton_message]
pub(crate) struct Confirm {
    pub(crate) ticket: ChangeId,
}

impl Request for Confirm {
    type Response = Outcome;
}

/// The chat's model asks for one setting to change.
///
/// Nothing changes on this message. The keeper puts the proposal in
/// front of the person as a [`SettingQuestion`], whatever the approval
/// mode and whatever was approved in writing, and the answer here comes
/// only once they have pressed a key. A proposal for anything but the
/// few settings a model may ask about is refused without a question,
/// with the command the person would type.
#[acton_message]
pub(crate) struct Propose {
    /// The setting, as the model named it.
    pub(crate) named: String,
    /// The value it asks for.
    pub(crate) value: String,
    /// Why, in the model's own words.
    pub(crate) reason: String,
    /// Closes when the call is abandoned, as a stopped turn does.
    pub(crate) leash: watch::Receiver<()>,
}

impl Request for Propose {
    type Response = Outcome;
}

/// A model's proposal, put in front of the person.
///
/// Answer it by sending [`Answered`] through the reply envelope: yes
/// keeps the change to this chat, "always" saves it where `can_save`,
/// and no leaves everything as it was.
#[acton_message]
pub(crate) struct SettingQuestion {
    /// Names the question in the answer.
    pub(crate) ticket: u64,
    /// The setting, and its value now and as proposed, as the list
    /// shows them. None of the three is the model's text.
    pub(crate) name: &'static str,
    pub(crate) from: String,
    pub(crate) to: String,
    /// The model's reason, all of it: one line, nothing in it that a
    /// terminal acts on.
    pub(crate) reason: String,
    /// Whether the person may save the change as the default.
    pub(crate) can_save: bool,
    /// Closes when the call is abandoned. The question comes down then.
    pub(crate) leash: watch::Receiver<()>,
}

/// Who answers a model's proposals: the chat's screen.
#[acton_message]
pub(crate) struct Staffed {
    pub(crate) person: ActorHandle,
}

/// The person sent a message. What they said no to may be asked again.
#[acton_message]
pub(crate) struct PersonSpoke;

/// The settings a model may ask to have changed, each by the name the
/// tool's description gives it.
pub(crate) const MAY_PROPOSE: [(Id, &str); 3] = [
    (Id::Effort, "reasoning effort"),
    (Id::Temperature, "temperature"),
    (Id::Provider, "provider"),
];

/// What a model is told about a setting it may not ask to have changed.
///
/// The command it is given is one the chat takes as typed. A setting that
/// is read when a chat starts cannot change in this one, and a change to it
/// that loosens something is saved only when the person asks, so that
/// command ends in `--save`. `sheet` is the list the chat would judge it
/// by, with `None` where there is none or nothing can be saved.
fn for_the_person(sheet: Option<&Sheet>, id: Option<Id>, named: &str, value: &str) -> String {
    let needs_save = sheet.is_some_and(|sheet| {
        matches!(
            sheet.propose(named, value, sheet.keeps(named, value)),
            Err(super::propose::Refusal::NeedsSaving { .. })
        )
    });
    let named = said_back(named);
    let value = said_back(value);
    let command = match id {
        Some(Id::Provider) => format!("/model {value}"),
        _ if needs_save => format!("/settings {named} {value} --save"),
        _ => format!("/settings {named} {value}"),
    };
    format!(
        "Only the person can change this, and they were not asked. Nothing changed. \
         Tell them to type `{command}` in the chat."
    )
}

/// A proposal in front of the person.
#[derive(Debug)]
struct Asked {
    ticket: u64,
    named: String,
    value: String,
    proposal: Proposal,
    can_save: bool,
    /// Who is told what became of it: the tool call that proposed it.
    reply: OutboundEnvelope,
    leash: watch::Receiver<()>,
}

/// Drops a change that was waiting to be confirmed.
#[acton_message]
pub(crate) struct Withdraw {
    pub(crate) ticket: ChangeId,
}

/// A setting changed. Broadcast once the change is in effect or saved.
#[acton_message]
pub(crate) struct SettingChanged {
    /// The setting's key in the configuration file, such as `cli.approval`.
    pub(crate) key: String,
    /// The new value as it would be typed, or `None` for its default.
    pub(crate) value: Option<String>,
    /// Whether the running chat is using the new value. `false` for a
    /// value that was saved for the next chat.
    pub(crate) in_effect: bool,
}

/// Someone else edited the configuration file, and this is what it does
/// to the chat. Broadcast for each edit that changes a setting.
#[acton_message]
pub(crate) struct FileNews {
    pub(crate) file: PathBuf,
    pub(crate) settings: Vec<FromTheFile>,
}

/// One setting the file was edited to another value of. A setting the
/// list has no row for goes by its key and says no values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FromTheFile {
    /// The chat uses the new value.
    Taken {
        name: String,
        values: Option<(String, String)>,
    },
    /// The new value counts from the next chat.
    NextChat { name: String, value: Option<String> },
    /// The new value loosens something, so it counts from the next chat
    /// unless the person makes the change here as well.
    Held {
        name: String,
        /// The value here, and the file's.
        values: Option<(String, String)>,
        /// What it would mean, a sentence for each thing it loosens.
        means: Vec<String>,
        /// What to type to have it here.
        command: Option<String>,
    },
}

/// What became of a change.
#[acton_message]
pub(crate) enum Outcome {
    Changed(Changed),
    /// Not made, and why.
    Refused(String),
    /// Waiting for a typed word.
    Pending(Pending),
}

/// A change that was made.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Changed {
    pub(crate) name: &'static str,
    pub(crate) from: String,
    pub(crate) to: String,
    /// The file it was saved to, when it was saved.
    pub(crate) saved_to: Option<PathBuf>,
    /// Whether the chat it was made in is using it.
    pub(crate) in_effect: bool,
    /// Whether it counts for the turn that is running, as a change to
    /// approvals does, and not only from the next message.
    pub(crate) mid_turn: bool,
    /// Whether the session keeps it, so that it is there again when the
    /// session is reopened.
    pub(crate) remembered: bool,
    /// Something the person should know about how it was saved.
    pub(crate) note: Option<String>,
}

/// A change that waits for a person to type a word.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pending {
    pub(crate) ticket: ChangeId,
    pub(crate) name: &'static str,
    pub(crate) from: String,
    pub(crate) to: String,
    /// What the change means, a sentence a line.
    pub(crate) means: Unprinted<Vec<String>>,
    /// The word that confirms it.
    pub(crate) word: Unprinted<String>,
}

/// What the keeper changes a chat through.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reach {
    /// The run's approvals, when calls can be asked about.
    pub(crate) approvals: Option<Approvals>,
    /// The open chat, which is built after its keeper because it carries a
    /// tool that asks the keeper. It is told each choice, and keeps it with
    /// what is saved.
    pub(crate) chat: Option<OpenChat>,
    /// What the conversation has chosen for itself, over the
    /// configuration: what it is on, how it samples, and what of that is
    /// kept with its session.
    pub(crate) own: ConversationSettings,
    /// The runtime's configuration keeper, which writes every saved
    /// change to the file and announces it. `None` where nothing can be
    /// saved.
    pub(crate) config: Option<ActorHandle>,
    /// The chat's session. `None` where nothing is kept with a session.
    pub(crate) session: Option<Session>,
    /// What the list is made from again when the chat moves to another
    /// provider.
    pub(crate) relist: Option<super::Relist>,
    /// The runtime, whose limits the list is made from again when they
    /// change while the chat runs.
    pub(crate) runtime: Option<crate::facade::ActonAI>,
}

/// The session a chat's changes are remembered with.
#[derive(Debug, Clone)]
pub(crate) struct Session {
    /// The store that keeps the session.
    pub(crate) store: ActorHandle,
    pub(crate) name: String,
}

/// The ticket and the word of the runtime's configuration keeper, for a
/// change that keeper holds.
type HeldElsewhere = (SettingsTicket, Unprinted<String>);

/// A change with the runtime's configuration keeper.
#[derive(Debug)]
struct Saving {
    proposal: Proposal,
    keep: Keep,
    reply: OutboundEnvelope,
    /// The word the person has typed for this change already, when the
    /// chat asked for one before sending it.
    typed: Option<Unprinted<String>>,
}

/// The keeper's state. Every change to it arrives as a message.
#[acton_actor]
struct Keeper {
    sheet: Option<Sheet>,
    reach: Reach,
    /// The change waiting for its word.
    /// With it, the ticket and the word of the runtime's configuration
    /// keeper when that is who holds the change.
    waiting: Option<(ChangeId, Proposal, Keep, Option<HeldElsewhere>)>,
    /// The change the runtime's configuration keeper is making, and who
    /// asked for it. Its answer comes back as a message, a
    /// [`SettingsOutcome`], so this keeper goes on answering meanwhile.
    saving: Option<Saving>,
    /// The change the store is asked to remember with the session: what
    /// to answer and announce once it has, and who asked.
    remembering: Option<(Outcome, Option<SettingChanged>, OutboundEnvelope)>,
    /// What a choice the open chat has not answered yet took the place of.
    before: Option<Before>,
    /// How many times the store has been asked, which tells a late
    /// [`Overdue`] from the one for the request that is waiting.
    asked: u64,
    /// Who answers a model's proposals. `None` where nobody can.
    person: Option<ActorHandle>,
    /// The model's proposal in front of the person.
    asking: Option<Asked>,
    /// How many proposals have been put to the person.
    questions: u64,
    /// What the person said no to since their last message: the setting
    /// and the value proposed.
    declined: Noes<Id>,
    /// Whether the change being saved is one a model proposed.
    saving_for_model: bool,
    /// The model the runtime is adding, for a move that waits for it.
    adding: Option<Adding>,
    /// How many models the runtime was asked to add, which tells a late
    /// [`NotAdded`] from the one for the model that is waited for.
    added: u64,
}

/// A setting as it was before a choice the open chat has yet to answer.
#[derive(Debug, Clone)]
struct Before {
    row: super::Entry,
    provider: String,
    own: ConversationSettings,
}

/// A move to a model the runtime does not have yet. The person picked it
/// from what a provider's service has, or typed its name.
#[derive(Debug)]
struct Adding {
    entry: String,
    model: String,
    /// The change that was asked for, which goes on once the model runs.
    change: Change,
    reply: OutboundEnvelope,
}

/// The runtime has had its time to add the model numbered `added`.
#[acton_message]
struct NotAdded {
    added: u64,
}

/// How long a model has to be added. Its server may be asked what the
/// model takes, and a local one may load it first.
const ADD_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Someone signed in with ChatGPT in the chat, or out. The chat says so
/// once it knows, and the list then says the same.
#[acton_message]
pub(crate) struct SignedIn {
    pub(crate) signed_in: bool,
}

/// The store has had its time to answer the request numbered `asked`.
#[acton_message]
struct Overdue {
    asked: u64,
}

/// How long the store has to say that it remembered a change. A store
/// that is working answers in milliseconds.
const STORE_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// The chat's session, which is opened after its keeper for the same reason.
/// It answers for the conversation from here on.
#[acton_message]
pub(crate) struct AttachChat {
    pub(crate) chat: OpenChat,
}

/// What a step decided to do outside the keeper's own state.
#[derive(Debug, Default)]
struct Step {
    outcome: Option<Outcome>,
    /// What to tell the chat's other actors.
    live: Option<Live>,
    announce: Option<SettingChanged>,
    /// The change for the configuration keeper to make before it counts
    /// as made, and whether it writes it to the file.
    save: Option<(Proposal, Keep)>,
    /// The change the configuration keeper holds, whose word the person
    /// has now typed.
    confirm: Option<(Proposal, Keep, SettingsTicket, String)>,
    /// What the session is to remember from now on, when the change
    /// altered that. The inner `None` forgets everything.
    remember: Option<Option<String>>,
    /// What an open chat is to be sent with from now on.
    choose: Option<ChooseForConversation>,
    /// Whether a model proposed the change, which the configuration
    /// keeper is told when it is saved.
    by_model: bool,
}

impl Step {
    fn refused(why: impl Into<String>) -> Self {
        Self {
            outcome: Some(Outcome::Refused(why.into())),
            ..Self::default()
        }
    }
}

impl Keeper {
    /// Why no change can be taken now, when an earlier one is not done.
    fn busy(&self) -> Option<&'static str> {
        if self.adding.is_some() {
            return Some(STILL_ADDING);
        }
        (self.saving.is_some() || self.remembering.is_some()).then_some(STILL_SAVING)
    }

    /// The entry and the model `change` moves the chat to, when that is a
    /// model the runtime does not have yet.
    fn not_running(&self, change: &Change) -> Option<(String, String)> {
        let sheet = self.sheet.as_ref()?;
        let is_provider = sheet.find(&change.named)?.id == Id::Provider;
        let keep = change.keep.unwrap_or(Keep::ThisChat);
        let unknown = matches!(
            sheet.propose(&change.named, &change.value, keep),
            Err(super::propose::Refusal::NotAValue { .. })
        );
        self.reach.runtime.as_ref()?;
        let relist = self.reach.relist.as_ref()?;
        (is_provider && unknown)
            .then(|| relist.further_model(change.value.trim()))
            .flatten()
    }

    /// The runtime has the model it was asked to add. The list has it from
    /// now on, and the move that waited for it goes ahead like any other.
    fn model_runs(&mut self, adding: &Adding, name: &str, notices: &[String]) -> Step {
        if let Some(relist) = self.reach.relist.as_mut() {
            relist.take(&adding.entry, &adding.model);
        }
        self.limits_changed();
        if let (Some(sheet), Some(relist)) = (self.sheet.as_mut(), self.reach.relist.as_ref()) {
            match relist.sheet(&sheet.context.provider) {
                Ok(fresh) => sheet.learn_providers(fresh),
                Err(error) => tracing::warn!("the added model could not be listed: {error}"),
            }
        }
        let change = Change {
            value: name.to_string(),
            ..adding.change.clone()
        };
        self.change_noting(&change, notices.to_vec())
    }

    /// Takes a request for a change: refuses it, holds it for its word, or
    /// carries it out.
    fn change(&mut self, change: &Change) -> Step {
        self.change_noting(change, Vec::new())
    }

    /// As [`change`](Self::change), with what there is to say once it is
    /// made.
    fn change_noting(&mut self, change: &Change, notices: Vec<String>) -> Step {
        // A new request replaces one that was waiting: the person moved on.
        self.waiting = None;
        if let Some(busy) = self.busy() {
            return Step::refused(busy);
        }
        let Some(sheet) = self.sheet.as_ref() else {
            return Step::refused("The settings are not available.");
        };
        // A change is saved unless the person said otherwise, or it is
        // one that belongs to the chat it is made in. Where nothing can
        // be saved it is the chat's.
        let keep = change.keep.unwrap_or_else(|| {
            if self.reach.config.is_some() {
                sheet.keeps(&change.named, &change.value)
            } else {
                Keep::ThisChat
            }
        });
        let mut proposal = match sheet.propose(&change.named, &change.value, keep) {
            Ok(proposal) => proposal,
            // Kept to the chat because it loosens something, and the chat
            // cannot take it: saving it is for the person to ask for.
            // Nothing can be saved from here, so `--save` is no way out.
            Err(super::propose::Refusal::NeedsSaving { name }) if self.reach.config.is_none() => {
                return Step::refused(format!(
                    "{name} is read when a chat starts, so it cannot change in this one, \
                     and nothing can be saved from here."
                ))
            }
            Err(super::propose::Refusal::NeedsSaving { name }) if change.keep.is_none() => {
                return Step::refused(super::propose::Refusal::AskedToSave { name }.said())
            }
            Err(refusal @ super::propose::Refusal::NotAValue { .. })
                if self.reach.runtime.is_some()
                    && sheet.find(&change.named).map(|entry| entry.id) == Some(Id::Provider) =>
            {
                return Step::refused(format!(
                    "{} For another model of a provider, name both: PROVIDER/MODEL.",
                    refusal.said()
                ))
            }
            Err(refusal) => return Step::refused(refusal.said()),
        };
        // A model the file does not name goes into it with the move, unless
        // the person keeps the move to this session.
        let missing = match (&proposal.live, &self.reach.relist, &self.reach.config) {
            (Some(Live::Provider(name)), Some(relist), Some(_)) => relist.missing_table(name),
            _ => None,
        };
        match (missing, keep) {
            (Some(table), Keep::Saved) => proposal.edits.insert(0, table),
            (Some(table), Keep::ThisChat) if change.keep.is_none() => proposal.adds = Some(table),
            _ => {}
        }
        proposal.notices = notices;
        if let Some(loosening) = proposal.loosens.clone() {
            let ticket = ChangeId::new();
            let pending = Pending {
                ticket: ticket.clone(),
                name: proposal.name,
                from: proposal.from.clone(),
                to: proposal.to.clone(),
                means: loosening.means,
                word: loosening.word,
            };
            self.waiting = Some((ticket, proposal, keep, None));
            return Step {
                outcome: Some(Outcome::Pending(pending)),
                ..Step::default()
            };
        }
        self.go_ahead(proposal, keep)
    }

    /// Judges a model's proposal. `Ok` is one to put to the person, and
    /// whether they may save it. `Err` is what the model is told when
    /// nobody is asked.
    fn propose(&mut self, ask: &Propose) -> Result<(Proposal, bool, String), String> {
        // A proposal whose call was abandoned is nobody's any more.
        if self
            .asking
            .as_ref()
            .is_some_and(|asked| asked.leash.has_changed().is_err())
        {
            self.asking = None;
        }
        if self.asking.is_some() {
            return Err(
                "Another proposal is in front of the person. Nothing changed. Wait for \
                 their answer."
                    .to_string(),
            );
        }
        if let Some(busy) = self.busy() {
            return Err(busy.to_string());
        }
        let (Some(sheet), Some(_)) = (self.sheet.as_ref(), self.person.as_ref()) else {
            return Err(self.for_the_person(None, &ask.named, &ask.value));
        };
        let proposal = match sheet.propose(&ask.named, &ask.value, Keep::ThisChat) {
            Ok(proposal) => proposal,
            // What is wrong with the name or the value helps the model
            // ask again. Anything else is the person's to change.
            Err(
                refusal @ (super::propose::Refusal::NoSuchSetting { .. }
                | super::propose::Refusal::NotAValue { .. }
                | super::propose::Refusal::Unchanged { .. }),
            ) => return Err(format!("{} Nothing changed.", refusal.said())),
            Err(_) => return Err(self.for_the_person(None, &ask.named, &ask.value)),
        };
        let elsewhere = match &proposal.live {
            Some(Live::Provider(name)) => sheet
                .context
                .providers
                .iter()
                .find(|provider| &provider.name == name)
                .is_none_or(|provider| provider.hosted_at.is_some()),
            Some(Live::Effort(_) | Live::Temperature(_)) => false,
            Some(Live::Approval(_) | Live::Caps | Live::Limits) | None => true,
        };
        let asks = MAY_PROPOSE.iter().any(|(id, _)| *id == proposal.id);
        if !asks || elsewhere || proposal.loosens.is_some() {
            return Err(self.for_the_person(Some(proposal.id), &ask.named, &ask.value));
        }
        if let Some(why) = self.declined.why_not(proposal.id, &proposal.to) {
            return Err(why.to_string());
        }
        let reason = reason_in_full(&ask.reason)?;
        // A provider is where the conversation goes. The person makes
        // one the default themselves.
        let can_save = proposal.id != Id::Provider && self.reach.config.is_some();
        Ok((proposal, can_save, reason))
    }

    /// What a model is told about a change that is the person's to make,
    /// with the command this chat would take for it.
    fn for_the_person(&self, id: Option<Id>, named: &str, value: &str) -> String {
        // Where nothing can be saved, `--save` is no way out.
        let sheet = self.sheet.as_ref().filter(|_| self.reach.config.is_some());
        for_the_person(sheet, id, named, value)
    }

    /// The person answered the proposal in front of them.
    fn answered(&mut self, asked: &Asked, answer: Answer) -> Step {
        // The call went away and the screen took the question down. That
        // is not the person saying no.
        if asked.leash.has_changed().is_err() {
            return Step::refused("The proposal was withdrawn. Nothing changed.");
        }
        match answer {
            Answer::No => {
                self.declined
                    .add(asked.proposal.id, asked.proposal.to.clone());
                Step::refused(DECLINED)
            }
            Answer::Always if asked.can_save => {
                let Some(sheet) = self.sheet.as_ref() else {
                    return Step::refused("The settings are not available.");
                };
                match sheet.propose(&asked.named, &asked.value, Keep::Saved) {
                    Ok(proposal) if proposal.loosens.is_none() => Step {
                        by_model: true,
                        ..self.go_ahead(proposal, Keep::Saved)
                    },
                    Ok(_) => Step::refused(self.for_the_person(
                        Some(asked.proposal.id),
                        &asked.named,
                        &asked.value,
                    )),
                    Err(refusal) => Step::refused(format!("{} Nothing changed.", refusal.said())),
                }
            }
            Answer::Yes | Answer::Always => self.go_ahead(asked.proposal.clone(), Keep::ThisChat),
        }
    }

    /// Carries out the waiting change, if `ticket` names it.
    fn confirm(&mut self, ticket: &ChangeId) -> Step {
        if let Some(busy) = self.busy() {
            return Step::refused(busy);
        }
        match self.waiting.take() {
            Some((waiting, proposal, keep, Some((held, word)))) if waiting == *ticket => Step {
                confirm: Some((proposal, keep, held, word.0)),
                ..Step::default()
            },
            Some((waiting, proposal, keep, None)) if waiting == *ticket => {
                self.go_ahead(proposal, keep)
            }
            other => {
                self.waiting = other;
                Step::refused("That change is no longer waiting. Nothing was changed.")
            }
        }
    }

    /// Drops the waiting change, if `ticket` names it. Answers with the
    /// configuration keeper's ticket when that keeper holds it too.
    fn withdraw(&mut self, ticket: &ChangeId) -> Option<SettingsTicket> {
        if self
            .waiting
            .as_ref()
            .is_some_and(|(waiting, ..)| waiting == ticket)
        {
            let (.., held) = self.waiting.take()?;
            return held.map(|(ticket, _)| ticket);
        }
        None
    }

    /// Carries a change out, or hands it over to be written first when it
    /// is to be saved: it counts as made only once it is in the file.
    fn go_ahead(&mut self, proposal: Proposal, keep: Keep) -> Step {
        // A mode with no desk to take it would be reported and not happen.
        if let Some(Live::Approval(_)) = proposal.live {
            if self.reach.approvals.is_none() {
                return Step::refused(
                    "approval cannot change in this chat: it started with nothing to ask.",
                );
            }
        }
        // The approval mode is the runtime's, also when nothing is saved:
        // the desk takes it from the configuration keeper.
        let the_runtimes = matches!(proposal.live, Some(Live::Approval(_)));
        match keep {
            Keep::ThisChat
                if proposal.adds.is_none() && !(the_runtimes && self.reach.config.is_some()) =>
            {
                self.carry_out(&proposal, keep, None)
            }
            Keep::ThisChat | Keep::Saved => Step {
                save: Some((proposal, keep)),
                ..Step::default()
            },
        }
    }

    /// The runtime's configuration keeper has answered for the change
    /// it was given.
    fn wrote(&mut self, proposal: &Proposal, keep: Keep, outcome: &SettingsOutcome) -> Step {
        if let Some(table) = proposal.adds.clone() {
            // The move is the session's and is made either way. What was to
            // be written is the model it goes to.
            let note = match outcome {
                SettingsOutcome::Changed { .. } => {
                    if let Some(relist) = self.reach.relist.as_mut() {
                        relist.origins.wrote(&[table]);
                    }
                    let file = self.sheet.as_ref().map(|sheet| super::tilde(&sheet.file));
                    format!("The model was added to {}.", file.unwrap_or_default())
                }
                SettingsOutcome::Refused { why } => format!(
                    "The model could not be added to your configuration, so it is only in this \
                     chat. {why}"
                ),
                SettingsOutcome::Held { .. } => format!(
                    "The model is only in this chat. /model {} --save also adds it to your \
                     configuration.",
                    proposal.to
                ),
            };
            let mut noted = proposal.clone();
            noted.notices.insert(0, note);
            return self.carry_out(&noted, keep, None);
        }
        match outcome {
            SettingsOutcome::Changed { note, .. } => self.carry_out(proposal, keep, note.clone()),
            SettingsOutcome::Refused { why } => Step::refused(why.clone()),
            // Handled before this is asked: see the handler.
            SettingsOutcome::Held { .. } => {
                Step::refused("The change is waiting for its word. Nothing was changed.")
            }
        }
    }

    /// Counts a change as made. One to be saved is in the file by now.
    fn carry_out(&mut self, proposal: &Proposal, keep: Keep, note: Option<String>) -> Step {
        let Some(sheet) = self.sheet.as_mut() else {
            return Step::refused("The settings are not available.");
        };
        let saved_to = match keep {
            Keep::Saved => Some(sheet.file.clone()),
            Keep::ThisChat => None,
        };
        let before = sheet.entry(proposal.id).map(|row| Before {
            row: row.clone(),
            provider: sheet.context.provider.clone(),
            own: self.reach.own.clone(),
        });
        sheet.accept(proposal, keep);
        if let (Keep::Saved, Some(relist)) = (keep, self.reach.relist.as_mut()) {
            relist.origins.wrote(&proposal.edits);
        }

        let live = proposal.live.clone();
        if let Some(Live::Provider(name)) = &live {
            self.moved_to(name);
        }
        let Some(sheet) = self.sheet.as_ref() else {
            return Step::refused("The settings are not available.");
        };
        // A change that is not saved is the session's own. One that is
        // saved is the file's, and the session follows the file again. So
        // does a session that went back to what the chat started with.
        let own = keep == Keep::ThisChat && !proposal.back_to_file;
        // Where a provider the chat moved to has its requests sent. The
        // person reads it on the line that reports the move, and the
        // session keeps it for the day the provider is gone.
        let host = match &live {
            Some(Live::Provider(name)) => {
                let moved = sheet.context.providers.iter().find(|p| &p.name == name);
                moved.and_then(|provider| provider.hosted_at.clone())
            }
            _ => None,
        };
        let note = note.or_else(|| proposal.comes_first.clone()).or_else(|| {
            let host = host.as_ref()?;
            Some(format!(
                "From your next message this conversation is sent to {host}."
            ))
        });
        let note = (!proposal.notices.is_empty() || note.is_some()).then(|| {
            let sentences: Vec<&str> = proposal
                .notices
                .iter()
                .map(String::as_str)
                .chain(note.as_deref())
                .collect();
            sentences.join(" ")
        });
        // An approval mode is the runtime's. It is never kept with a
        // session, and neither is anything else here.
        let choice = match &live {
            Some(Live::Provider(name)) => Some(ConversationChoice::Provider(Some(
                ChosenProvider::new(name, host),
            ))),
            Some(Live::Effort(level)) => Some(ConversationChoice::Effort(*level)),
            Some(Live::Temperature(value)) => Some(ConversationChoice::Temperature(*value)),
            Some(Live::Approval(_) | Live::Caps | Live::Limits) | None => None,
        };
        let choose = self
            .reach
            .chat
            .is_some()
            .then_some(choice.clone())
            .flatten();
        let choose = choose.map(|choice| {
            if own {
                ChooseForConversation::new(choice)
            } else {
                ChooseForConversation::as_configured(choice)
            }
        });
        let changed = choice.is_some_and(|choice| {
            if own {
                self.reach.own.keep(choice)
            } else {
                self.reach.own.follow(choice)
            }
        });
        let remember = (changed && self.reach.session.is_some()).then(|| self.reach.own.written());
        // The chat may still say no to it.
        self.before = before.filter(|_| choose.is_some());
        // An open chat says itself when it could not.
        let remembered = remember.is_some() || choose.is_some();
        let in_effect = live.is_some() || (!sheet.in_chat && proposal.when == When::AtOnce);
        let key = sheet
            .entry(proposal.id)
            .and_then(super::Entry::key_shown)
            .unwrap_or_default();
        Step {
            outcome: Some(Outcome::Changed(Changed {
                name: proposal.name,
                from: proposal.from.clone(),
                to: proposal.to.clone(),
                saved_to,
                in_effect: live.is_some(),
                mid_turn: matches!(live, Some(Live::Approval(_))),
                remembered: own && live.is_some() && remembered,
                note,
            })),
            live,
            announce: Some(SettingChanged {
                key,
                value: proposal.value.clone(),
                in_effect,
            }),
            save: None,
            confirm: None,
            by_model: false,
            remember,
            choose,
        }
    }

    /// The runtime's limits changed under the chat. What a later move to
    /// another provider lists is that provider's window as it is now.
    fn limits_changed(&mut self) {
        let (Some(ai), Some(relist)) = (self.reach.runtime.as_ref(), self.reach.relist.as_mut())
        else {
            return;
        };
        for ready in &mut relist.ready {
            ready.window = ai
                .context_window_for(&ready.name)
                .map(|window| window.config().max_tokens)
                .zip(ai.context_window_source(&ready.name));
            ready.summaries = ai.compaction_for(&ready.name).is_some();
        }
        relist.running.tool_rounds = ai.default_max_tool_rounds();
    }

    /// Someone else edited the file. The rows it changed say what the
    /// chat has now and what the next one will have. Answers with what
    /// there is to tell the person.
    fn file_read(&mut self, read: &FileRead) -> Option<FileNews> {
        let sheet = self.sheet.as_mut()?;
        let relist = self.reach.relist.as_mut()?;
        relist.origins.in_file.clone_from(&read.written);
        let provider = sheet.context.provider.clone();
        let made = relist
            .by_config(&read.run, &provider)
            .and_then(|run| Ok((run, relist.by_config(&read.file, &provider)?)));
        let (run, mut next) = match made {
            Ok(made) => made,
            Err(error) => {
                tracing::warn!("the edited file could not be listed: {error}");
                return None;
            }
        };
        sheet.learn(&run.context);
        sheet.context.sandbox_saved = next.context.sandbox_saved;
        // The two are lists of the chat's provider. Which one a new chat
        // starts on is for the file to say.
        if let Some(row) = next.entries.iter_mut().find(|row| row.id == Id::Provider) {
            row.value = read.file.effective_default().map(str::to_string);
            row.shown = row.value.clone().unwrap_or_else(|| "none".to_string());
        }

        let told = &read.told;
        let mut settings = Vec::new();
        for key in &told.taken {
            let row = sheet.with_key(key).zip(run.row(key));
            settings.push(FromTheFile::Taken {
                name: named(row.as_ref().map(|(row, _)| &**row), key),
                values: row.map(|(row, now)| {
                    row.next = None;
                    row.value.clone_from(&now.value);
                    row.source.clone_from(&now.source);
                    (
                        std::mem::replace(&mut row.shown, now.shown.clone()),
                        now.shown.clone(),
                    )
                }),
            });
        }
        // Also a row whose edit was taken back, of which nothing is told.
        for row in &mut sheet.entries {
            let edited = |key: &Vec<String>| {
                told.next_start.contains(key) || told.held.iter().any(|one| one.key == *key)
            };
            let waits = row.next.is_some() || row.key.as_ref().is_some_and(edited);
            if let Some(later) = next.entries.iter().find(|one| one.id == row.id && waits) {
                row.next = (later.shown != row.shown).then(|| later.shown.clone());
            }
        }
        // An edit is told once, where it was made. What still waits from an
        // earlier one is on the list.
        let new = |key: &Vec<String>| read.edited.contains(key);
        for key in told.next_start.iter().filter(|key| new(key)) {
            settings.push(FromTheFile::NextChat {
                name: named(sheet.row(key), key),
                value: next.row(key).map(|row| row.shown.clone()),
            });
        }
        for held in told.held.iter().filter(|held| new(&held.key)) {
            let row = sheet.row(&held.key).zip(next.row(&held.key));
            settings.push(FromTheFile::Held {
                name: named(row.map(|(row, _)| row), &held.key),
                values: row.map(|(here, later)| (here.shown.clone(), later.shown.clone())),
                means: held.means.clone(),
                command: row.and_then(|(here, later)| {
                    let value = later.value.as_deref().unwrap_or("default");
                    let keep = sheet.keeps(here.word, value);
                    sheet
                        .propose(here.word, value, keep)
                        .is_ok()
                        .then(|| format!("/settings {} {value}", here.word))
                }),
            });
        }
        (!settings.is_empty()).then(|| FileNews {
            file: sheet.file.clone(),
            settings,
        })
    }

    /// The chat is on another provider from its next message. What the
    /// list says of the model, its window and the provider's own settings
    /// is read again for that provider. A value the session or a flag
    /// gave stays: it is sent to whichever provider answers.
    fn moved_to(&mut self, provider: &str) {
        let (Some(sheet), Some(relist)) = (self.sheet.as_mut(), self.reach.relist.as_ref()) else {
            return;
        };
        let fresh = match relist.sheet(provider) {
            Ok(fresh) => fresh,
            Err(error) => {
                tracing::warn!("the settings could not be listed for {provider}: {error}");
                return;
            }
        };
        for new in fresh.entries {
            let Some(old) = sheet.entries.iter_mut().find(|old| old.id == new.id) else {
                continue;
            };
            match new.id {
                Id::Model | Id::AnswerLimit | Id::ApiKey | Id::Window | Id::Summaries => {
                    // A value saved for the next chat is still waiting.
                    let next = old.next.take();
                    *old = new;
                    old.next = next;
                }
                // Kept under the provider's own name.
                Id::Price | Id::ProviderCap | Id::TokenCap => *old = new,
                Id::Effort | Id::Temperature => {
                    let own = matches!(
                        old.source,
                        Source::ThisSession | Source::ThisChat | Source::Flag(_)
                    );
                    if own {
                        old.kind = new.kind;
                        old.key = new.key;
                    } else {
                        *old = new;
                    }
                }
                _ => {}
            }
        }
        sheet.learn(&fresh.context);
        sheet.context.provider = fresh.context.provider;
        sheet.context.started_with = fresh.context.started_with;
    }

    /// The store answered a request to remember a change. The change was
    /// made either way: one that could not be kept says so.
    ///
    /// `failed` is why it was not kept. A store that never answers ends
    /// the same way, so that the keeper is not left waiting for it.
    fn remembered(&mut self, failed: Option<String>) -> Step {
        let Some((mut outcome, announce, _)) = self.remembering.take() else {
            return Step::default();
        };
        if let (Some(why), Outcome::Changed(changed)) = (failed, &mut outcome) {
            changed.remembered = false;
            changed.note = Some(format!(
                "The session could not remember this, so it lasts until this chat closes: {why}"
            ));
        }
        Step {
            outcome: Some(outcome),
            announce,
            ..Step::default()
        }
    }

    /// The open chat goes on with what it had, and so does the list. What
    /// was saved is in the file all the same, for the next chat.
    fn not_taken(&mut self, why: &str) -> Step {
        let Some((outcome, announce, _)) = self.remembering.take() else {
            return Step::default();
        };
        let why = format!("This chat did not take it: {why}.");
        let changed = match outcome {
            Outcome::Changed(changed) => Some(changed),
            _ => None,
        };
        let saved = changed.filter(|changed| changed.saved_to.is_some());
        if let Some(Before { row, provider, own }) = self.before.take() {
            self.reach.own = own;
            if row.id == Id::Provider {
                self.moved_to(&provider);
            }
            let rows = self.sheet.iter_mut().flat_map(|sheet| &mut sheet.entries);
            for now in rows.filter(|now| now.id == row.id) {
                now.clone_from(&row);
                if let Some(saved) = &saved {
                    now.next = Some(saved.to.clone());
                }
            }
        }
        let Some(saved) = saved else {
            return Step::refused(why);
        };
        Step {
            outcome: Some(Outcome::Changed(Changed {
                in_effect: false,
                remembered: false,
                note: Some(why),
                ..saved
            })),
            announce: announce.map(|told| SettingChanged {
                in_effect: false,
                ..told
            }),
            ..Step::default()
        }
    }

    /// The open chat has answered for the choice it was told.
    fn chosen(&mut self, made: &ChoiceMade) -> Step {
        match made {
            ChoiceMade::UntilClosed { why: Some(why) } => self.remembered(Some(why.clone())),
            ChoiceMade::UntilClosed { why: None } => {
                // It is saved nowhere, which the person knows of the chat.
                if let Some((Outcome::Changed(changed), ..)) = &mut self.remembering {
                    changed.remembered = false;
                }
                self.remembered(None)
            }
            ChoiceMade::Refused(why) => self.not_taken(&why.to_string()),
            _ => self.remembered(None),
        }
    }
}

/// What the person calls the setting: its name in the list, or the key
/// of one that is not listed.
fn named(row: Option<&super::Entry>, key: &[String]) -> String {
    row.map_or_else(|| key.join("."), |row| row.name.to_string())
}

/// What a request is told while an earlier change is still being written.
const STILL_SAVING: &str = "An earlier change is still being saved. Try again in a moment.";

/// The same, while a model is being added.
const STILL_ADDING: &str = "A model is still being added. Try again in a moment.";

/// Hands the change a step decided to save to the runtime's configuration
/// keeper, the one writer of the file. The request carries this keeper's
/// own address, so the answer arrives as a message and nothing is waited
/// for here. The person asked for exactly this change in the chat and
/// gave its word where it loosens something, which is what
/// [`Caller::Person`] says.
fn save(
    actor: &mut ManagedActor<Started, Keeper>,
    (proposal, keep): (Proposal, Keep),
    reply: OutboundEnvelope,
    by: Caller,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>> {
    let Some(config) = actor.model.reach.config.clone() else {
        return Reply::pending(async move {
            reply
                .send(Outcome::Refused(
                    "Settings cannot be saved from here. Nothing was changed.".to_string(),
                ))
                .await;
        });
    };
    // A move that stays with the session may still add the model it goes
    // to, and that alone, to the file.
    let (edits, writes) = match &proposal.adds {
        Some(table) => (std::slice::from_ref(table), Keep::Saved),
        None => (proposal.edits.as_slice(), keep),
    };
    let changes: Vec<SettingChange> = edits
        .iter()
        .map(|edit| SettingChange {
            key: edit.key.clone(),
            value: match &edit.change {
                config_file::Change::Set(value) => Some(value.clone()),
                config_file::Change::Remove => None,
            },
        })
        .collect();
    // A change this keeper asked a word for has had it typed by now.
    let typed = proposal
        .loosens
        .as_ref()
        .map(|loosens| loosens.word.clone());
    actor.model.saving = Some(Saving {
        proposal,
        keep,
        reply,
        typed,
    });
    actor.model.saving_for_model = by == Caller::Model;
    let request = actor.handle().create_envelope(Some(config.reply_address()));
    let change = match writes {
        Keep::Saved => ChangeSettings::saved(changes, by),
        Keep::ThisChat => ChangeSettings::for_this_run(changes, by),
    };
    Reply::pending(async move { request.send(change).await })
}

/// What is said of a model that its provider does not list, which may be a
/// name that was typed wrong.
fn not_on_its_list(adding: &Adding, name: &str) -> String {
    let Adding { entry, model, .. } = adding;
    let mut said = format!("'{entry}' does not list a model '{model}', so it may refuse it.");
    if adding.change.keep != Some(Keep::ThisChat) {
        said.push_str(&format!(
            " If the name is wrong, go back with /model and take the section of '{name}' out of \
             the file."
        ));
    }
    said
}

/// Asks the runtime for a model it does not have yet, for the move that
/// `change` is. The answer comes back as a message, and the move goes on
/// from there.
fn add(
    actor: &mut ManagedActor<Started, Keeper>,
    (entry, model): (String, String),
    change: Change,
    reply: OutboundEnvelope,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>> {
    // A new request replaces one that was waiting: the person moved on.
    actor.model.waiting = None;
    let Some(ai) = actor.model.reach.runtime.as_ref() else {
        return Reply::ready();
    };
    let own = actor.handle().clone();
    let request = own.create_envelope(Some(ai.provider_registry().reply_address()));
    let wanted = AddModel::new(&entry, &model, Caller::Person);
    actor.model.added += 1;
    // Fires whether or not the model runs by then. One that does finds
    // nothing waiting, or a later request.
    let added = actor.model.added;
    let _overdue = own.send_after(NotAdded { added }, ADD_WAIT);
    actor.model.adding = Some(Adding {
        entry,
        model,
        change,
        reply,
    });
    Reply::pending(async move { request.send(wanted).await })
}

/// Sends the configuration keeper the word a person typed for the change
/// it holds. Its answer comes back as a message, like that of a save.
fn confirm_held(
    actor: &mut ManagedActor<Started, Keeper>,
    (proposal, keep): (Proposal, Keep),
    reply: OutboundEnvelope,
    ticket: SettingsTicket,
    word: String,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>> {
    let Some(config) = actor.model.reach.config.clone() else {
        return Reply::pending(async move {
            reply
                .send(Outcome::Refused(
                    "Settings cannot be saved from here. Nothing was changed.".to_string(),
                ))
                .await;
        });
    };
    actor.model.saving = Some(Saving {
        proposal,
        keep,
        reply,
        typed: None,
    });
    let request = actor.handle().create_envelope(Some(config.reply_address()));
    Reply::pending(async move { request.send(ConfirmChange { ticket, word }).await })
}

/// Finishes a step in a handler: a change to be saved goes to be written,
/// and anything else is carried out and answered.
fn settle(
    actor: &mut ManagedActor<Started, Keeper>,
    mut step: Step,
    reply: OutboundEnvelope,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>> {
    if let Some(change) = step.save.take() {
        // A change the person agreed to at a model's proposal is still
        // the model's: the configuration keeper holds it to the few keys
        // a model may ask about.
        let by = if step.by_model {
            Caller::Model
        } else {
            Caller::Person
        };
        return save(actor, change, reply, by);
    }
    if let Some((proposal, keep, ticket, word)) = step.confirm.take() {
        return confirm_held(actor, (proposal, keep), reply, ticket, word);
    }
    Reply::pending(finish(actor, step, reply))
}

/// Carries out what a step decided: tells the owning actor, answers the
/// asker, and announces the change. In that order, so that by the time a
/// person reads "changed", it has been sent to whoever applies it.
///
/// A change the session is to remember goes to the store first, and is
/// answered when the store has: see [`Keeper::remembered`]. The request
/// carries the keeper's own address, so the answer arrives as a message
/// and the keeper waits for nothing.
fn finish(
    actor: &mut ManagedActor<Started, Keeper>,
    mut step: Step,
    reply: OutboundEnvelope,
) -> BoxFuture<'static, ()> {
    let reach = actor.model.reach.clone();
    let broker = actor.broker().clone();
    if let (Some(choice), Some(chat)) = (step.choose.take(), reach.chat.clone()) {
        // The chat answers once it is kept, and a chat that does not is
        // given up on as a store is.
        if let Some(outcome) = step.outcome.take() {
            actor.model.remembering = Some((outcome, step.announce.take(), reply));
            actor.model.asked += 1;
            let asked = actor.model.asked;
            let _overdue = actor.handle().send_after(Overdue { asked }, STORE_WAIT);
        }
        let me = actor.handle().clone();
        return async move {
            if let Some(running) = chat.running().await {
                let request = me.create_envelope(Some(running.reply_address()));
                request.send(choice).await;
            }
        }
        .boxed();
    }
    let keeping = match (step.remember.take(), reach.session.clone()) {
        (Some(settings), Some(session)) => step.outcome.take().map(|outcome| {
            actor.model.remembering = Some((outcome, step.announce.take(), reply.clone()));
            actor.model.asked += 1;
            // Fires whether or not the store answers. One that answered
            // in time finds nothing waiting, or a later request.
            let asked = actor.model.asked;
            let _overdue = actor.handle().send_after(Overdue { asked }, STORE_WAIT);
            let request = actor
                .handle()
                .create_envelope(Some(session.store.reply_address()));
            (request, session.name, settings)
        }),
        _ => None,
    };
    async move {
        // The open chat takes the other choices, and the accountant hears of a
        // saved cap from the library's keeper.
        if let Some(Live::Approval(mode)) = step.live {
            match (&reach.config, &reach.approvals) {
                // The configuration keeper has announced it. Once the
                // broker has passed that on, the desk rules on every later
                // call by the new mode, and the person can be told so.
                (Some(_), _) => {
                    if let Err(error) = broker.ask(FlushBroadcasts).await {
                        tracing::warn!("the approval desk may hear of its mode late: {error}");
                    }
                }
                (None, Some(approvals)) => {
                    approvals.set_mode(mode).await;
                }
                (None, None) => {}
            }
        }
        if let Some((request, name, settings)) = keeping {
            request.send(SaveSessionSettings { name, settings }).await;
            return;
        }
        if let Some(outcome) = step.outcome {
            reply.send(outcome).await;
        }
        if let Some(changed) = step.announce {
            broker.broadcast(changed).await;
        }
    }
    .boxed()
}

/// Starts the keeper of `sheet`.
pub(crate) async fn start(runtime: &mut ActorRuntime, sheet: Sheet, reach: Reach) -> ActorHandle {
    let mut keeper = runtime.new_actor_with_name::<Keeper>("settings_keeper".to_string());
    keeper.model.sheet = Some(sheet);
    keeper.model.reach = reach;

    // Looked at through a mutating handler, so the answer includes every
    // change sent before it.
    keeper.mutate_on::<Look>(|actor, ctx| {
        let sheet = actor.model.sheet.clone();
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            if let Some(sheet) = sheet {
                reply.send(sheet).await;
            }
        })
    });
    keeper.mutate_on_sync::<crate::facade::LimitsChanged>(|actor, _| {
        actor.model.limits_changed();
    });
    keeper.mutate_on_sync::<ConfigHeld>(|actor, ctx| {
        if let Some(relist) = actor.model.reach.relist.as_mut() {
            relist.follow(&ctx.message().after);
        }
    });
    keeper.mutate_on::<FileRead>(|actor, ctx| {
        let read = ctx.message();
        let news = actor.model.file_read(read);
        // What the chat uses from now on is announced as after a change
        // made here: the status row follows the approval mode and the cap.
        let sheet = actor.model.sheet.as_ref();
        let taken: Vec<SettingChanged> = read
            .told
            .taken
            .iter()
            .filter_map(|key| sheet?.row(key))
            .map(|row| SettingChanged {
                key: row.key_shown().unwrap_or_default(),
                value: row.value.clone().or_else(|| {
                    // The mode a chat asks by when nothing names one.
                    (row.id == Id::Approval).then(|| ApprovalMode::Ask.as_str().to_string())
                }),
                in_effect: true,
            })
            .collect();
        let broker = actor.broker().clone();
        Reply::pending(async move {
            for changed in taken {
                broker.broadcast(changed).await;
            }
            if let Some(news) = news {
                broker.broadcast(news).await;
            }
        })
    });
    keeper.mutate_on::<Change>(|actor, ctx| {
        let change = ctx.message();
        if actor.model.busy().is_none() {
            if let Some(to_add) = actor.model.not_running(change) {
                return add(actor, to_add, change.clone(), ctx.reply_envelope());
            }
        }
        let step = actor.model.change(ctx.message());
        settle(actor, step, ctx.reply_envelope())
    });
    keeper.mutate_on::<ModelAdded>(|actor, ctx| {
        let Some(adding) = actor.model.adding.take() else {
            return Reply::ready();
        };
        let step = match ctx.message() {
            ModelAdded::Added {
                name,
                notices,
                listed,
            } => {
                let mut notices = notices.clone();
                if *listed == Some(false) {
                    notices.insert(0, not_on_its_list(&adding, name));
                }
                actor.model.model_runs(&adding, name, &notices)
            }
            ModelAdded::Refused { why } => Step::refused(why.clone()),
        };
        settle(actor, step, adding.reply)
    });
    keeper.mutate_on::<NotAdded>(|actor, ctx| {
        if ctx.message().added != actor.model.added {
            return Reply::ready();
        }
        let Some(adding) = actor.model.adding.take() else {
            return Reply::ready();
        };
        let why = format!(
            "'{}' has not answered for the model '{}'. Try again in a moment.",
            adding.entry, adding.model
        );
        settle(actor, Step::refused(why), adding.reply)
    });
    keeper.mutate_on::<Confirm>(|actor, ctx| {
        let step = actor.model.confirm(&ctx.message().ticket);
        settle(actor, step, ctx.reply_envelope())
    });
    keeper.mutate_on::<SettingsOutcome>(|actor, ctx| {
        let Some(saving) = actor.model.saving.take() else {
            return Reply::ready();
        };
        let Saving {
            proposal,
            keep,
            reply,
            typed,
        } = saving;
        let for_model = std::mem::take(&mut actor.model.saving_for_model);
        if let (true, SettingsOutcome::Held { ticket, .. }) = (for_model, ctx.message()) {
            // A word is the person's to type. A model's proposal never
            // waits for one: the change is dropped, and the model is told
            // neither the word nor that there is one.
            let config = actor.model.reach.config.clone();
            let ticket = ticket.clone();
            let why = actor
                .model
                .for_the_person(Some(proposal.id), proposal.name, &proposal.to);
            return Reply::pending(async move {
                if let Some(config) = config {
                    config.send(WithdrawChange { ticket }).await;
                }
                reply.send(Outcome::Refused(why)).await;
            });
        }
        if let (Some(_), SettingsOutcome::Held { ticket, .. }) = (&proposal.adds, ctx.message()) {
            // The word would be for the file only, and the move does not
            // wait for that. The answer says how to have both.
            let config = actor.model.reach.config.clone();
            let ticket = ticket.clone();
            let step = actor.model.wrote(&proposal, keep, ctx.message());
            let moved = settle(actor, step, reply);
            return Reply::pending(async move {
                if let Some(config) = config {
                    config.send(WithdrawChange { ticket }).await;
                }
                moved.await;
            });
        }
        if let SettingsOutcome::Held {
            ticket,
            word,
            means,
        } = ctx.message()
        {
            // The configuration keeper holds the change for a word. The
            // person typed that very word for this change a moment ago,
            // when this keeper asked: it is passed on. Any other word is
            // for the person to type.
            if typed.as_deref().map(String::as_str) == Some(word.as_str()) {
                return confirm_held(actor, (proposal, keep), reply, ticket.clone(), word.clone());
            }
            let own = ChangeId::new();
            let pending = Pending {
                ticket: own.clone(),
                name: proposal.name,
                from: proposal.from.clone(),
                to: proposal.to.clone(),
                means: means.clone().into(),
                word: word.clone().into(),
            };
            actor.model.waiting = Some((
                own,
                proposal,
                keep,
                Some((ticket.clone(), word.clone().into())),
            ));
            return Reply::pending(async move { reply.send(Outcome::Pending(pending)).await });
        }
        let step = actor.model.wrote(&proposal, keep, ctx.message());
        Reply::pending(finish(actor, step, reply))
    });
    keeper.mutate_on::<ChoiceMade>(|actor, ctx| {
        let Some(reply) = actor
            .model
            .remembering
            .as_ref()
            .map(|(.., reply)| reply.clone())
        else {
            return Reply::ready();
        };
        let step = actor.model.chosen(ctx.message());
        Reply::pending(finish(actor, step, reply))
    });
    keeper.mutate_on_sync::<AttachChat>(|actor, ctx| {
        actor.model.reach.chat = Some(ctx.message().chat.clone());
    });
    keeper.mutate_on::<OperationCompleted>(|actor, ctx| {
        let Some(reply) = actor
            .model
            .remembering
            .as_ref()
            .map(|(_, _, asker)| asker.clone())
        else {
            return Reply::ready();
        };
        let failed = ctx.message().result.as_ref().err().map(ToString::to_string);
        let step = actor.model.remembered(failed);
        Reply::pending(finish(actor, step, reply))
    });
    keeper.mutate_on::<Overdue>(|actor, ctx| {
        let waiting = actor
            .model
            .remembering
            .as_ref()
            .filter(|_| ctx.message().asked == actor.model.asked)
            .map(|(_, _, asker)| asker.clone());
        let Some(reply) = waiting else {
            return Reply::ready();
        };
        let step = actor
            .model
            .remembered(Some("the session's store did not answer".to_string()));
        Reply::pending(finish(actor, step, reply))
    });
    keeper.mutate_on::<Propose>(|actor, ctx| {
        let reply = ctx.reply_envelope();
        let ask = ctx.message();
        let judged = actor.model.propose(ask);
        let ((proposal, can_save, reason), person) = match (judged, actor.model.person.clone()) {
            (Ok(judged), Some(person)) => (judged, person),
            (Ok(_), None) => {
                let why = actor.model.for_the_person(None, &ask.named, &ask.value);
                return Reply::pending(async move { reply.send(Outcome::Refused(why)).await });
            }
            (Err(why), _) => {
                return Reply::pending(async move { reply.send(Outcome::Refused(why)).await });
            }
        };
        actor.model.questions += 1;
        // Counted down from the top, so that no ticket is one of the
        // approval desk's, which the screen keeps in the same place.
        let ticket = u64::MAX - actor.model.questions;
        let question = SettingQuestion {
            ticket,
            name: proposal.name,
            from: proposal.from.clone(),
            to: proposal.to.clone(),
            reason,
            can_save,
            leash: ask.leash.clone(),
        };
        actor.model.asking = Some(Asked {
            ticket,
            named: ask.named.clone(),
            value: ask.value.clone(),
            proposal,
            can_save,
            reply,
            leash: ask.leash.clone(),
        });
        // The answer comes back here as a message, and is the only thing
        // that carries the change out.
        let asked = actor.handle().create_envelope(Some(person.reply_address()));
        Reply::pending(async move { asked.send(question).await })
    });
    keeper.mutate_on::<Answered>(|actor, ctx| {
        let Answered { ticket, answer, .. } = ctx.message();
        let Some(asked) = actor.model.asking.take_if(|asked| asked.ticket == *ticket) else {
            return Reply::ready();
        };
        let step = actor.model.answered(&asked, *answer);
        settle(actor, step, asked.reply)
    });
    keeper.mutate_on_sync::<Staffed>(|actor, ctx| {
        actor.model.person = Some(ctx.message().person.clone());
    });
    keeper.mutate_on_sync::<PersonSpoke>(|actor, _| {
        actor.model.declined.clear();
    });
    keeper.mutate_on_sync::<SignedIn>(|actor, ctx| {
        // Only a chat with a plan lists the sign-in, and only that row
        // changes.
        let row = actor
            .model
            .sheet
            .as_mut()
            .and_then(|sheet| sheet.entries.iter_mut().find(|e| e.id == Id::SignIn));
        if let Some(row) = row {
            row.shown = super::catalog::sign_in_shown(ctx.message().signed_in);
        }
    });
    keeper.mutate_on::<Withdraw>(|actor, ctx| {
        let held = actor.model.withdraw(&ctx.message().ticket);
        let config = actor.model.reach.config.clone();
        Reply::pending(async move {
            if let (Some(ticket), Some(config)) = (held, config) {
                config.send(WithdrawChange { ticket }).await;
            }
        })
    });
    if keeper.model.reach.runtime.is_some() {
        keeper
            .handle()
            .subscribe::<crate::facade::LimitsChanged>()
            .await;
    }
    if keeper.model.reach.relist.is_some() {
        keeper.handle().subscribe::<ConfigHeld>().await;
        keeper.handle().subscribe::<FileRead>().await;
    }
    keeper.start().await
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::catalog::tests::{running, sheet_of, FILE};
    use super::*;
    use crate::config::tool::{DECLINED_ALREADY, DECLINED_TWICE, REASON_MAX_CHARS};

    /// The sheet of a chat, for the tests of what shows it.
    pub(crate) fn a_sheet() -> Sheet {
        sheet_of(FILE, Some(&running()))
    }

    /// What the keeper answers when asked to approve every tool call.
    pub(crate) fn a_pending_change() -> Outcome {
        let mut keeper = Keeper {
            sheet: Some(a_sheet()),
            ..Keeper::default()
        };
        keeper
            .change(&change("approval", "auto", Keep::ThisChat))
            .outcome
            .expect("an outcome")
    }

    use crate::actor_host::ActorHost;
    use crate::approval::desk::ApprovalRules;
    use crate::config::keeper::{ConfigKeeper, Kept};
    use crate::policy::{ApprovalDecision, ToolInvocation};
    use crate::types::{CorrelationId, TurnId};

    /// The runtime's configuration keeper for a chat on `file`, as the
    /// launch starts it, with its locks kept in `locks`.
    async fn config_keeper(
        runtime: &mut ActorRuntime,
        file: &std::path::Path,
        locks: &std::path::Path,
    ) -> ActorHandle {
        let config = crate::config::from_str(FILE).expect("a configuration");
        let kept = Kept {
            turns: Some(config_file::Turns::kept_in(locks)),
            ..Kept::of(&config, Some(file.to_path_buf()))
        };
        ConfigKeeper::spawn(runtime, kept).await
    }

    fn bash() -> ToolInvocation {
        ToolInvocation {
            tool_name: "bash".to_string(),
            arguments: serde_json::json!({"command": "ls"}),
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            conversation: None,
            agent: None,
            delegated_by: None,
        }
    }

    /// A keeper whose sheet saves to a file in `folder`, and the approvals
    /// it changes.
    async fn keeper_in(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
    ) -> (ActorHandle, Approvals, PathBuf) {
        let file = folder.join("config.toml");
        std::fs::write(&file, FILE).expect("the person's file");
        // The chat was started with `--approval deny`.
        let mut chat = running();
        chat.approval = ApprovalMode::Deny;
        let mut sheet = sheet_of(FILE, Some(&chat));
        sheet.file.clone_from(&file);
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Deny,
            preapproved: Vec::new(),
        });
        approvals
            .open(
                runtime,
                approvals.named_under(&crate::config::ActonAIConfig::default()),
                None,
                crate::secrets::Secrets::default(),
            )
            .await;
        let reach = Reach {
            approvals: Some(approvals.clone()),
            chat: None,
            own: ConversationSettings::default(),
            config: Some(config_keeper(runtime, &file, &folder.join("locks")).await),
            session: None,
            relist: None,
            runtime: None,
        };
        (start(runtime, sheet, reach).await, approvals, file)
    }

    /// Stands where the screen does: sees each proposal, and answers it
    /// when told what to say.
    #[acton_actor]
    struct Person {
        seen: Option<tokio::sync::mpsc::UnboundedSender<SettingQuestion>>,
        open: Option<(u64, OutboundEnvelope)>,
    }

    /// What the person at the screen presses.
    #[acton_message]
    struct Press(Answer);

    type Questions = tokio::sync::mpsc::UnboundedReceiver<SettingQuestion>;

    const TWO_LOCAL: &str = "\n[providers.other]\ntype = \"openai-compatible\"\nmodel = \"m\"\n\
                             base_url = \"http://127.0.0.1:2/v1\"\n";

    /// A keeper with a person at its screen, in a chat where every call
    /// is approved unasked and the settings tool is approved in writing
    /// besides. Also the person, the questions they are shown, and the
    /// file.
    async fn keeper_with_a_person(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
    ) -> (ActorHandle, ActorHandle, Questions, PathBuf) {
        let text = format!("{FILE}{TWO_LOCAL}");
        let file = folder.join("config.toml");
        std::fs::write(&file, &text).expect("the person's file");
        let mut chat = running();
        chat.approval = ApprovalMode::Auto;
        let mut sheet = sheet_of(&text, Some(&chat));
        sheet.file.clone_from(&file);
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Auto,
            preapproved: vec![crate::approval::SETTINGS_TOOL.to_string()],
        });
        approvals
            .open(
                runtime,
                approvals.named_under(&crate::config::ActonAIConfig::default()),
                None,
                crate::secrets::Secrets::default(),
            )
            .await;
        let config = crate::config::from_str(&text).expect("a configuration");
        let kept = Kept {
            turns: Some(config_file::Turns::kept_in(&folder.join("locks"))),
            ..Kept::of(&config, Some(file.clone()))
        };
        let reach = Reach {
            approvals: Some(approvals),
            chat: None,
            own: ConversationSettings::default(),
            config: Some(ConfigKeeper::spawn(runtime, kept).await),
            session: None,
            relist: None,
            runtime: None,
        };
        let keeper = start(runtime, sheet, reach).await;

        let (seen, questions) = tokio::sync::mpsc::unbounded_channel();
        let mut person = runtime.new_actor::<Person>();
        person.model.seen = Some(seen);
        person.mutate_on_sync::<SettingQuestion>(|actor, ctx| {
            let question = ctx.message().clone();
            actor.model.open = Some((question.ticket, ctx.reply_envelope()));
            if let Some(seen) = &actor.model.seen {
                let _ = seen.send(question);
            }
        });
        person.mutate_on::<Press>(|actor, ctx| {
            let answer = ctx.message().0;
            let open = actor.model.open.take();
            Reply::pending(async move {
                if let Some((ticket, asker)) = open {
                    asker.send(Answered::new(ticket, answer)).await;
                }
            })
        });
        let person = person.start().await;
        keeper
            .send(Staffed {
                person: person.clone(),
            })
            .await;
        (keeper, person, questions, file)
    }

    /// A proposal as the tool sends it, and what keeps its call alive.
    fn proposal(named: &str, value: &str) -> (Propose, watch::Sender<()>) {
        let (held, leash) = watch::channel(());
        let propose = Propose {
            named: named.to_string(),
            value: value.to_string(),
            reason: "the task needs steadier answers".to_string(),
            leash,
        };
        (propose, held)
    }

    async fn temperature_of(keeper: &ActorHandle) -> String {
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        sheet.entry(Id::Temperature).expect("listed").shown.clone()
    }

    /// The person's key is the only thing that makes a model's change.
    /// Approving every call unasked, and the tool in writing, changes
    /// nothing about that: the proposal is put to them, nothing happens
    /// while it waits, and their yes is what carries it out.
    #[tokio::test]
    async fn a_models_proposal_changes_nothing_until_the_person_says_yes() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, person, mut questions, file) =
            keeper_with_a_person(&mut runtime, folder.path()).await;

        let (propose, _held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(propose).await });
        let question = questions.recv().await.expect("the person is asked");
        assert_eq!(question.name, "temperature");
        assert_eq!(
            (question.from.as_str(), question.to.as_str()),
            ("0.7", "0.2")
        );
        assert_eq!(question.reason, "the task needs steadier answers");
        assert!(question.can_save);

        // Asked, and not answered: the value is what it was, in the chat
        // and in the file, and the tool call is still waiting.
        assert_eq!(temperature_of(&keeper).await, "0.7");
        assert!(!asked.is_finished());
        let written = std::fs::read_to_string(&file).expect("the file");
        assert!(written.contains("temperature = 0.7"), "{written}");

        person.send(Press(Answer::Yes)).await;
        let outcome = asked.await.expect("joined").expect("answered");
        let Outcome::Changed(changed) = outcome else {
            panic!("the person said yes: {outcome:?}");
        };
        assert!(
            changed.in_effect && changed.saved_to.is_none(),
            "{changed:?}"
        );
        assert_eq!(temperature_of(&keeper).await, "0.2");
        let written = std::fs::read_to_string(&file).expect("the file");
        assert!(
            written.contains("temperature = 0.7"),
            "kept to the chat: {written}"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// "Save as the default" writes the file, as the model's change: the
    /// configuration keeper holds it to the keys a model may ask about.
    #[tokio::test]
    async fn a_proposal_the_person_saves_is_written_to_the_file() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, person, mut questions, file) =
            keeper_with_a_person(&mut runtime, folder.path()).await;

        let (propose, _held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(propose).await });
        questions.recv().await.expect("the person is asked");
        person.send(Press(Answer::Always)).await;
        let outcome = asked.await.expect("joined").expect("answered");
        let Outcome::Changed(changed) = outcome else {
            panic!("the person said to save it: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        let written = std::fs::read_to_string(&file).expect("the file");
        assert!(written.contains("temperature = 0.2"), "{written}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// After a no the model is told so, and the same proposal is turned
    /// away without a second question until the person has spoken.
    #[tokio::test]
    async fn a_declined_proposal_is_not_asked_again_until_the_person_speaks() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, person, mut questions, _file) =
            keeper_with_a_person(&mut runtime, folder.path()).await;

        let (propose, _held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(propose).await });
        questions.recv().await.expect("the person is asked");
        person.send(Press(Answer::No)).await;
        let outcome = asked.await.expect("joined").expect("answered");
        assert_eq!(outcome_text(&outcome), DECLINED);
        assert_eq!(temperature_of(&keeper).await, "0.7");

        let (again, _held) = proposal("temperature", "0.2");
        let outcome = keeper.ask(again).await.expect("answered");
        assert_eq!(outcome_text(&outcome), DECLINED_ALREADY);
        assert!(questions.try_recv().is_err(), "nobody was asked");

        // Another value is another proposal, once.
        let (other, _other_held) = proposal("temperature", "0.3");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(other).await });
        questions.recv().await.expect("asked about the other value");
        person.send(Press(Answer::No)).await;
        asked.await.expect("joined").expect("answered");

        // After two noes no value for that setting is put to them, and
        // another setting still is.
        for value in ["0.21", "0.22", "1"] {
            let (next, _held) = proposal("temperature", value);
            let outcome = keeper.ask(next).await.expect("answered");
            assert_eq!(outcome_text(&outcome), DECLINED_TWICE);
        }
        assert!(questions.try_recv().is_err(), "nobody was asked");
        let (elsewhere, _elsewhere_held) = proposal("provider", "other");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(elsewhere).await });
        questions.recv().await.expect("asked about another setting");
        person.send(Press(Answer::No)).await;
        asked.await.expect("joined").expect("answered");

        keeper.send(PersonSpoke).await;
        let (again, _held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(again).await });
        questions
            .recv()
            .await
            .expect("asked again once they have spoken");
        person.send(Press(Answer::Yes)).await;
        let outcome = asked.await.expect("joined").expect("answered");
        assert!(matches!(outcome, Outcome::Changed(_)), "{outcome:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Every command the model can be given for the person is one the
    /// chat takes as typed: read by the chat's own parser and judged the
    /// way the keeper judges a typed change, none is turned away for want
    /// of `--save` or for carrying it.
    #[test]
    fn every_command_given_for_the_person_is_one_the_chat_takes() {
        use super::super::propose::Refusal;
        use super::super::Kind;
        use crate::cli::chat_ui::settings_view::{parse, Ask};

        let sheet = sheet_of(FILE, Some(&running()));
        let mut saved = Vec::new();
        for entry in &sheet.entries {
            let mut values: Vec<String> = match &entry.kind {
                Kind::Choice(choices) => choices.iter().map(|c| c.value.clone()).collect(),
                Kind::Whole { least, most } => vec![least.to_string(), most.to_string()],
                Kind::Decimal { least, most } => vec![least.to_string(), most.to_string()],
                Kind::Dollars => vec!["0.5".to_string(), "5000".to_string()],
                Kind::Price => vec!["3/15".to_string(), "0/0.075".to_string()],
                Kind::Text | Kind::Fixed(_) => vec!["something".to_string()],
            };
            values.extend(["default", "on", "off", "none"].map(String::from));
            for value in values {
                let told = for_the_person(Some(&sheet), Some(entry.id), entry.word, &value);
                let command = told.split('`').nth(1).expect("a command in backticks");
                let Some(arguments) = command.strip_prefix("/settings ") else {
                    assert!(command.starts_with("/model "), "{command}");
                    continue;
                };
                let Ask::Change(change) = parse(arguments) else {
                    panic!("`{command}` does not read as a change");
                };
                assert_eq!((change.named.as_str(), &change.value), (entry.word, &value));
                let keep = change
                    .keep
                    .unwrap_or_else(|| sheet.keeps(&change.named, &change.value));
                let judged = sheet.propose(&change.named, &change.value, keep);
                assert!(
                    !matches!(judged, Err(Refusal::NeedsSaving { .. })),
                    "`{command}` is turned away: {}",
                    judged
                        .err()
                        .map(|refusal| refusal.said())
                        .unwrap_or_default()
                );
                if change.keep == Some(Keep::Saved) {
                    // `--save` is there only where the chat would have
                    // asked for it.
                    assert!(
                        matches!(
                            sheet.propose(&change.named, &change.value, Keep::ThisChat),
                            Err(Refusal::NeedsSaving { .. })
                        ),
                        "`{command}` needs no --save"
                    );
                    saved.push(command.to_string());
                }
            }
        }
        // The sandbox is read when a chat starts, and turning it off takes
        // away something that holds the model back. Where there is none
        // unless the file sets one up, there is nothing to turn off.
        assert_eq!(
            saved.contains(&"/settings sandbox off --save".to_string()),
            crate::safe_defaults::SANDBOX_BY_DEFAULT,
            "{saved:?}"
        );
        // With nothing to save to, `--save` is no way out.
        let told = for_the_person(None, Some(Id::Sandbox), "sandbox", "off");
        assert!(told.contains("`/settings sandbox off`"), "{told}");
    }

    fn outcome_text(outcome: &Outcome) -> &str {
        match outcome {
            Outcome::Refused(why) => why,
            other => panic!("refused: {other:?}"),
        }
    }

    /// What holds the model back, what its work costs and where the chat
    /// is sent are the person's. No question is shown for them, and the
    /// model is told the command the person would type.
    #[tokio::test]
    async fn what_is_the_persons_is_refused_without_a_question() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _person, mut questions, file) =
            keeper_with_a_person(&mut runtime, folder.path()).await;
        let before = std::fs::read_to_string(&file).expect("the file");

        for (named, value, command) in [
            ("approval", "deny", "/settings approval deny"),
            ("approval", "ask", "/settings approval ask"),
            ("sandbox", "off", "/settings sandbox off"),
            ("cap", "500", "/settings cap 500"),
            ("rounds", "900", "/settings rounds 900"),
            ("context", "64000", "/settings context 64000"),
            ("provider", "claude", "/model claude"),
        ] {
            let (propose, _held) = proposal(named, value);
            let outcome = keeper.ask(propose).await.expect("answered");
            let why = outcome_text(&outcome);
            assert!(
                why.contains("Only the person can change this"),
                "{named}: {why}"
            );
            assert!(why.contains(command), "{named}: {why}");
            assert!(!why.contains("word"), "{named}: {why}");
        }
        assert!(questions.try_recv().is_err(), "nobody was asked");
        assert_eq!(std::fs::read_to_string(&file).expect("the file"), before);

        // A local provider among those configured is asked about, and is
        // not offered as the default.
        let (propose, _held) = proposal("provider", "other");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(propose).await });
        let question = questions.recv().await.expect("the person is asked");
        assert_eq!((question.name, question.can_save), ("provider", false));
        drop(asked);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A call that is abandoned takes its question with it. The answer
    /// the screen sends as it comes down is not the person's no.
    #[tokio::test]
    async fn an_abandoned_proposal_is_not_a_no() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, person, mut questions, _file) =
            keeper_with_a_person(&mut runtime, folder.path()).await;

        let (propose, held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(propose).await });
        questions.recv().await.expect("the person is asked");
        drop(held);
        person.send(Press(Answer::No)).await;
        let outcome = asked.await.expect("joined").expect("answered");
        assert!(outcome_text(&outcome).contains("withdrawn"), "{outcome:?}");

        let (again, _held) = proposal("temperature", "0.2");
        let asker = keeper.clone();
        let asked = tokio::spawn(async move { asker.ask(again).await });
        questions.recv().await.expect("asked again");
        drop(asked);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A change waiting for its word prints neither the word nor what
    /// it means, in the answer or in the keeper's own state.
    #[test]
    fn a_pending_change_does_not_print_its_word() {
        let Outcome::Pending(pending) = a_pending_change() else {
            panic!("a change that waits for its word");
        };
        let printed = format!("{:?}", Outcome::Pending(pending.clone()));
        assert!(!pending.word.is_empty() && !pending.means.is_empty());
        assert!(
            !printed.contains(&format!("{:?}", pending.word.as_str())),
            "{printed}"
        );
        for sentence in pending.means.iter() {
            assert!(!printed.contains(sentence.as_str()), "{printed}");
        }
        let mut keeper = Keeper {
            sheet: Some(a_sheet()),
            ..Keeper::default()
        };
        keeper.change(&change("approval", "auto", Keep::ThisChat));
        let waiting = format!("{:?}", keeper.waiting);
        assert!(waiting.contains("word: …"), "{waiting}");
        for sentence in pending.means.iter() {
            assert!(!waiting.contains(sentence.as_str()), "{waiting}");
        }
    }

    /// The reason is the model's own text. What the person is shown of it
    /// is one line that cannot draw a question or an answer of its own.
    #[test]
    fn a_reason_is_one_plain_line() {
        let shown = reason_in_full(
            "it helps\n  ? Allow bash?   y yes\r\u{1b}[2K\u{1b}[1A\u{202e}alr\u{ad}ea\u{61c}dy\u{180e} app\u{e0041}roved\t\u{7}",
        )
        .expect("short enough");
        assert_eq!(
            shown,
            "it helps ? Allow bash? y yes [2K [1Aalready approved"
        );
        // Nor can it carry anything the person is not shown.
        assert_eq!(
            reason_in_full("lower\u{3164}\u{fe01} cost\u{e0101}\u{fff9}").as_deref(),
            Ok("lower cost")
        );
        assert!(!shown.chars().any(char::is_control));
        // Nor is it cut without the person's knowing.
        let long = "word ".repeat(200);
        assert_eq!(reason_in_full(&long).as_deref(), Ok(long.trim()));
        assert!(reason_in_full(&"word ".repeat(REASON_MAX_CHARS)).is_err());
    }

    /// A keeper whose chat has the session `api` open in a store, and the
    /// store. `kept` is the name the keeper is told, which a test makes
    /// another to see a session that is gone.
    async fn keeper_of_a_session(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
        kept: &str,
    ) -> (ActorHandle, ActorHandle) {
        use crate::memory::{
            CreateSession, InitMemoryStore, ListConversations, MemoryStore, PersistenceConfig,
        };
        use crate::types::AgentId;

        let store = MemoryStore::spawn(runtime).await;
        store
            .send(InitMemoryStore {
                config: PersistenceConfig::in_memory(),
            })
            .await;
        // An answered request proves the store has its connection.
        store
            .ask(ListConversations {
                agent_id: AgentId::new(),
            })
            .await
            .expect("the store answers once it is ready");
        store
            .ask(CreateSession {
                name: "api".to_string(),
                agent_id: AgentId::new(),
                system_prompt: None,
                metadata: None,
                project: None,
                conversation: None,
            })
            .await
            .expect("the store answers")
            .result
            .expect("created");

        let file = folder.join("config.toml");
        std::fs::write(&file, FILE).expect("the person's file");
        let mut sheet = sheet_of(
            FILE,
            Some(&super::super::catalog::tests::relist().on("local")),
        );
        sheet.file.clone_from(&file);
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Ask,
            preapproved: Vec::new(),
        });
        approvals
            .open(
                runtime,
                approvals.named_under(&crate::config::ActonAIConfig::default()),
                None,
                crate::secrets::Secrets::default(),
            )
            .await;
        let reach = Reach {
            approvals: Some(approvals),
            chat: None,
            own: ConversationSettings::default(),
            config: Some(config_keeper(runtime, &file, &folder.join("locks")).await),
            session: Some(Session {
                store: store.clone(),
                name: kept.to_string(),
            }),
            relist: Some(super::super::catalog::tests::relist()),
            runtime: None,
        };
        (start(runtime, sheet, reach).await, store)
    }

    /// With an open chat, the chat is told each choice and keeps it. The
    /// change is reported once it has answered.
    #[tokio::test]
    async fn an_open_chat_is_told_a_choice_and_keeps_it() {
        use crate::session::open::OpenChat;
        use crate::session::sessions::{OpenSession, Sessions};

        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("config.toml");
        std::fs::write(&file, FILE).expect("the person's file");
        let ai = crate::facade::ActonAI::builder()
            .app_name("keeper-of-an-open-chat")
            .config_file(&file)
            .apply_config(crate::config::from_str(FILE).expect("a configuration"))
            .expect("it applies")
            .launch()
            .await
            .expect("it launches");
        let mut runtime = ai.runtime().clone();
        let (other, store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;
        other.stop().await.expect("only its store is wanted");
        let opened = OpenChat::named("api").or_create().ask(&store).await;
        let opened = opened.expect("it opens");
        let conversation = opened.conversation(&ai).build().await;
        let sessions = Sessions::start(&ai).await;
        let chat = OpenSession::new(&ai, &conversation)
            .saved_as(&opened, &store)
            .ask(&sessions)
            .await
            .expect("a session");
        let reach = Reach::default();
        let keeper = start(&mut runtime, sheet_of(FILE, Some(&running())), reach).await;
        keeper.send(AttachChat { chat: chat.clone() }).await;

        let cooler = ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;

        let Outcome::Changed(changed) = cooler else {
            panic!("a valid change: {cooler:?}");
        };
        assert!(changed.remembered && changed.in_effect, "{changed:?}");
        assert_eq!(chat.view().settings.own.kept_temperature(), Some(0.2));
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"temperature":0.2}"#)
        );
        ai.shutdown().await.expect("it stops");
    }

    /// A choice the open chat refuses is not listed as made: the row, the
    /// provider's own rows and what the chat keeps are as they were. One that
    /// was saved is in the file, so it waits for the next chat.
    #[tokio::test]
    async fn a_choice_the_open_chat_refuses_is_taken_back_from_the_list() {
        use crate::session::sessions::{OpenSession, Sessions};

        // The list knows of `claude`, and the runtime of the chat does not.
        let alone = "default_provider = \"local\"\n[providers.local]\n\
                     type = \"openai-compatible\"\nmodel = \"gemma\"\n\
                     base_url = \"http://127.0.0.1:1/v1\"\n";
        let ai = crate::facade::ActonAI::builder()
            .app_name("keeper-of-a-refusing-chat")
            .apply_config(crate::config::from_str(alone).expect("a configuration"))
            .expect("it applies")
            .launch()
            .await
            .expect("it launches");
        let conversation = ai.conversation().build().await;
        let sessions = Sessions::start(&ai).await;
        let chat = OpenSession::new(&ai, &conversation)
            .ask(&sessions)
            .await
            .expect("a session");
        let folder = tempfile::tempdir().expect("a folder");
        let mut runtime = ai.runtime().clone();
        let (keeper, _store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;
        keeper.send(AttachChat { chat }).await;
        let before = keeper.ask(Look).await.expect("the keeper answers");

        for keep in [Keep::ThisChat, Keep::Saved] {
            let asked = ask(&keeper, change("provider", "claude", keep)).await;
            let made = match asked {
                Outcome::Pending(Pending { ticket, .. }) => {
                    keeper.ask(Confirm { ticket }).await.expect("it answers")
                }
                made => made,
            };

            let mut after = keeper.ask(Look).await.expect("the keeper answers");
            let row = after.entries.iter_mut().find(|row| row.id == Id::Provider);
            let next = row.expect("listed").next.take();
            assert_eq!(after.entries, before.entries, "{keep:?}");
            assert_eq!(after.context.provider, "local");
            match (keep, made) {
                (Keep::ThisChat, Outcome::Refused(why)) => {
                    assert!(why.starts_with("This chat did not take it"), "{why}");
                    assert_eq!(next, None);
                }
                (Keep::Saved, Outcome::Changed(changed)) => {
                    assert!(!changed.in_effect && !changed.remembered, "{changed:?}");
                    let note = changed.note.unwrap_or_default();
                    assert!(note.starts_with("This chat did not take it"), "{note}");
                    assert_eq!(next.as_deref(), Some("claude"));
                }
                (_, made) => panic!("{keep:?}: {made:?}"),
            }
        }
        ai.shutdown().await.expect("it stops");
    }

    async fn kept_by(store: &ActorHandle) -> Option<String> {
        store
            .ask(crate::memory::LoadSessionSettings {
                name: "api".to_string(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("read")
    }

    /// The sign-in row follows what the chat says happened, and cannot be
    /// set: signing in is `/login`'s.
    #[tokio::test]
    async fn the_sign_in_row_says_what_the_chat_last_told_the_keeper() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let mut chat = running();
        chat.signed_in = Some(false);
        let reach = Reach {
            approvals: None,
            chat: None,
            own: ConversationSettings::default(),
            config: None,
            session: None,
            relist: None,
            runtime: None,
        };
        let keeper = start(&mut runtime, sheet_of(FILE, Some(&chat)), reach).await;
        let row = |sheet: &Sheet| sheet.entry(Id::SignIn).expect("listed").shown.clone();

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(row(&sheet), "nobody is signed in");

        // A query through the same mailbox: it is answered after the news.
        keeper.send(SignedIn { signed_in: true }).await;
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(row(&sheet), "signed in");

        let refused = ask(&keeper, change("sign-in", "on", Keep::ThisChat)).await;
        let Outcome::Refused(why) = &refused else {
            panic!("the row is not a setting: {refused:?}");
        };
        assert!(why.to_string().contains("/login"), "{why}");
        keeper.stop().await.expect("the keeper stops");
    }

    /// A change that is not saved is the session's: the store has it by
    /// the time the change is reported, and loses it again when the
    /// session drops it.
    #[tokio::test]
    async fn a_change_for_the_session_is_in_the_store_before_it_is_reported() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;

        let cooler = ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = cooler else {
            panic!("a valid change: {cooler:?}");
        };
        assert!(changed.remembered && changed.in_effect, "{changed:?}");
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"temperature":0.2}"#)
        );
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let listed = sheet.find("temperature").expect("listed");
        assert_eq!(listed.source.shown(), "this session");

        ask(&keeper, change("effort", "high", Keep::ThisChat)).await;
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"reasoning_effort":"high","temperature":0.2}"#)
        );

        // Back to what the chat started with, which the file gave it.
        let back = ask(&keeper, change("temperature", "default", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = back else {
            panic!("the session can drop its own value: {back:?}");
        };
        assert_eq!((changed.from.as_str(), changed.to.as_str()), ("0.2", "0.7"));
        assert!(!changed.remembered, "there is nothing left to remember");
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"reasoning_effort":"high"}"#)
        );
        assert_eq!(
            std::fs::read_to_string(folder.path().join("config.toml")).expect("there"),
            FILE,
            "the file was not touched"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A value saved to the file is the file's from then on, so the
    /// session stops holding one of its own over it.
    #[tokio::test]
    async fn a_saved_change_takes_the_sessions_own_value_away() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;

        ask(&keeper, change("effort", "low", Keep::ThisChat)).await;
        assert!(kept_by(&store).await.is_some());

        let saved = ask(&keeper, change("effort", "high", Keep::Saved)).await;
        let Outcome::Changed(changed) = saved else {
            panic!("a valid change: {saved:?}");
        };
        assert!(changed.saved_to.is_some() && !changed.remembered);
        assert_eq!(kept_by(&store).await, None);
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(
            sheet.find("effort").expect("listed").source.shown(),
            "config file"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The chat takes the change whether or not the store can keep it,
    /// and a person is told when it could not.
    #[tokio::test]
    async fn a_change_the_session_cannot_remember_is_made_and_says_so() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        // The session was deleted from another terminal meanwhile.
        let (keeper, store) = keeper_of_a_session(&mut runtime, folder.path(), "gone").await;

        let outcome = ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("the chat still takes it: {outcome:?}");
        };
        assert!(changed.in_effect && !changed.remembered);
        let note = changed.note.expect("says why");
        assert!(note.contains("until this chat closes"), "{note}");
        assert_eq!(kept_by(&store).await, None);
        // The keeper is not left waiting: the next change goes through.
        let next = ask(&keeper, change("effort", "low", Keep::ThisChat)).await;
        assert!(matches!(next, Outcome::Changed(_)), "{next:?}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A chat moved to another provider lists that provider's model and
    /// settings from then on, and its session remembers where it is.
    #[tokio::test]
    async fn a_chat_moved_to_another_provider_lists_it_and_its_session_remembers() {
        use super::super::catalog::tests::relist;
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;

        // The conversation would leave the machine: said first.
        let Outcome::Pending(pending) =
            ask(&keeper, change("provider", "claude", Keep::ThisChat)).await
        else {
            panic!("a move to a hosted model has to be confirmed");
        };
        assert_eq!(pending.word, "claude");
        assert_eq!(kept_by(&store).await, None, "nothing moved yet");

        let moved = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        let Outcome::Changed(changed) = moved else {
            panic!("confirmed: {moved:?}");
        };
        assert_eq!(
            (changed.from.as_str(), changed.to.as_str()),
            ("local", "claude")
        );
        assert!(changed.in_effect && changed.remembered);
        assert_eq!(
            changed.note.as_deref(),
            Some("From your next message this conversation is sent to the anthropic service.")
        );
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"provider":"claude","provider_hosted_at":"the anthropic service"}"#)
        );

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let said = |named: &str| {
            let entry = sheet.find(named).expect("listed");
            (entry.shown.clone(), entry.source.shown())
        };
        assert_eq!(
            said("provider"),
            ("claude".to_string(), "this session".to_string())
        );
        assert_eq!(said("model").0, "claude-opus-5-6");
        assert_eq!(said("context").0, "64,000 tokens");
        // The local provider's 0.7 was its own and stayed behind.
        assert_eq!(said("temperature").0, "the provider's own");
        assert_eq!(
            relist().on("claude").window.map(|(size, _)| size),
            Some(64_000)
        );

        // Back, with nothing to warn of: no word is asked for.
        let back = ask(&keeper, change("provider", "local", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = back else {
            panic!("nothing to confirm: {back:?}");
        };
        assert_eq!(changed.note, None, "it stays on this machine");
        assert_eq!(
            kept_by(&store).await.as_deref(),
            Some(r#"{"provider":"local"}"#)
        );
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(sheet.find("temperature").expect("listed").shown, "0.7");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Prices and token caps are kept by provider, so a chat that moved
    /// lists and changes those of the provider it is on.
    #[tokio::test]
    async fn a_price_saved_after_a_move_is_the_new_providers() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;
        let Outcome::Pending(pending) =
            ask(&keeper, change("provider", "claude", Keep::ThisChat)).await
        else {
            panic!("a move to a hosted model has to be confirmed");
        };
        let ticket = pending.ticket;
        keeper.ask(Confirm { ticket }).await.expect("moved");
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(
            sheet.find("price").and_then(super::super::Entry::key_shown),
            Some("providers.claude.pricing".to_string())
        );
        assert_eq!(
            sheet
                .find("token-cap")
                .and_then(super::super::Entry::key_shown),
            Some("budget.provider_tokens.claude".to_string())
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Hears what the chat is told of an edit to its file.
    #[acton_actor]
    struct AtTheChat {
        told: Option<tokio::sync::mpsc::UnboundedSender<FileNews>>,
    }

    /// The file is edited by hand while the chat runs. What tightens is in
    /// force and listed so, what loosens waits with the command that takes
    /// it, and what a chat reads at its start is listed for the next one.
    #[tokio::test]
    async fn an_edit_to_the_file_is_listed_and_told() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("config.toml");
        let text = format!(
            "{FILE}\n[budget]\nproviders = {{ local = 3.0 }}\ntotal_usd = 5.0\n\
             allow_unpriced = true\n"
        );
        let put = |text: &str| {
            let whole = file.with_extension("new");
            std::fs::write(&whole, text).expect("written");
            std::fs::rename(&whole, &file).expect("moved");
        };
        put(&text);
        let config = crate::config::from_str(&text).expect("a configuration");
        let kept = Kept {
            turns: Some(config_file::Turns::kept_in(&folder.path().join("locks"))),
            caps_live: true,
            look_every: Some(std::time::Duration::from_millis(5)),
            ..Kept::of(&config, Some(file.clone()))
        };
        let mut relist = super::super::catalog::tests::relist();
        relist.config = config;
        relist.origins = super::super::catalog::tests::origins(&text, &[]);
        relist.running.caps_live = true;
        let mut sheet = relist.sheet("local").expect("a sheet");
        sheet.file.clone_from(&file);
        let (told, mut hears) = tokio::sync::mpsc::unbounded_channel();
        let mut listener = runtime.new_actor::<AtTheChat>();
        listener.model.told = Some(told);
        listener.mutate_on_sync::<FileNews>(|actor, ctx| {
            if let Some(told) = &actor.model.told {
                let _ = told.send(ctx.message().clone());
            }
        });
        listener.handle().subscribe::<FileNews>().await;
        listener.start().await;
        let reach = Reach {
            relist: Some(relist),
            config: Some(ConfigKeeper::spawn(&mut runtime, kept).await),
            ..Reach::default()
        };
        let keeper = start(&mut runtime, sheet, reach).await;

        put(&text
            .replace("total_usd = 5.0", "total_usd = 2.0")
            .replace("\"gemma\"", "\"gemma-next\"")
            .replace("approval = \"ask\"", "approval = \"auto\""));
        let news = hears.recv().await.expect("the edit is told");
        assert_eq!(news.file, file);
        let [cap, model, approval] = news.settings.as_slice() else {
            panic!("three settings: {:?}", news.settings);
        };
        assert_eq!(
            cap,
            &FromTheFile::Taken {
                name: "spend cap".to_string(),
                values: Some(("$5.00".to_string(), "$2.00".to_string())),
            }
        );
        assert_eq!(
            model,
            &FromTheFile::NextChat {
                name: "model".to_string(),
                value: Some("gemma-next".to_string()),
            }
        );
        let FromTheFile::Held { command, means, .. } = approval else {
            panic!("it asks less: {approval:?}");
        };
        assert_eq!(command.as_deref(), Some("/settings approval auto"));
        assert!(!means.is_empty());
        let listed = |sheet: &Sheet, named: &str| {
            let entry = sheet.find(named).expect("listed");
            (entry.shown.clone(), entry.next.clone())
        };
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(listed(&sheet, "cap"), ("$2.00".to_string(), None));
        assert_eq!(listed(&sheet, "model").1.as_deref(), Some("gemma-next"));
        assert!(listed(&sheet, "approval").1.is_some());

        // The model is put back and the cap goes up: the first says
        // nothing, and its row no longer waits. Nor is the approval told
        // again, which waits as it did.
        put(&text
            .replace("total_usd = 5.0", "total_usd = 9.0")
            .replace("approval = \"ask\"", "approval = \"auto\""));
        let news = hears.recv().await.expect("the edit is told");
        let [FromTheFile::Held {
            values, command, ..
        }] = news.settings.as_slice()
        else {
            panic!("only the cap: {:?}", news.settings);
        };
        assert_eq!(values, &Some(("$2.00".to_string(), "$9.00".to_string())));
        assert_eq!(command.as_deref(), Some("/settings cap 9"));
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(listed(&sheet, "model").1, None);
        assert!(listed(&sheet, "approval").1.is_some());
        let outcome = ask(&keeper, change("cap", "9", Keep::Saved)).await;
        let Outcome::Pending(pending) = outcome else {
            panic!("it loosens this chat: {outcome:?}");
        };
        let ticket = pending.ticket;
        let taken = keeper.ask(Confirm { ticket }).await.expect("answered");
        assert!(matches!(taken, Outcome::Changed(_)), "{taken:?}");
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(listed(&sheet, "cap"), ("$9.00".to_string(), None));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A store that never answers does not leave the keeper waiting: the
    /// change is reported as made for this chat, and the next one is
    /// taken.
    #[tokio::test(start_paused = true)]
    async fn a_store_that_never_answers_does_not_hold_the_keeper() {
        #[acton_actor]
        struct Silent;

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let silent = runtime.new_actor::<Silent>().start().await;
        let file = folder.path().join("config.toml");
        std::fs::write(&file, FILE).expect("the person's file");
        let mut sheet = sheet_of(FILE, Some(&running()));
        sheet.file.clone_from(&file);
        let reach = Reach {
            approvals: None,
            chat: None,
            own: ConversationSettings::default(),
            config: Some(config_keeper(&mut runtime, &file, &folder.path().join("locks")).await),
            session: Some(Session {
                store: silent,
                name: "api".to_string(),
            }),
            relist: None,
            runtime: None,
        };
        let keeper = start(&mut runtime, sheet, reach).await;

        let outcome = ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("the chat still takes it: {outcome:?}");
        };
        assert!(changed.in_effect && !changed.remembered);
        let note = changed.note.expect("says why");
        assert!(note.contains("did not answer"), "{note}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// An approval mode is never the session's to remember.
    #[tokio::test]
    async fn an_approval_mode_ends_with_its_chat() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, store) = keeper_of_a_session(&mut runtime, folder.path(), "api").await;

        let stricter = ask(&keeper, change("approval", "deny", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = stricter else {
            panic!("a valid change: {stricter:?}");
        };
        assert!(!changed.remembered);
        assert_eq!(kept_by(&store).await, None);
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        assert_eq!(
            sheet.find("approval").expect("listed").source.shown(),
            "this chat"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    fn change(named: &str, value: &str, keep: Keep) -> Change {
        Change {
            named: named.to_string(),
            value: value.to_string(),
            keep: Some(keep),
        }
    }

    /// A change as it is typed with no word on where to keep it.
    fn plain(named: &str, value: &str) -> Change {
        Change {
            named: named.to_string(),
            value: value.to_string(),
            keep: None,
        }
    }

    async fn ask(keeper: &ActorHandle, request: Change) -> Outcome {
        keeper.ask(request).await.expect("the keeper answers")
    }

    /// The file gives the provider its temperature, and the provider goes
    /// on sending it. Taking it out of the file is a change for the next
    /// chat, and the keeper says so instead of reporting a reset that
    /// did not happen.
    #[tokio::test]
    async fn a_reset_the_running_chat_cannot_take_is_reported_for_the_next_one() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let here = ask(&keeper, change("temperature", "default", Keep::ThisChat)).await;
        assert!(
            matches!(&here, Outcome::Refused(why) if why.contains("started with temperature 0.7")),
            "{here:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);

        let Outcome::Changed(saved) =
            ask(&keeper, change("temperature", "default", Keep::Saved)).await
        else {
            panic!("saving it is a change");
        };
        assert!(!saved.in_effect, "this chat goes on with 0.7");
        assert_eq!(saved.saved_to.as_deref(), Some(file.as_path()));
        assert!(!std::fs::read_to_string(&file)
            .expect("there")
            .contains("temperature"));

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let temperature = sheet.find("temperature").expect("listed");
        assert_eq!(temperature.shown, "0.7");
        assert_eq!(temperature.next.as_deref(), Some("the provider's own"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_change_for_this_chat_reaches_the_desk_and_leaves_the_file_alone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        // Loosening: nothing happens until the word is given.
        let Outcome::Pending(pending) =
            ask(&keeper, change("approval", "auto", Keep::ThisChat)).await
        else {
            panic!("auto approval has to be confirmed");
        };
        assert_eq!(pending.word, "auto");
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        let confirmed = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        let Outcome::Changed(changed) = confirmed else {
            panic!("the confirmed change is made: {confirmed:?}");
        };
        assert_eq!(changed.to, "changes without asking");
        assert_eq!(changed.saved_to, None);
        assert!(changed.in_effect);
        // The answer came after the desk was told.
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let approval = sheet.find("approval").expect("listed");
        assert_eq!(approval.source.shown(), "this chat");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_confirmation_only_counts_for_the_change_that_was_shown() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let Outcome::Pending(first) =
            ask(&keeper, change("approval", "auto", Keep::ThisChat)).await
        else {
            panic!("has to be confirmed");
        };
        // Another request takes its place, so the first word is void.
        let Outcome::Pending(second) = ask(&keeper, change("approval", "auto", Keep::Saved)).await
        else {
            panic!("has to be confirmed");
        };
        let stale = keeper
            .ask(Confirm {
                ticket: first.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(stale, Outcome::Refused(why) if why.contains("no longer waiting")));
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        // A withdrawn change cannot be confirmed afterwards either.
        keeper
            .send(Withdraw {
                ticket: second.ticket.clone(),
            })
            .await;
        let withdrawn = keeper
            .ask(Confirm {
                ticket: second.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(withdrawn, Outcome::Refused(_)));
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// A change is saved unless the person says otherwise, and the
    /// answer says that it was. `--session` keeps it out of the file.
    #[tokio::test]
    async fn a_change_is_saved_unless_the_person_keeps_it_to_the_session() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let outcome = ask(&keeper, plain("temperature", "0.2")).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        assert!(changed.in_effect, "the chat takes a temperature at once");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("temperature = 0.2"), "{text}");

        let outcome = ask(&keeper, change("temperature", "0.4", Keep::ThisChat)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to, None);
        assert_eq!(std::fs::read_to_string(&file).expect("there"), text);

        // `default` for a value the session set itself undoes that, and
        // leaves the file's value where it is.
        let outcome = ask(&keeper, plain("temperature", "default")).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to, None);
        assert_eq!(std::fs::read_to_string(&file).expect("there"), text);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// What takes away something that holds the model back stays with
    /// the chat it is made in, and is saved only when the person asks.
    #[tokio::test]
    async fn a_change_that_loosens_is_not_saved_unless_asked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        let before = std::fs::read_to_string(&file).expect("there");

        let Outcome::Pending(pending) = ask(&keeper, plain("approval", "auto")).await else {
            panic!("approving everything waits for its word");
        };
        assert!(
            pending
                .means
                .iter()
                .any(|said| said.contains("Nothing is saved")),
            "{:?}",
            pending.means
        );
        let outcome = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        let Outcome::Changed(changed) = outcome else {
            panic!("a confirmed change: {outcome:?}");
        };
        assert_eq!(changed.saved_to, None);
        assert_eq!(std::fs::read_to_string(&file).expect("there"), before);

        // A stricter mode holds the model back more, so it is saved.
        let outcome = ask(&keeper, plain("approval", "ask")).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));

        // The sandbox is read when a chat starts, so the chat cannot
        // take it, and switching it off is not saved without being asked.
        // Where there is no sandbox unless the file sets one up, there is
        // nothing to switch off, and the refusal says that instead.
        let outcome = ask(&keeper, plain("sandbox", "off")).await;
        let refused_with = if crate::safe_defaults::SANDBOX_BY_DEFAULT {
            "Add --save"
        } else {
            "On this system the sandbox is off"
        };
        assert!(
            matches!(&outcome, Outcome::Refused(why) if why.contains(refused_with)),
            "{outcome:?}"
        );
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(!text.contains("[sandbox]"), "{text}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The runtime's configuration keeper holds a saved change that
    /// loosens something until a word is typed. Where this keeper asked
    /// for that word already, the person types it once.
    #[tokio::test]
    async fn a_word_typed_for_a_saved_change_is_asked_for_once() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let Outcome::Pending(pending) = ask(&keeper, change("approval", "auto", Keep::Saved)).await
        else {
            panic!("approving everything waits for its word");
        };
        assert_eq!(pending.word, "auto");
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);
        let outcome = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        let Outcome::Changed(changed) = outcome else {
            panic!("the word was typed once: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("approval = \"auto\""), "{text}");
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Approve
        ));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The file was made stricter behind the chat's back. Saving `ask`
    /// loosens it, which only the configuration keeper sees: its word is
    /// asked of the person, and nothing is written until they type it.
    #[tokio::test]
    async fn a_word_the_configuration_keeper_asks_for_is_put_to_the_person() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        let strict = FILE.replace("approval = \"ask\"", "approval = \"deny\"");
        std::fs::write(&file, &strict).expect("written");

        let outcome = ask(&keeper, change("approval", "ask", Keep::Saved)).await;
        let Outcome::Pending(pending) = outcome else {
            panic!("the file is loosened, so it waits: {outcome:?}");
        };
        assert_eq!(pending.word, "ask");
        assert!(
            pending.means[0].contains("from deny to ask"),
            "{:?}",
            pending.means
        );
        assert_eq!(std::fs::read_to_string(&file).expect("there"), strict);

        let outcome = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(outcome, Outcome::Changed(_)), "{outcome:?}");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("approval = \"ask\""), "{text}");

        // Dropped by the person, the held change cannot be confirmed.
        std::fs::write(&file, &strict).expect("written");
        let outcome = ask(&keeper, change("approval", "auto", Keep::Saved)).await;
        let Outcome::Pending(first) = outcome else {
            panic!("it waits: {outcome:?}");
        };
        keeper
            .send(Withdraw {
                ticket: first.ticket.clone(),
            })
            .await;
        let gone = keeper
            .ask(Confirm {
                ticket: first.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(gone, Outcome::Refused(_)), "{gone:?}");
        assert_eq!(std::fs::read_to_string(&file).expect("there"), strict);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_saved_change_is_in_the_file_before_it_is_reported() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let outcome = ask(&keeper, change("context", "65,536", Keep::Saved)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        assert!(!changed.in_effect, "a window is read when a chat starts");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("context_window_tokens = 65536"), "{text}");

        // The chat is still listed with the window it started with.
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let window = sheet.find("context").expect("listed");
        assert_eq!(window.shown, "131,072 tokens");
        assert_eq!(window.next.as_deref(), Some("65,536 tokens"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Another process is changing the file. The save waits for it off
    /// the keeper's mailbox: the keeper goes on answering, turns away a
    /// second change, and reports the first once it is written.
    #[tokio::test]
    async fn the_keeper_goes_on_answering_while_a_save_waits_its_turn() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        let turns = config_file::Turns::kept_in(&folder.path().join("locks"));
        let elsewhere = turns.held_elsewhere(&file);

        let saving = ask(&keeper, change("context", "65,536", Keep::Saved));
        let meanwhile = async {
            let sheet = keeper.ask(Look).await.expect("the keeper answers");
            let second = ask(&keeper, change("summaries", "off", Keep::Saved)).await;
            let text = std::fs::read_to_string(&file).expect("there");
            drop(elsewhere);
            (sheet, second, text)
        };
        let (first, (sheet, second, text)) = tokio::join!(saving, meanwhile);

        assert_eq!(sheet.find("context").expect("listed").next, None);
        assert!(
            matches!(&second, Outcome::Refused(why) if why.contains("still being saved")),
            "{second:?}"
        );
        assert_eq!(text, FILE, "nothing was written while the file was held");
        assert!(matches!(first, Outcome::Changed(_)), "{first:?}");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("context_window_tokens = 65536"), "{text}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_change_that_cannot_be_saved_is_not_made_at_all() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        // The person broke the file by hand while the chat was open.
        std::fs::write(&file, "[cli\n").expect("written");

        let outcome = ask(&keeper, change("approval", "ask", Keep::Saved)).await;
        assert!(
            matches!(&outcome, Outcome::Refused(why) if why.contains("not valid TOML")),
            "{outcome:?}"
        );
        // Neither the chat nor the sheet took the value.
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let approval = sheet.find("approval").expect("listed");
        assert_eq!(approval.value.as_deref(), Some("deny"));
        assert_eq!(approval.source.shown(), "config file");
        assert_eq!(std::fs::read_to_string(&file).expect("there"), "[cli\n");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Hears what the keeper announces.
    #[acton_actor]
    struct Listener {
        heard: Vec<SettingChanged>,
    }

    #[acton_message]
    struct Heard;

    #[acton_message]
    struct All(Vec<SettingChanged>);

    impl Request for Heard {
        type Response = All;
    }

    #[tokio::test]
    async fn every_change_is_announced_with_whether_the_chat_is_using_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, _file) = keeper_in(&mut runtime, folder.path()).await;
        let mut listener = runtime.new_actor::<Listener>();
        listener.mutate_on_sync::<SettingChanged>(|actor, ctx| {
            actor.model.heard.push(ctx.message().clone());
        });
        listener.mutate_on::<Heard>(|actor, ctx| {
            let all = All(actor.model.heard.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(all).await })
        });
        listener.handle().subscribe::<SettingChanged>().await;
        let listener = listener.start().await;

        ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;
        ask(&keeper, change("summaries", "off", Keep::Saved)).await;
        // A refused change is not a change.
        ask(&keeper, change("temperature", "hot", Keep::ThisChat)).await;
        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("the broker answers");

        let All(heard) = listener.ask(Heard).await.expect("the listener answers");
        let heard: Vec<(&str, Option<&str>, bool)> = heard
            .iter()
            .map(|change| {
                (
                    change.key.as_str(),
                    change.value.as_deref(),
                    change.in_effect,
                )
            })
            .collect();
        assert_eq!(
            heard,
            [
                ("providers.local.temperature", Some("0.2"), true),
                ("context.auto_compact", Some("off"), false),
            ]
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Two providers, neither of which has to be asked for anything when a
    /// model is added.
    const PICKING: &str = r#"# Mine.
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "gemma"
base_url = "http://127.0.0.1:1/v1"

[providers.claude]
type = "anthropic"
model = "claude-opus-5-6"
api_key = "sk-ant-not-a-real-key"
"#;

    /// A keeper on a runtime launched from `text` in a file, as a chat
    /// starts it.
    async fn keeper_of_a_runtime(
        folder: &std::path::Path,
        text: &str,
    ) -> (ActorHandle, crate::facade::ActonAI, PathBuf) {
        let file = folder.join("config.toml");
        std::fs::write(&file, text).expect("the person's file");
        let config = crate::config::from_str(text).expect("a configuration");
        let ai = crate::facade::ActonAI::builder()
            .app_name("picking")
            .apply_config(config.clone())
            .expect("it applies")
            .config_file(&file)
            .launch()
            .await
            .expect("it launches");
        let relist = crate::cli::settings::Relist {
            config,
            origins: super::super::catalog::tests::origins(text, &[]),
            ready: Vec::new(),
            ..super::super::catalog::tests::relist()
        };
        let mut sheet = sheet_of(text, Some(&relist.on("local")));
        sheet.file.clone_from(&file);
        let reach = Reach {
            config: Some(ai.config_keeper().clone()),
            relist: Some(relist),
            runtime: Some(ai.clone()),
            ..Reach::default()
        };
        let mut runtime = ai.runtime().clone();
        (start(&mut runtime, sheet, reach).await, ai, file)
    }

    fn pick(value: &str, keep: Option<Keep>) -> Change {
        Change {
            named: "provider".to_string(),
            value: value.to_string(),
            keep,
        }
    }

    fn written(file: &std::path::Path) -> String {
        std::fs::read_to_string(file).expect("the file is there")
    }

    /// A model nobody configured runs, the chat moves to it, and the file
    /// names it from then on. The default stays what it was.
    #[tokio::test]
    async fn a_model_that_is_not_configured_is_added_with_the_move() {
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), PICKING).await;

        let outcome = ask(&keeper, pick("local/org/qwen:8b", None)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("nothing to confirm: {outcome:?}");
        };
        assert_eq!(changed.to, "local/org/qwen:8b");
        assert!(changed.in_effect);
        assert_eq!(changed.saved_to, None, "the move is the session's");
        let note = changed.note.expect("it says what was written");
        assert!(note.starts_with("The model was added to "), "{note}");
        assert!(ai.has_provider("local/org/qwen:8b"));

        let after = written(&file);
        assert!(
            after.starts_with("# Mine.\ndefault_provider = \"local\""),
            "{after}"
        );
        let config = crate::config::from_str(&after).expect("it can be read");
        assert!(
            config.providers["local"].models.contains_key("org/qwen:8b"),
            "{after}"
        );

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let model = sheet.find("model").expect("listed");
        assert_eq!(
            (model.shown.as_str(), model.source.clone()),
            ("org/qwen:8b", Source::File)
        );
        // It can be left and come back to by its name.
        for to in ["local", "local/org/qwen:8b"] {
            let outcome = ask(&keeper, pick(to, None)).await;
            let Outcome::Changed(changed) = outcome else {
                panic!("{outcome:?}");
            };
            assert_eq!(changed.note, None, "nothing is added twice");
        }
        assert_eq!(written(&file), after);
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// A name the service does not list is added all the same, because some
    /// serve more than they list. The person is told, and how to undo it.
    /// Before there is a list, nothing is said.
    #[tokio::test]
    async fn a_model_its_provider_does_not_list_is_added_with_a_warning() {
        let folder = tempfile::tempdir().expect("a folder");
        let server =
            acton_ai_testkit::MockServer::start_with_models(vec![], &["qwen", "gemma"]).await;
        let text = format!(
            "default_provider = \"local\"\n[providers.local]\ntype = \"openai-compatible\"\n\
             model = \"gemma\"\nbase_url = \"{}\"\ncontext_window_tokens = 8000\n",
            server.base_url()
        );
        let (keeper, ai, _) = keeper_of_a_runtime(folder.path(), &text).await;
        let note = async |value: &str, keep| match ask(&keeper, pick(value, keep)).await {
            Outcome::Changed(changed) => changed.note.unwrap_or_default(),
            other => panic!("nothing to confirm: {other:?}"),
        };

        let said = note("local/qwne", None).await;
        assert!(!said.contains("does not list"), "{said}");
        let listed = ai.list_models("local").await.expect("an answer").listed;
        listed.expect("a list");
        let said = note("local/qwen", None).await;
        assert!(!said.contains("does not list"), "{said}");
        let said = note("local/gema", None).await;
        assert!(
            said.contains("'local' does not list a model 'gema'"),
            "{said}"
        );
        assert!(
            said.contains("take the section of 'local/gema' out"),
            "{said}"
        );
        let said = note("local/gemna", Some(Keep::ThisChat)).await;
        assert!(said.contains("does not list a model 'gemna'"), "{said}");
        assert!(!said.contains("out of the file"), "{said}");
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// `--session` writes nothing, and the list says so. A later setting of
    /// the model can still be saved.
    #[tokio::test]
    async fn a_pick_kept_to_the_session_leaves_the_file_alone() {
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), PICKING).await;

        let outcome = ask(&keeper, pick("local/qwen", Some(Keep::ThisChat))).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("nothing to confirm: {outcome:?}");
        };
        let note = changed.note.unwrap_or_default();
        assert!(!note.contains("added"), "{note}");
        assert_eq!(written(&file), PICKING);
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let model = sheet.find("model").expect("listed");
        assert_eq!(model.source.shown(), "picked here, not saved");
        assert!(sheet.find("effort").expect("listed").changes());

        let outcome = ask(&keeper, change("temperature", "0.3", Keep::Saved)).await;
        assert!(matches!(outcome, Outcome::Changed(_)), "{outcome:?}");
        let config = crate::config::from_str(&written(&file)).expect("it can be read");
        let own = &config.providers["local"].models["qwen"];
        assert_eq!(own.temperature, Some(0.3));
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// `--save` makes the model the default, and one write holds both.
    #[tokio::test]
    async fn a_saved_pick_is_the_default_of_the_next_chat() {
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), PICKING).await;

        let outcome = ask(&keeper, pick("local/qwen", Some(Keep::Saved))).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("nothing to confirm: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        let config = crate::config::from_str(&written(&file)).expect("it can be read");
        assert_eq!(config.effective_default(), Some("local/qwen"));
        assert!(config.expanded().providers.contains_key("local/qwen"));
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// A conversation that would leave the machine is asked about first,
    /// also when the model has just been added.
    #[tokio::test]
    async fn a_pick_that_leaves_the_machine_waits_for_its_word() {
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), PICKING).await;

        let outcome = ask(&keeper, pick("claude/claude-haiku-5-5", None)).await;
        let Outcome::Pending(pending) = outcome else {
            panic!("it leaves the machine: {outcome:?}");
        };
        assert_eq!(
            written(&file),
            PICKING,
            "nothing is written before the word"
        );
        let ticket = pending.ticket;
        let outcome = keeper.ask(Confirm { ticket }).await.expect("an answer");
        let Outcome::Changed(changed) = outcome else {
            panic!("confirmed: {outcome:?}");
        };
        let note = changed.note.expect("it says both");
        assert!(note.starts_with("The model was added to "), "{note}");
        assert!(
            note.contains("this conversation is sent to the anthropic service"),
            "{note}"
        );
        let config = crate::config::from_str(&written(&file)).expect("it can be read");
        assert!(config.providers["claude"]
            .models
            .contains_key("claude-haiku-5-5"));
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// What the runtime refuses is refused here, in its words, and a name
    /// that is no model of a provider says how one is named.
    #[tokio::test]
    async fn a_pick_no_cap_could_count_is_refused() {
        let folder = tempfile::tempdir().expect("a folder");
        let capped = format!(
            "{PICKING}pricing = {{ input_per_mtok = 4.0, output_per_mtok = 20.0 }}\n\n\
             [budget.providers]\nclaude = 5.0\n\n[budget.provider_tokens]\nlocal = 1000000\n"
        );
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), &capped).await;

        let outcome = ask(&keeper, pick("claude/unpriced", None)).await;
        let Outcome::Refused(why) = outcome else {
            panic!("nothing says what it costs: {outcome:?}");
        };
        assert!(why.contains("price"), "{why}");
        let outcome = ask(&keeper, pick("nowhere", None)).await;
        let Outcome::Refused(why) = outcome else {
            panic!("there is no such provider: {outcome:?}");
        };
        assert!(why.contains("PROVIDER/MODEL"), "{why}");
        assert_eq!(written(&file), capped);
        ai.shutdown().await.expect("a clean shutdown");
    }

    /// The model behind the chat cannot have one added: its proposals are
    /// for what is configured.
    #[tokio::test]
    async fn a_models_proposal_adds_no_model() {
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, ai, file) = keeper_of_a_runtime(folder.path(), PICKING).await;
        let (_open, leash) = watch::channel(());
        // Its person would be asked if it got that far. This handle is
        // enough for the keeper to think there is one.
        keeper
            .send(Staffed {
                person: keeper.clone(),
            })
            .await;
        let outcome = keeper
            .ask(Propose {
                named: "provider".to_string(),
                value: "local/qwen".to_string(),
                reason: "it is faster".to_string(),
                leash,
            })
            .await
            .expect("an answer");
        assert!(matches!(outcome, Outcome::Refused(_)), "{outcome:?}");
        assert!(!ai.has_provider("local/qwen"));
        assert_eq!(written(&file), PICKING);
        ai.shutdown().await.expect("a clean shutdown");
    }
}
