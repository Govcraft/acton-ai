//! The provider, reasoning effort and temperature of an open chat, and the
//! agent it runs as.
//!
//! A person picks a model in one chat and means that chat. The session
//! holds what they chose, sends it with each question, and keeps it with the
//! saved chat. [`ChooseForConversation`] makes a choice, from any front end,
//! and [`View::settings`](super::view::View::settings) shows what is in
//! force and where each value came from.

use super::chat::{apply, close, publish, Chat, ChatSession, Doing, Setup};
use super::companions::Prepared;
use super::note::AnsweredBy;
use super::open::STORE_REPLY;
use super::rules::{Event, Kept};
use super::when_done;
use crate::agents::{AgentFile, RanAs};
use crate::config::conversation::{
    provider_called, unfit, ConversationChoice, ConversationSettings, Finds, NotChosen, OpensOn,
};
use crate::config::tool::{Proposable, ProposeSetting};
use crate::config::Caller;
use crate::config::{ConfigChanged, ConfigReloaded, ListSettings, SettingsList};
use crate::facade::{AddModel, ModelAdded, ProvidersChanged};
use crate::memory::SaveSessionSettings;
use crate::messages::Message;
use crate::prompt::BackgroundTurn;
use crate::providers::{MoveMeans, ProviderInfo, ProviderLocation};
use crate::types::ConversationId;
use acton_reactive::prelude::*;
use std::sync::Arc;
use std::time::Duration;

/// What a chat is sent with, for a front end to draw.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct ChatSettings {
    /// What was chosen in this chat, or asked for when it was opened.
    pub own: Arc<ConversationSettings>,
    /// The provider that answers. While it is
    /// [`AskFirst`](OpensOn::AskFirst), nothing is sent: what the person
    /// says waits until they have chosen a provider. While it is
    /// [`ToAdd`](OpensOn::ToAdd) it waits until the chat has added its model
    /// again, which it does by itself.
    pub provider: OpensOn,
    /// Why the chat's own model could not be added again. It counts as gone
    /// then, and [`provider`](Self::provider) says what comes of that.
    pub not_added: Option<Arc<str>>,
    /// Every setting as it stands for this chat, with where its value came
    /// from. `None` for the moment until the configuration has answered.
    pub list: Option<Arc<SettingsList>>,
    /// Why the last choice is not kept with the saved chat. It counts until
    /// the chat closes. `None` while there is nothing wrong.
    pub unsaved: Option<Arc<str>>,
    /// Whether a choice waits to hear if this chat can have it. Until then
    /// nothing goes to a model: what the person sends waits in the
    /// [queue](super::view::View::queue).
    pub choosing: bool,
    /// Why a choice was not made that messages waited for. They were meant
    /// for another model, so they wait on, until the person
    /// [sends](super::chat::SendNext) them or takes them back. `None` while
    /// nothing is held for that.
    pub not_made: Option<Arc<NotChosen>>,
    /// Every tool this chat has for its model, by name: the built-in ones,
    /// those of MCP servers and the chat's own, such as the ones for the
    /// project's memory. An [agent](ConversationSettings::agent) is held to
    /// those of them that it names, so a front end offers these for one.
    pub tools: Arc<[String]>,
    /// The tools that the chat's [agent](ConversationSettings::agent) names
    /// and nobody here has, such as those of an MCP server that isn't
    /// connected. The agent does without them, so a front end says so.
    pub tools_not_there: Arc<[String]>,
}

impl ChatSettings {
    pub(super) fn of(own: ConversationSettings, provider: OpensOn) -> Self {
        Self {
            own: Arc::new(own),
            provider,
            ..Self::default()
        }
    }

    /// As [`View::sent_elsewhere_as`](super::view::View::sent_elsewhere_as),
    /// for a front end that keeps what was said in another form: it doesn't
    /// look whether there is anything to send.
    #[must_use]
    pub fn sent_elsewhere_as(
        &self,
        agent: Option<&AgentFile>,
        providers: &[ProviderInfo],
    ) -> Option<ProviderLocation> {
        let finds = Finds::new(providers);
        let mut own = ConversationSettings::clone(&self.own);
        match agent {
            Some(agent) => own = own.running_as(agent, providers).ok()?,
            // What came with the agent goes with it, its provider too.
            None => {
                own.follow(ConversationChoice::Agent(None));
            }
        }
        self.leads_to(&own, &finds)
    }

    /// Where a chat that goes on with `own` would be sent, when that is
    /// neither where it is sent now nor this machine.
    fn leads_to(&self, own: &ConversationSettings, finds: &Finds<'_>) -> Option<ProviderLocation> {
        // While the person has to be asked first, nothing is sent anywhere:
        // what would stand in is no place the chat is at.
        let asks = |opens_on: &OpensOn| matches!(opens_on, OpensOn::AskFirst { .. });
        let opens_on = own.opens_on(finds);
        if asks(&opens_on) {
            return None;
        }
        let next = finds.answering(&opens_on)?;
        let now = finds.answering(&self.provider);
        // With nothing that answers now, any other place is a new one.
        let is_new = now.filter(|_| !asks(&self.provider)).map_or(
            next.location != ProviderLocation::ThisMachine,
            |now| {
                let means = now.moving_to(&next, &own.sampling());
                let elsewhere =
                    |means: &MoveMeans| matches!(means, MoveMeans::SentElsewhere { .. });
                means.iter().any(elsewhere)
            },
        );
        is_new.then_some(next.location)
    }
}

/// To the session: use this value in this chat, from the next question on.
///
/// The whole chat goes to a provider that is chosen, with that question. So a
/// choice that sends what was said somewhere else than now is refused with
/// [`NotChosen::SentElsewhere`], unless it names the place the person
/// [agreed to](Self::agreed_to). This machine needs no yes, and neither does
/// a chat with nothing in it.
///
/// What is sent after it goes to a model only once it is known whether the
/// chat can have the value. Nothing overtakes it. When a move to another
/// provider is refused, whatever waits by then is held for the person: see
/// [`ChatSettings::not_made`]. A message that comes after the refusal goes to
/// the provider the chat is still on. So a front end that sends one by
/// itself right after a move waits for the answer first, which is
/// [`ChoiceMade`]. A turn that runs goes on with the provider it
/// began with, and takes in nothing that is sent after a move.
#[acton_message]
pub struct ChooseForConversation {
    choice: ConversationChoice,
    follows: bool,
    agreed: Option<ProviderLocation>,
}

impl ChooseForConversation {
    /// Chooses it for this chat alone. It is kept with the saved chat.
    #[must_use]
    pub const fn new(choice: ConversationChoice) -> Self {
        Self {
            choice,
            follows: false,
            agreed: None,
        }
    }

    /// Uses a value that was just saved as the configuration's. The chat
    /// keeps no effort or temperature of its own for it, and follows the
    /// configuration when it is next opened. It stays with a provider: see
    /// [`ConversationSettings::follow`].
    #[must_use]
    pub const fn as_configured(choice: ConversationChoice) -> Self {
        Self {
            choice,
            follows: true,
            agreed: None,
        }
    }

    /// The person has been told that this choice sends the whole chat to
    /// `place`, and wants that. Give the place they were shown, not one that
    /// was looked up since: when the two differ, the choice is refused and
    /// they are asked about the other.
    #[must_use]
    pub fn agreed_to(mut self, place: ProviderLocation) -> Self {
        self.agreed = Some(place);
        self
    }
}

/// Reply to [`ChooseForConversation`].
#[acton_message]
#[derive(PartialEq)]
#[non_exhaustive]
pub enum ChoiceMade {
    /// It counts from the next question on, and when the chat is opened
    /// again.
    Kept,
    /// It counts from the next question on, until the chat closes.
    UntilClosed {
        /// Why the store did not keep it. `None` for a chat that is not
        /// saved at all.
        why: Option<String>,
    },
    /// Nothing changed.
    Refused(NotChosen),
}

impl Request for ChooseForConversation {
    type Response = ChoiceMade;
}

/// Broadcast: an open chat is sent with other values from its next question
/// on. Its [`View`](super::view::View) has them.
#[acton_message]
pub struct ConversationChoicesChanged {
    /// The conversation.
    pub conversation: ConversationId,
}

/// The configuration has had [`LISTING`] to answer.
#[acton_message]
struct NotListed {
    /// How many times it had been waited for when this was scheduled.
    wait: u64,
}

/// How long a choice waits for the configuration. It is asked for what it
/// holds in memory, so it answers at once if it answers at all.
const LISTING: Duration = Duration::from_secs(5);

/// The store answered, or did not.
#[acton_message]
struct ChoicesSaved {
    text: Option<String>,
    result: Result<(), Arc<str>>,
}

/// What a run of the actor holds of the chat's choices.
#[derive(Debug, Default)]
pub(super) struct Choices {
    shown: ChatSettings,
    /// The configuration's own list.
    list: Option<SettingsList>,
    /// Choices that wait for a list to be checked against.
    asked: Vec<(ChooseForConversation, OutboundEnvelope)>,
    /// The end of that wait, and which wait it is.
    limit: Option<ScheduledSend>,
    wait: u64,
    /// A question the chat's companions are done with. It goes once it is
    /// known where to.
    prepared: Option<Prepared>,
    /// The provider and its model that the registry is adding for the chat.
    adding: Option<(String, String)>,
    /// Those who hear when the choices are saved the next time.
    next: Vec<OutboundEnvelope>,
    saving: Option<Saving>,
}

#[derive(Debug)]
struct Saving {
    askers: Vec<OutboundEnvelope>,
    asking: BackgroundTurn,
}

impl Choices {
    /// As the last view had them. Nobody waits any more for the answer to a
    /// choice that was still open.
    pub(super) fn resumed(mut shown: ChatSettings) -> Self {
        if std::mem::take(&mut shown.choosing) {
            shown.not_made = Some(Arc::new(NotChosen::NoAnswer));
        }
        Self {
            shown,
            ..Self::default()
        }
    }

    /// `holds` is whether anything waits for the person to send it.
    pub(super) fn view(&self, holds: bool) -> ChatSettings {
        let mut shown = self.shown.clone();
        shown.not_made = shown.not_made.filter(|_| holds);
        shown
    }

    /// Forgets why messages are held, unless some still are.
    pub(super) fn keep_reason_while(&mut self, holds: bool) {
        if !holds {
            self.shown.not_made = None;
        }
    }

    /// Keeps a question back while a choice waits, or gives it back.
    pub(super) fn keep_back(&mut self, prepared: Prepared) -> Option<Prepared> {
        if self.shown.choosing {
            self.prepared = Some(prepared);
            return None;
        }
        Some(prepared)
    }

    /// Has the chat wait for no list and no save any more. Returns what is
    /// to be ended.
    pub(super) fn wait_for_nothing(&mut self) -> Option<BackgroundTurn> {
        if let Some(limit) = self.limit.take() {
            limit.cancel();
        }
        self.saving.take().map(|saving| saving.asking)
    }

    /// Whether the store is being asked to keep them.
    pub(super) const fn are_being_saved(&self) -> bool {
        self.saving.is_some()
    }

    /// Whether the store has them. One that differs from what is there and
    /// was not refused is about to be sent to it.
    pub(super) fn kept(&self, setup: &Setup, stored: Option<&str>) -> Kept {
        if setup.place.is_none() {
            return Kept::Yes;
        }
        if self.are_being_saved() {
            return Kept::Soon;
        }
        match (
            self.shown.own.written().as_deref() == stored,
            &self.shown.unsaved,
        ) {
            (true, _) => Kept::Yes,
            (false, None) => Kept::Soon,
            (false, Some(_)) => Kept::Refused,
        }
    }

    /// Leaves off waiting for the store. Whoever waits for it hears so when
    /// the chat closes.
    pub(super) fn give_up_saving(&mut self) {
        if let Some(saving) = self.saving.take() {
            self.next.splice(..0, saving.askers);
        }
    }

    /// The agent the next question is put to.
    pub(super) fn runs_as(&self) -> Option<RanAs> {
        self.shown.own.runs_as()
    }

    /// What answers the next question.
    pub(super) fn answers(&self, setup: &Setup) -> Option<AnsweredBy> {
        let by = AnsweredBy::of(&self.on(setup)?);
        let agent = self.shown.own.agent();
        Some(AnsweredBy {
            agent: agent.map(|agent| agent.name.clone()),
            ..by
        })
    }

    /// The provider the chat is on.
    fn on(&self, setup: &Setup) -> Option<ProviderInfo> {
        let providers = setup.ai.providers();
        let finds = setup.finds(&providers);
        finds.answering(&self.shown.provider)
    }

    /// A question goes to what answers now, and from here on that is the
    /// chat's own provider: a changed default moves only chats that are
    /// still to begin. Not so while another stands in for a model that is
    /// gone, which the chat goes back to when it is there again.
    fn keeps_what_answers(&mut self, setup: &Setup) -> bool {
        let has_none = match &self.shown.provider {
            OpensOn::Instead { .. } => setup.is_empty(),
            _ => self.shown.own.provider_kept().is_none(),
        };
        let Some(provider) = self.on(setup).filter(|_| has_none) else {
            return false;
        };
        let own = ConversationSettings::clone(&self.shown.own);
        self.holds(own.starting_on(&provider, None), setup);
        true
    }

    /// Goes by `own` from here on, with the providers the runtime has now.
    fn holds(&mut self, own: ConversationSettings, setup: &Setup) {
        let providers = setup.ai.providers();
        let mut finds = setup.finds(&providers);
        if self.shown.not_added.is_some() {
            finds = finds.with_every_model_listed();
        }
        self.shown.provider = own.opens_on(&finds);
        // It is there after all, as when the person saved it meanwhile.
        if matches!(self.shown.provider, OpensOn::Chosen(_)) {
            self.shown.not_added = None;
        }
        let tools = own.agent().and_then(|agent| agent.tools.as_ref());
        let tools = tools.into_iter().flatten();
        let missing = tools.filter(|tool| !setup.conversation.knows_tool(tool));
        self.shown.tools_not_there = missing.cloned().collect();
        self.shown.tools = setup.conversation.tools_there().into();
        self.shown.own = Arc::new(own);
        self.lists();
    }

    fn lists(&mut self) {
        let own = &self.shown.own;
        self.shown.list = self.list.as_ref().map(|list| Arc::new(own.over(list)));
    }
}

pub(super) fn handlers(chat: &mut ManagedActor<Idle, ChatSession>) {
    chat.mutate_on::<ChooseForConversation>(|actor, ctx| {
        let asked = (ctx.message().clone(), ctx.reply_envelope());
        if !actor.model.setup().stage.borrow().is_open() {
            let (_, asker) = asked;
            let refused = ChoiceMade::Refused(NotChosen::Closed);
            return Reply::pending(async move { asker.send(refused).await });
        }
        let mut doing = apply(actor, |_| Event::Choosing).0;
        let choices = &mut actor.model.choices;
        choices.asked.push(asked);
        if !std::mem::replace(&mut choices.shown.choosing, true) {
            choices.wait += 1;
            let limit = NotListed { wait: choices.wait };
            let limit = actor.handle().send_after(limit, LISTING);
            actor.model.choices.limit = Some(limit);
        }
        publish(&mut actor.model);
        // What a setting takes may have changed since the last list.
        doing.then(ask_for_the_list(actor));
        doing.all()
    });
    chat.mutate_on::<ConfigChanged>(|actor, _| Reply::pending(ask_for_the_list(actor)));
    chat.mutate_on::<ConfigReloaded>(|actor, _| Reply::pending(ask_for_the_list(actor)));
    chat.mutate_on::<ProvidersChanged>(|actor, _| {
        let mut doing = Doing::default();
        go_where_it_belongs(actor, &mut doing);
        let list = ask_for_the_list(actor);
        doing.then(list);
        doing.all()
    });
    // The answer to what `go_where_it_belongs` asked for.
    chat.mutate_on::<ModelAdded>(|actor, ctx| {
        let setup = actor.model.setup();
        let choices = &mut actor.model.choices;
        let Some(added) = choices.adding.take() else {
            return Reply::ready();
        };
        // The person may have moved the chat on since.
        let is_wanted = matches!(&choices.shown.provider,
            OpensOn::ToAdd { provider, model } if *provider == added.0 && *model == added.1);
        let why = match ctx.message() {
            _ if !is_wanted => None,
            ModelAdded::Refused { why } => Some(why.clone()),
            ModelAdded::Added { name, .. } => {
                let own = ConversationSettings::clone(&choices.shown.own);
                choices.holds(own, &setup);
                // It is never asked for twice in a row.
                let is_missing = matches!(choices.shown.provider, OpensOn::ToAdd { .. });
                is_missing.then(|| format!("It was added as '{name}', and is not there."))
            }
        };
        if let Some(why) = why {
            tracing::warn!(%why, "the model a chat was on cannot be added again");
            choices.shown.not_added = Some(Arc::from(why));
        }
        let mut doing = Doing::default();
        go_where_it_belongs(actor, &mut doing);
        publish(&mut actor.model);
        doing.all()
    });
    chat.mutate_on::<SettingsList>(|actor, ctx| {
        let choices = &mut actor.model.choices;
        choices.list = Some(ctx.message().clone());
        choices.lists();
        let mut doing = Doing::default();
        choose_all(actor, take, &mut doing);
        save(actor);
        publish(&mut actor.model);
        doing.all()
    });
    chat.mutate_on::<NotListed>(|actor, ctx| {
        let choices = &actor.model.choices;
        if !choices.shown.choosing || choices.wait != ctx.message().wait {
            return Reply::ready();
        }
        tracing::warn!("the configuration did not say whether a chat can have what was chosen");
        let mut doing = Doing::default();
        choose_all(actor, |_, _, _| Err(NotChosen::NoAnswer), &mut doing);
        publish(&mut actor.model);
        doing.all()
    });
    chat.mutate_on::<ChoicesSaved>(|actor, ctx| {
        let ChoicesSaved { text, result } = ctx.message().clone();
        let mut doing = Doing::default();
        let saving = actor.model.choices.saving.take();
        let why = result.err();
        if why.is_none() {
            actor.model.carried.choices = text;
        }
        actor.model.choices.shown.unsaved.clone_from(&why);
        let made = match &why {
            None => ChoiceMade::Kept,
            Some(why) => ChoiceMade::UntilClosed {
                why: Some(why.to_string()),
            },
        };
        for asker in saving.into_iter().flat_map(|saving| saving.askers) {
            let made = made.clone();
            doing.then(async move { asker.send(made).await });
        }
        // One that failed is tried again with the next choice.
        if why.is_none() || !actor.model.choices.next.is_empty() {
            save(actor);
        }
        // It may be all that kept the chat open.
        doing.extend(when_done::look(actor));
        if actor.model.closes_once_saved && !actor.model.choices.are_being_saved() {
            close(actor, &mut doing);
        }
        doing.all()
    });
}

/// The chat closes. Everybody who still waits to hear about a choice is
/// told, because nothing this actor waits for reaches it any more.
pub(super) fn over(actor: &mut Chat, doing: &mut Doing) {
    choose_all(actor, |_, _, _| Err(NotChosen::Closed), doing);
    for asker in std::mem::take(&mut actor.model.choices.next) {
        let made = ChoiceMade::UntilClosed {
            why: Some("the chat closed before it was saved".to_string()),
        };
        doing.then(async move { asker.send(made).await });
    }
}

/// Has the conversation sent with the chat's choices, and looks up what the
/// configuration has. Once for each run of the actor.
pub(super) fn take_up(actor: &mut Chat, doing: &mut Doing) {
    go_where_it_belongs(actor, doing);
    let list = ask_for_the_list(actor);
    doing.then(list);
    save(actor);
}

/// Finds the chat's provider among those the runtime has now. A model that
/// was picked and never saved is added again, and what the person says waits
/// for it.
fn go_where_it_belongs(actor: &mut Chat, doing: &mut Doing) {
    let setup = actor.model.setup();
    let choices = &mut actor.model.choices;
    let own = ConversationSettings::clone(&choices.shown.own);
    choices.holds(own, &setup);
    if let (OpensOn::ToAdd { provider, model }, None) = (&choices.shown.provider, &choices.adding) {
        // Whether the person said so was settled when they picked it.
        let add = AddModel::new(provider, model, Caller::Person);
        choices.adding = Some((provider.clone(), model.clone()));
        let registry = setup.ai.provider_registry().reply_address();
        let to_the_registry = actor.handle().create_envelope(Some(registry));
        doing.then(async move { to_the_registry.send(add).await });
    }
    in_force(actor, doing);
}

/// A new question goes to the model behind `history`. Gives what the model is
/// to be told before it, when it answers as somebody else than before.
pub(super) fn news_of_who_answers(actor: &mut Chat, history: &[Message]) -> Option<String> {
    let question = actor.model.carried.ledger.questions();
    let own = Arc::make_mut(&mut actor.model.choices.shown.own);
    let news = own.asks(question, history);
    // It does nothing while the store has the same.
    save(actor);
    news
}

/// The chat stays with what answers this question.
pub(super) fn stays_with_what_answers(actor: &mut Chat, doing: &mut Doing) {
    let setup = actor.model.setup();
    if actor.model.choices.keeps_what_answers(&setup) {
        save(actor);
        let conversation = setup.conversation.id().clone();
        let broker = actor.broker().clone();
        let changed = ConversationChoicesChanged { conversation };
        doing.then(async move { broker.broadcast(changed).await });
    }
}

/// Asks for the configuration's settings. They come back as a message.
fn ask_for_the_list(actor: &Chat) -> impl std::future::Future<Output = ()> + Send + 'static {
    let keeper = actor.model.setup().ai.config_keeper().reply_address();
    let to_the_keeper = actor.handle().create_envelope(Some(keeper));
    async move { to_the_keeper.send(ListSettings).await }
}

/// Makes every choice that waits, as `take` can, and lets go what waited for
/// them.
fn choose_all(
    actor: &mut Chat,
    take: impl Fn(&mut Chat, ChooseForConversation, &mut Doing) -> Result<(), NotChosen>,
    doing: &mut Doing,
) {
    let choices = &mut actor.model.choices;
    if !std::mem::take(&mut choices.shown.choosing) {
        return;
    }
    if let Some(limit) = choices.limit.take() {
        limit.cancel();
    }
    // The last move to another provider is the one that counts.
    let mut stays = None;
    for (choose, asker) in std::mem::take(&mut choices.asked) {
        let moves = matches!(
            choose.choice,
            ConversationChoice::Provider(_) | ConversationChoice::Agent(_)
        );
        let taken = take(actor, choose, doing);
        if moves {
            stays = taken.as_ref().err().cloned();
        }
        choose_one(actor, taken, asker, doing);
    }
    let holds = stays.is_some();
    if let Some(why) = stays {
        actor.model.choices.shown.not_made = Some(Arc::new(why));
    }
    doing.extend(apply(actor, |at| Event::Chosen { holds, at }).0);
    if let Some(prepared) = actor.model.choices.prepared.take() {
        let me = actor.handle().clone();
        doing.then(async move { me.send(prepared).await });
    }
}

/// Tells who asked for a choice what became of it.
fn choose_one(
    actor: &mut Chat,
    taken: Result<(), NotChosen>,
    asker: OutboundEnvelope,
    doing: &mut Doing,
) {
    if let Err(why) = taken {
        doing.then(async move { asker.send(ChoiceMade::Refused(why)).await });
        return;
    }
    let setup = actor.model.setup();
    let choices = &mut actor.model.choices;
    if setup.place.is_none() {
        let made = ChoiceMade::UntilClosed { why: None };
        doing.then(async move { asker.send(made).await });
    } else if choices.shown.own.written() == actor.model.carried.choices
        && !choices.are_being_saved()
    {
        doing.then(async move { asker.send(ChoiceMade::Kept).await });
    } else {
        choices.next.push(asker);
    }
}

/// Uses a value the model proposed and the person agreed to, in this chat.
pub(super) fn take_proposed(
    actor: &mut Chat,
    proposal: &ProposeSetting,
    doing: &mut Doing,
) -> Result<(), NotChosen> {
    let value = proposal.value.clone();
    let choice = match proposal.setting {
        Proposable::Effort => value
            .try_into()
            .ok()
            .map(Some)
            .map(ConversationChoice::Effort),
        Proposable::Temperature => value
            .as_float()
            .map(Some)
            .map(ConversationChoice::Temperature),
        Proposable::Provider => value.as_str().map(ConversationChoice::provider_named),
    };
    let choice = choice.ok_or(NotChosen::NotListed)?;
    let choose = ChooseForConversation::new(choice);
    // The question named the place.
    let choose = match proposal.goes_to.clone() {
        Some(place) => choose.agreed_to(place),
        None => choose,
    };
    take(actor, choose, doing)?;
    save(actor);
    Ok(())
}

/// Makes a choice, if it can be made. It is not saved yet.
fn take(
    actor: &mut Chat,
    choose: ChooseForConversation,
    doing: &mut Doing,
) -> Result<(), NotChosen> {
    let setup = actor.model.setup();
    let providers = setup.ai.providers();
    let view = actor.model.rules.view();
    let has_something = !view.rows.is_empty() || view.turn.is_some();
    let choices = &mut actor.model.choices;
    let list = choices.list.as_ref().ok_or(NotChosen::NotListed)?;
    let agreed = choose.agreed.clone();
    let own = chosen(&choices.shown.own, choose, list, &providers)?;
    // Here and not only in the front ends: they go by the last view they
    // had, and whoever moves a chat without a person at it asks nobody.
    let to = choices.shown.leads_to(&own, &setup.finds(&providers));
    if let Some(to) = to.filter(|to| has_something && agreed.as_ref() != Some(to)) {
        return Err(NotChosen::SentElsewhere { to });
    }
    let is_new = *choices.shown.own != own;
    if choices.shown.own.provider() != own.provider() {
        // It was said of the model the chat was on.
        choices.shown.not_added = None;
    }
    choices.holds(own, &setup);
    if is_new {
        // An agent can name a model that is still to be added.
        go_where_it_belongs(actor, doing);
        let conversation = setup.conversation.id().clone();
        let broker = actor.broker().clone();
        let changed = ConversationChoicesChanged { conversation };
        doing.then(async move { broker.broadcast(changed).await });
    }
    Ok(())
}

/// The chat's choices with this one made, if it can be.
fn chosen(
    own: &ConversationSettings,
    choose: ChooseForConversation,
    list: &SettingsList,
    providers: &[ProviderInfo],
) -> Result<ConversationSettings, NotChosen> {
    let mut own = own.clone();
    let is_agent = matches!(choose.choice, ConversationChoice::Agent(_));
    let named = |name: &str| providers.iter().find(|provider| provider.name == name);
    if choose.follows {
        // The runtime knows where a provider sends to.
        let known = match &choose.choice {
            ConversationChoice::Provider(Some(to)) if to.hosted_at.is_none() => named(&to.name),
            _ => None,
        };
        own.follow(known.map_or(choose.choice, ConversationChoice::provider));
    } else {
        match &choose.choice {
            ConversationChoice::Agent(Some(agent)) => {
                own = own.moved_to(agent, providers)?;
            }
            // The list has the file's providers, and the runtime can have
            // one that the application added in code. It also knows where
            // each sends to, for a front end that does not say.
            ConversationChoice::Provider(Some(to)) if named(&to.name).is_some() => {
                let known = named(&to.name).filter(|_| to.hosted_at.is_none());
                let known = known.map(ConversationChoice::provider);
                own.keep(known.unwrap_or(choose.choice));
            }
            _ => {
                own.choose(choose.choice, list)?;
            }
        }
    }
    // An agent can bring a model that is still to be added, and what that
    // takes is not known yet. Its own provider is there. The one that the
    // chat is back on can be gone, and then the chat says so.
    let opens_on = own.opens_on(&Finds::new(providers));
    if is_agent && !matches!(opens_on, OpensOn::Chosen(_) | OpensOn::Default) {
        return Ok(own);
    }
    let on = match own.provider() {
        Some(name) => provider_called(name, providers).ok_or_else(|| NotChosen::NoProvider {
            name: name.to_string(),
        })?,
        None => {
            let default = providers.iter().find(|provider| provider.is_default);
            default.ok_or(NotChosen::NotListed)?
        }
    };
    // The effort may have been chosen for another model.
    if let Some(effort) = own.sampling().reasoning_effort {
        on.check_effort(effort).map_err(unfit)?;
    }
    Ok(own)
}

/// Sends the conversation with the chat's choices from now on, or not at all
/// while the person has to say where it may go.
fn in_force(actor: &mut Chat, doing: &mut Doing) {
    let setup = actor.model.setup();
    let shown = &actor.model.choices.shown;
    let on = actor.model.choices.on(&setup);
    actor.model.carried.gauge.answered_by(on.as_ref());
    let on = on.map(|provider| provider.name);
    let sampling = shown.own.sampling();
    let may_ask = !matches!(
        shown.provider,
        OpensOn::AskFirst { .. } | OpensOn::ToAdd { .. }
    );
    if let Some(proposals) = setup.proposals.clone() {
        let told = match on.as_deref() {
            Some(on) => shown.own.as_told_on(on),
            None => shown.own.as_told(""),
        };
        doing.then(async move { proposals.send(told).await });
    }
    let conversation = setup.conversation.clone();
    let agent = shown.own.agent().cloned().map(Arc::new);
    // Before the question that may go now.
    doing.then(async move {
        // One that is still to be added cannot be set, and nothing is sent.
        if let Some(on) = on.filter(|_| may_ask) {
            if let Err(error) = conversation.set_provider(on).await {
                tracing::warn!(%error, "a chat stays with the provider it was on");
            }
        }
        conversation.set_sampling(sampling).await;
        conversation.set_agent(agent).await;
    });
    let (asks, _) = apply(actor, |at| Event::MayAsk { may_ask, at });
    doing.extend(asks);
}

/// Has the store keep the chat's choices, if it does not have them and is
/// not being asked.
pub(super) fn save(actor: &mut Chat) {
    let setup = actor.model.setup();
    let choices = &mut actor.model.choices;
    let text = choices.shown.own.written();
    let Some(place) = setup.place.clone() else {
        return;
    };
    if choices.are_being_saved() {
        return;
    }
    if text == actor.model.carried.choices && choices.next.is_empty() {
        return;
    }
    let askers = std::mem::take(&mut choices.next);
    let request = SaveSessionSettings {
        name: place.session,
        settings: text.clone(),
    };
    let saving = async move {
        let answer = place.store.ask_with_timeout(request, STORE_REPLY).await;
        let result = match answer {
            Ok(done) => done.result.map_err(|error| Arc::from(error.to_string())),
            Err(error) => Err(Arc::from(error.to_string())),
        };
        ChoicesSaved { text, result }
    };
    let me = actor.handle().clone();
    actor.model.choices.saving = Some(Saving {
        askers,
        asking: BackgroundTurn::start(&me, saving),
    });
}
