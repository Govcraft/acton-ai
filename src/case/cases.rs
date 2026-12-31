//! Keeping recorded turns as cases: a check is proposed, looked at and
//! kept.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use serde_json::Value;

use super::suggest::{
    ProposedCheck, SkipSuggestion, Suggest, Suggested, Suggesting, SuggestionError,
    SuggestionOutcome, Suggestions,
};
use super::{
    Carried, Case, CaseError, CaseErrorKind, CaseOptions, CheckFailure, Dataset, EarlierCalls,
    Expect, KeptCase, MadeCase, Observed, TakenId,
};
use crate::facade::ActonAI;
use crate::memory::note::Noted;
use crate::memory::SessionDeleted;
use crate::messages::Usage;
use crate::record::{ReadRecord, RecordsErrorKind, RunRecord, StoredRecord};
use crate::secrets::{SecretSource, Secrets};
use crate::types::{CheckId, CheckRequestId, ConversationId, TurnId};

/// Where cases are kept, and whether a model is asked for their checks.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct CasesConfig {
    dataset: PathBuf,
    suggestions: bool,
}

impl CasesConfig {
    /// Keeps cases in the dataset at `dataset`, which is created with the
    /// first one. A model is asked for the checks.
    pub fn new(dataset: impl Into<PathBuf>) -> Self {
        Self {
            dataset: dataset.into(),
            suggestions: true,
        }
    }

    /// Asks no model. [`ProposeCheck`] is then refused, and the person
    /// writes every check.
    pub const fn without_suggestions(mut self) -> Self {
        self.suggestions = false;
        self
    }
}

/// Has a model propose the check for a case made from a recorded turn.
/// Answered with [`CheckProposed`] when it has, or when it did not.
///
/// The model that answered the turn is asked, while the runtime has it.
/// The request counts toward what the runtime spends. A turn that makes no
/// case is refused before a model is asked.
///
/// One proposal is open for a conversation. A newer one takes its place.
#[acton_message]
#[non_exhaustive]
pub struct ProposeCheck {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn. `None` for the last one on record.
    pub turn: Option<TurnId>,
    /// This request, by an ID of its own. Its answer and a [`SkipCheck`]
    /// name it.
    pub request: CheckRequestId,
}

impl ProposeCheck {
    /// Asks about the conversation's last recorded turn.
    #[must_use]
    pub fn for_last(conversation: ConversationId) -> Self {
        Self {
            conversation,
            turn: None,
            request: CheckRequestId::new(),
        }
    }

    /// Asks about `turn`.
    #[must_use]
    pub fn for_turn(conversation: ConversationId, turn: TurnId) -> Self {
        Self {
            conversation,
            turn: Some(turn),
            request: CheckRequestId::new(),
        }
    }
}

impl Request for ProposeCheck {
    type Response = CheckProposed;
}

/// The answer to [`ProposeCheck`].
#[acton_message]
#[non_exhaustive]
pub struct CheckProposed {
    /// The request this answers, by [`ProposeCheck::request`]. An actor
    /// that has asked again since leaves the answer to an older one alone.
    pub request: CheckRequestId,
    /// The conversation.
    pub conversation: ConversationId,
    /// What was proposed, or why nothing was.
    pub result: Result<Proposal, CasesError>,
}

/// A check for a turn, for the person to look at before the case is kept:
/// one that a model proposed, or one of the person's own whose case would
/// take [earlier tool calls](Self::carries) along.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Proposal {
    /// Its ID. [`KeepCheck`] names it.
    pub check: CheckId,
    /// The turn the case would be made from.
    pub turn: TurnId,
    /// What the case would be called. When a case of the dataset already
    /// has the name, it is kept with a number after it.
    pub name: String,
    /// What a right answer has to satisfy.
    pub expect: Expect,
    /// What the turn's own answer does not satisfy. Empty when it passes.
    pub failures: Vec<CheckFailure>,
    /// The tool calls made before the turn, oldest first. They are part of
    /// what the turn was sent, and the case would hold what the tools were
    /// given and returned: whole files, often. When there are any,
    /// [`KeepCheck`] has to say
    /// [what becomes of them](KeepCheck::earlier_calls), so show them to
    /// the person first.
    pub carries: Vec<Carried>,
    /// How many of their results the case would hold a line for, because
    /// all of them were too much: see [`MadeCase::results_replaced`].
    pub results_replaced: usize,
    /// What the case would hold that the model was told besides the person's
    /// messages: see [`MadeCase::told`].
    pub told: Vec<Noted>,
    /// What asking the model used, to show. It is on the books already.
    /// Nothing, for a check of the person's own.
    pub usage: Usage,
}

impl Proposal {
    /// Of keeping `made`, a case made from `record`.
    fn of(check: CheckId, turn: TurnId, record: &RunRecord, made: MadeCase, usage: Usage) -> Self {
        let (carries, told) = (made.carries(), made.told());
        let Case { id, expect, .. } = made.case;
        Self {
            check,
            turn,
            name: id,
            failures: expect.failures(&Observed::of(record)),
            expect,
            carries,
            results_replaced: made.results_replaced,
            told,
            usage,
        }
    }
}

/// Stops asking a model for the conversation's check. Whoever asked is
/// answered with [`CasesErrorKind::Skipped`] once the request has stopped.
/// A proposal that has already come stays open.
///
/// A skip can arrive when the proposal it was meant for has come and the next
/// one is asked for. Name the request with [`only`](Self::only), and that one
/// goes on.
#[acton_message]
#[non_exhaustive]
pub struct SkipCheck {
    /// The conversation.
    pub conversation: ConversationId,
    /// The request to stop. `None` for whichever the conversation waits for.
    pub request: Option<CheckRequestId>,
}

impl SkipCheck {
    /// Skips what `conversation` waits for, whichever request that is.
    #[must_use]
    pub const fn new(conversation: ConversationId) -> Self {
        Self {
            conversation,
            request: None,
        }
    }

    /// Skips `request` alone, by [`ProposeCheck::request`]. When the
    /// conversation no longer waits for it, nothing is stopped.
    #[must_use]
    pub fn only(mut self, request: CheckRequestId) -> Self {
        self.request = Some(request);
        self
    }
}

/// Keeps the case that makes a proposed check. Answered with [`CaseKept`].
///
/// When it cannot be kept the proposal stays open.
#[acton_message]
#[non_exhaustive]
pub struct KeepCheck {
    /// The proposal, by [`Proposal::check`].
    pub check: CheckId,
    /// What becomes of the tool calls the proposal
    /// [carries](Proposal::carries). When it carries any and this is
    /// `None`, nothing is kept: [`CasesErrorKind::CarriesCalls`].
    pub earlier: Option<EarlierCalls>,
    /// The dataset to add the case to. `None` for the
    /// [one that was set up](CasesConfig::new).
    pub dataset: Option<PathBuf>,
}

impl KeepCheck {
    /// Keeps the case that makes `check`.
    #[must_use]
    pub const fn new(check: CheckId) -> Self {
        Self {
            check,
            earlier: None,
            dataset: None,
        }
    }

    /// Says what the person chose for the tool calls the proposal carries.
    #[must_use]
    pub const fn earlier_calls(mut self, earlier: EarlierCalls) -> Self {
        self.earlier = Some(earlier);
        self
    }

    /// Adds the case to this dataset.
    #[must_use]
    pub fn in_dataset(mut self, dataset: impl Into<PathBuf>) -> Self {
        self.dataset = Some(dataset.into());
        self
    }
}

impl Request for KeepCheck {
    type Response = CaseKept;
}

/// Keeps a case that makes a check the person wrote. Answered with
/// [`CaseKept`].
///
/// When a proposal for the same turn is open, the case takes its name, and
/// the proposal is over.
///
/// When tools were called before the turn, the case would hold what they
/// were given and returned. Unless this says
/// [what becomes of that](Self::earlier_calls), nothing is written and the
/// answer is [`CasesErrorKind::CarriesCalls`] with a proposal to show, which
/// [`KeepCheck`] keeps.
#[acton_message]
#[non_exhaustive]
pub struct KeepWritten {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn. `None` for the last one on record.
    pub turn: Option<TurnId>,
    /// What becomes of tool calls that were made before the turn. `None` to
    /// be asked when there are any.
    pub earlier: Option<EarlierCalls>,
    /// The dataset to add the case to. `None` for the
    /// [one that was set up](CasesConfig::new).
    pub dataset: Option<PathBuf>,
    /// The checks as they were written.
    expect: AsWritten,
}

impl KeepWritten {
    /// Keeps the conversation's last recorded turn, held to `expect`: the
    /// checks as [`Expect::from_json`] reads them.
    ///
    /// They are taken as the person wrote them. What is wrong with them is
    /// said only once it is known that they hold no key, and printing this
    /// message does not show them.
    #[must_use]
    pub const fn for_last(conversation: ConversationId, expect: Value) -> Self {
        Self {
            conversation,
            turn: None,
            earlier: None,
            dataset: None,
            expect: AsWritten(expect),
        }
    }

    /// Keeps `turn`, held to `expect`, as [`for_last`](Self::for_last)
    /// does.
    #[must_use]
    pub const fn for_turn(conversation: ConversationId, turn: TurnId, expect: Value) -> Self {
        Self {
            conversation,
            turn: Some(turn),
            earlier: None,
            dataset: None,
            expect: AsWritten(expect),
        }
    }

    /// Says beforehand what becomes of tool calls that were made before the
    /// turn, for a program that has its own rule or has asked already.
    #[must_use]
    pub const fn earlier_calls(mut self, earlier: EarlierCalls) -> Self {
        self.earlier = Some(earlier);
        self
    }

    /// Adds the case to this dataset.
    #[must_use]
    pub fn in_dataset(mut self, dataset: impl Into<PathBuf>) -> Self {
        self.dataset = Some(dataset.into());
        self
    }
}

/// Checks a person wrote, which nobody has looked through for a key.
#[derive(Clone)]
struct AsWritten(Value);

impl fmt::Debug for AsWritten {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(not shown)")
    }
}

impl Request for KeepWritten {
    type Response = CaseKept;
}

/// The answer to [`KeepCheck`] and [`KeepWritten`].
#[acton_message]
#[non_exhaustive]
pub struct CaseKept {
    /// The case as it was kept, or why it was not.
    pub result: Result<Kept, CasesError>,
}

/// A case that was kept.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Kept {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn it was made from.
    pub turn: TurnId,
    /// The ID of its check.
    pub check: CheckId,
    /// The dataset it is in.
    pub dataset: PathBuf,
    /// The name it has there, and how many cases there are now.
    pub case: KeptCase,
    /// The case, and what making it left out or changed. The person should
    /// hear of it before the dataset is shared.
    pub made: MadeCase,
}

/// Asks for the check of a turn: the one proposed or kept for it last,
/// while this actor runs. Answered with [`CheckRead`].
#[acton_message]
#[non_exhaustive]
pub struct ReadCheck {
    /// The conversation the turn is of.
    pub conversation: ConversationId,
    /// The turn.
    pub turn: TurnId,
}

impl ReadCheck {
    /// Asks for the check of `turn`.
    #[must_use]
    pub const fn new(conversation: ConversationId, turn: TurnId) -> Self {
        Self { conversation, turn }
    }
}

impl Request for ReadCheck {
    type Response = CheckRead;
}

/// The answer to [`ReadCheck`].
#[acton_message]
#[non_exhaustive]
pub struct CheckRead {
    /// The turn.
    pub turn: TurnId,
    /// Its check, when it has one.
    pub expect: Option<Expect>,
}

/// Why no check was proposed, or a case not kept.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CasesError {
    /// What went wrong.
    pub kind: CasesErrorKind,
}

/// What went wrong with a proposal or a case.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CasesErrorKind {
    /// [Suggestions are off](CasesConfig::without_suggestions).
    SuggestionsOff,
    /// There is no record of the turn, or of any turn of the conversation.
    NotOnRecord,
    /// The turn still runs, and only a turn that is over makes a case.
    StillRuns,
    /// The turn's record cannot be read.
    RecordNotRead {
        /// Why.
        why: String,
    },
    /// No case can be made from the turn.
    NoCase(CaseError),
    /// Tools were called before the turn, and nobody said what becomes of
    /// that. The proposal is open: show what it
    /// [carries](Proposal::carries) and send [`KeepCheck`] with
    /// [the person's choice](KeepCheck::earlier_calls).
    CarriesCalls(Box<Proposal>),
    /// The model proposed no check.
    NoCheck(SuggestionError),
    /// It was [skipped](SkipCheck), its session was deleted, or the actor
    /// stopped.
    Skipped,
    /// A newer proposal was asked for in the same conversation.
    Replaced,
    /// No proposal of that ID is open. It was kept or is being kept, a
    /// newer one took its place, or its session was deleted.
    NotOpen,
    /// The check is none, or it or the case's name holds one of the
    /// runtime's keys or sign-in tokens. The value is not repeated.
    BadCheck(CaseError),
    /// The dataset cannot take the case.
    NotAdded {
        /// The dataset.
        dataset: PathBuf,
        /// Why.
        why: CaseError,
    },
    /// The work was cut short.
    Lost {
        /// Why.
        why: String,
    },
}

impl From<CasesErrorKind> for CasesError {
    fn from(kind: CasesErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for CasesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl fmt::Display for CasesErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SuggestionsOff => f.write_str("no model is asked for checks here"),
            Self::NotOnRecord => f.write_str("the turn is not on record"),
            Self::StillRuns => f.write_str("the turn still runs"),
            Self::RecordNotRead { why } => write!(f, "the turn's record cannot be read: {why}"),
            Self::NoCase(why) => write!(f, "the turn makes no case: {why}"),
            Self::CarriesCalls(proposal) => {
                let calls = proposal.carries.len();
                let bytes = proposal.carries.iter().map(|call| call.bytes).sum();
                CaseErrorKind::EarlierCalls { calls, bytes }.fmt(f)
            }
            Self::NoCheck(why) => why.fmt(f),
            Self::Skipped => f.write_str("it was skipped"),
            Self::Replaced => f.write_str("a newer proposal was asked for"),
            Self::NotOpen => f.write_str("the proposal is no longer open"),
            Self::BadCheck(why) => why.fmt(f),
            Self::NotAdded { dataset, why } => {
                write!(f, "dataset '{}': {why}", dataset.display())
            }
            Self::Lost { why } => write!(f, "the work was cut short: {why}"),
        }
    }
}

impl std::error::Error for CasesError {}

/// Keeps recorded turns as cases. See [`Cases::start`].
///
/// ```
/// use acton_ai::case::{Cases, CasesConfig, KeepCheck, ProposeCheck};
/// use acton_ai::prelude::*;
///
/// async fn keep_the_last_turn(
///     ai: &ActonAI,
///     records: &ActorHandle,
///     conversation: ConversationId,
/// ) -> Result<(), Box<dyn std::error::Error>> {
///     let cases = Cases::start(ai, records, CasesConfig::new("cases.jsonl")).await;
///     let asked = ProposeCheck::for_last(conversation);
///     let proposed = cases.ask(asked).await?.result?;
///     // Here the person is shown the check, and says yes.
///     println!("{:?}", proposed.expect);
///     let kept = cases.ask(KeepCheck::new(proposed.check)).await?.result?;
///     println!("kept as {}", kept.case.id);
///     Ok(())
/// }
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Cases;

/// The actor's state.
#[acton_actor]
struct Desk {
    /// Who reads the turns' records. Set before the actor starts, as the
    /// dataset is.
    records: Option<ActorHandle>,
    dataset: PathBuf,
    /// The runtime's keys and sign-in tokens. Set before the actor starts.
    secrets: SecretSource,
    /// Who asks the models. `None` when nobody is to.
    suggestions: Option<SupervisedChild>,
    /// Who writes the datasets.
    writer: Option<SupervisedChild>,
    /// How many proposals were asked for. Names the next one.
    asked: u64,
    /// The proposals that are being made.
    coming: HashMap<ConversationId, Coming>,
    /// The proposals the person has not kept.
    open: HashMap<ConversationId, Open>,
    /// The checks whose cases are being kept.
    keeping: HashMap<CheckId, ConversationId>,
    /// The check proposed or kept last, for each turn that had one.
    checks: HashMap<ConversationId, HashMap<TurnId, Expect>>,
}

impl Desk {
    /// Remembers `expect` as the check of `turn`.
    fn remember(&mut self, conversation: ConversationId, turn: TurnId, expect: Expect) {
        let checks = self.checks.entry(conversation).or_default();
        checks.insert(turn, expect);
    }

    /// Keeps a proposal until the person answers it.
    fn opened(&mut self, conversation: ConversationId, open: Open) {
        let Proposal { turn, expect, .. } = &open.proposal;
        self.remember(conversation.clone(), turn.clone(), expect.clone());
        self.open.insert(conversation, open);
    }

    /// Forgets a conversation whose session was deleted. Returns whoever
    /// waits for a proposal in it.
    fn forget(&mut self, conversation: &ConversationId) -> Option<Coming> {
        self.open.remove(conversation);
        self.checks.remove(conversation);
        self.keeping.retain(|_, of| of != conversation);
        self.coming.remove(conversation)
    }
}

/// The actors a [`Desk`] works with, which it supervises.
#[acton_message]
struct Staffed {
    suggestions: Option<SupervisedChild>,
    writer: Option<SupervisedChild>,
}

/// A proposal that is being made.
#[derive(Debug, Clone)]
struct Coming {
    /// Tells it from every other, also when a message was sent twice.
    number: u64,
    request: CheckRequestId,
    asker: OutboundEnvelope,
    /// Stops the request to the model.
    stop: CancellationToken,
}

impl Coming {
    /// Gives the proposal up, and tells whoever asked for it why.
    async fn give_up(self, conversation: ConversationId, why: CasesErrorKind) {
        self.stop.cancel();
        let result = Err(why.into());
        self.asker
            .send(CheckProposed {
                request: self.request,
                conversation,
                result,
            })
            .await;
    }
}

/// A proposal that was made.
#[derive(Debug, Clone)]
struct Open {
    record: Arc<RunRecord>,
    proposal: Proposal,
}

/// A model proposed a check, or did not.
#[acton_message]
struct Came {
    conversation: ConversationId,
    number: u64,
    result: Result<Open, CasesError>,
}

/// The turn a check was written for was read, or could not be.
#[acton_message]
struct WrittenFor {
    asked: KeepWritten,
    /// The ID the check was given.
    check: CheckId,
    asker: OutboundEnvelope,
    read: Result<StoredRecord, CasesError>,
}

/// Asks for a case to be made and added to a dataset. Answered with
/// [`CaseKept`].
#[acton_message]
struct Write {
    conversation: ConversationId,
    turn: TurnId,
    check: CheckId,
    record: Arc<RunRecord>,
    name: Option<String>,
    expect: Checked,
    earlier: Option<EarlierCalls>,
    dataset: PathBuf,
}

impl Request for Write {
    type Response = CaseKept;
}

/// What a case is to check.
#[derive(Debug, Clone)]
enum Checked {
    /// A check a model proposed and the person looked at.
    Proposed(Expect),
    /// A check the person wrote.
    Written(AsWritten),
}

/// A case was kept, or was not.
#[acton_message]
struct Over {
    check: CheckId,
    /// The proposal that is over once the case is kept.
    proposal: Option<CheckId>,
    record: Arc<RunRecord>,
    asker: OutboundEnvelope,
    kept: CaseKept,
}

impl Cases {
    /// Starts the actor that keeps turns of `ai`'s conversations as cases,
    /// from the records `records` keeps: the handle
    /// [`TurnRecords::start`](crate::record::TurnRecords::start) returned.
    /// Send the returned handle [`ProposeCheck`], [`KeepCheck`],
    /// [`KeepWritten`] and [`SkipCheck`].
    ///
    /// One serves every conversation of the runtime, and it stops with the
    /// runtime. A proposal names its turn, so it stays open when the
    /// conversation goes on. Deleting a session in the runtime drops what
    /// is open for it. The cases stay: the dataset is the person's own
    /// file.
    ///
    /// The runtime's keys and sign-in tokens, as they are when a case is
    /// written, are taken out of the case. A check that holds one is
    /// refused.
    pub async fn start(ai: &ActonAI, records: &ActorHandle, config: CasesConfig) -> ActorHandle {
        let mut runtime = ai.runtime().clone();
        let mut desk = runtime.new_supervisor::<Desk>(SupervisionStrategy::OneForOne);
        desk.model.records = Some(records.clone());
        desk.model.dataset = config.dataset;
        desk.model.secrets = ai.secret_source();
        handlers(&mut desk);
        // Before it starts, so that no deletion is missed.
        desk.handle().subscribe::<SessionDeleted>().await;
        let desk = desk.start().await;

        let suggestions = if config.suggestions {
            let ai = ai.clone();
            let set_up = move |actor: &mut ManagedActor<Idle, Suggesting>| {
                Suggestions::set_up(actor, &ai);
            };
            under(&desk, &runtime, "suggestions", set_up).await
        } else {
            None
        };
        let secrets = ai.secret_source();
        let set_up = move |writer: &mut ManagedActor<Idle, Writer>| {
            writer.model.secrets = secrets.clone();
            writes(writer);
        };
        let writer = under(&desk, &runtime, "case-writer", set_up).await;
        // Sent before anyone else has the handle, so it is heard first.
        desk.send(Staffed {
            suggestions,
            writer,
        })
        .await;
        desk.into()
    }
}

/// Starts an actor that `desk` supervises. Without it, what needs it is
/// answered with [`CasesErrorKind::Lost`].
async fn under<S: Default + Send + fmt::Debug + 'static>(
    desk: &SupervisorHandle,
    runtime: &ActorRuntime,
    name: &str,
    set_up: impl Fn(&mut ManagedActor<Idle, S>) + Send + Sync + 'static,
) -> Option<SupervisedChild> {
    let config = ActorConfig::for_supervised_child(name, desk.clone(), Some(runtime.broker()));
    let started = match config {
        Ok(config) => desk
            .supervise_with::<S, _>(runtime, config, set_up)
            .await
            .map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    };
    started
        .inspect_err(|error| tracing::error!(%error, name, "could not start"))
        .ok()
}

/// The one of a supervised actor's lives that runs now.
fn at_work(child: Option<&SupervisedChild>) -> Result<ActorHandle, CasesError> {
    child
        .and_then(SupervisedChild::current)
        .ok_or_else(|| lost("the actor it is done by is not running"))
}

fn lost(why: impl fmt::Display) -> CasesError {
    let why = why.to_string();
    CasesErrorKind::Lost { why }.into()
}

/// Gives the actor its handlers.
fn handlers(desk: &mut ManagedActor<Idle, Desk, Supervising>) {
    desk.mutate_on_sync::<Staffed>(|actor, ctx| {
        let Staffed {
            suggestions,
            writer,
        } = ctx.message().clone();
        actor.model.suggestions = suggestions;
        actor.model.writer = writer;
    });
    proposing(desk);
    keeping(desk);

    desk.act_on::<ReadCheck>(|actor, ctx| {
        let ReadCheck { conversation, turn } = ctx.message().clone();
        let checks = actor.model.checks.get(&conversation);
        let expect = checks.and_then(|checks| checks.get(&turn)).cloned();
        let asker = ctx.reply_envelope();
        Reply::pending(async move { asker.send(CheckRead { turn, expect }).await })
    });

    desk.mutate_on::<SessionDeleted>(|actor, ctx| {
        let conversation = ctx.message().conversation.clone();
        let coming = actor.model.forget(&conversation);
        Reply::pending(async move {
            if let Some(coming) = coming {
                coming.give_up(conversation, CasesErrorKind::Skipped).await;
            }
        })
    });

    // Nobody is left to hear of what is still being asked.
    desk.before_stop(|actor| {
        let coming: Vec<_> = actor.model.coming.clone().into_iter().collect();
        Reply::pending(async move {
            for (conversation, coming) in coming {
                coming.give_up(conversation, CasesErrorKind::Skipped).await;
            }
        })
    });
}

/// The handlers that have a model propose a check.
fn proposing(desk: &mut ManagedActor<Idle, Desk, Supervising>) {
    desk.mutate_on::<ProposeCheck>(|actor, ctx| {
        let ProposeCheck {
            conversation,
            turn,
            request,
        } = ctx.message().clone();
        let me = actor.handle().clone();
        let model = &mut actor.model;
        model.asked += 1;
        let coming = Coming {
            number: model.asked,
            request,
            asker: ctx.reply_envelope(),
            stop: CancellationToken::new(),
        };
        let (number, stop) = (coming.number, coming.stop.clone());
        let older = model.coming.insert(conversation.clone(), coming);
        let (records, suggestions) = (model.records.clone(), model.suggestions.clone());
        let secrets = model.secrets.clone();
        let of = conversation.clone();
        actor.handle().tracker().spawn(async move {
            let result = match suggestions {
                None => Err(CasesErrorKind::SuggestionsOff.into()),
                Some(child) => propose(records, secrets, &child, of.clone(), turn, &stop).await,
            };
            me.send(Came {
                conversation: of,
                number,
                result,
            })
            .await;
        });
        Reply::pending(async move {
            if let Some(older) = older {
                older.give_up(conversation, CasesErrorKind::Replaced).await;
            }
        })
    });

    desk.act_on_sync::<SkipCheck>(|actor, ctx| {
        let SkipCheck {
            conversation,
            request,
        } = ctx.message();
        let coming = actor.model.coming.get(conversation);
        // One that is over, or that a newer one replaced, has been answered.
        let meant = coming.filter(|it| request.as_ref().is_none_or(|one| *one == it.request));
        if let Some(coming) = meant {
            coming.stop.cancel();
        }
    });

    desk.mutate_on::<Came>(|actor, ctx| {
        let Came {
            conversation,
            number,
            result,
        } = ctx.message().clone();
        let coming = &mut actor.model.coming;
        // Whoever waited for an older one, or one of a deleted session, has
        // been told.
        let current = coming
            .get(&conversation)
            .is_some_and(|it| it.number == number);
        let coming = current.then(|| coming.remove(&conversation)).flatten();
        let result = result.map(|open| {
            let proposal = open.proposal.clone();
            if current {
                actor.model.opened(conversation.clone(), open);
            }
            proposal
        });
        Reply::pending(async move {
            if let Some(Coming { asker, request, .. }) = coming {
                asker
                    .send(CheckProposed {
                        request,
                        conversation,
                        result,
                    })
                    .await;
            }
        })
    });
}

/// The handlers that keep a case.
fn keeping(desk: &mut ManagedActor<Idle, Desk, Supervising>) {
    desk.mutate_on::<KeepCheck>(|actor, ctx| {
        let KeepCheck {
            check,
            earlier,
            dataset,
        } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        let model = &mut actor.model;
        let open = model.open.iter();
        let open = open
            .filter(|_| !model.keeping.contains_key(&check))
            .find(|(_, open)| open.proposal.check == check);
        let refused = match open {
            None => Some(CasesErrorKind::NotOpen),
            Some((_, Open { proposal, .. }))
                if earlier.is_none() && !proposal.carries.is_empty() =>
            {
                Some(CasesErrorKind::CarriesCalls(Box::new(proposal.clone())))
            }
            Some((conversation, Open { record, proposal })) => {
                let write = Write {
                    conversation: conversation.clone(),
                    turn: proposal.turn.clone(),
                    check: check.clone(),
                    record: Arc::clone(record),
                    name: Some(proposal.name.clone()),
                    expect: Checked::Proposed(proposal.expect.clone()),
                    earlier,
                    dataset: dataset.unwrap_or_else(|| model.dataset.clone()),
                };
                let of = write.conversation.clone();
                model.keeping.insert(check.clone(), of);
                have_written(actor, write, Some(check), asker.clone());
                None
            }
        };
        Reply::pending(async move {
            if let Some(why) = refused {
                refuse(&asker, why.into()).await;
            }
        })
    });

    desk.mutate_on_sync::<KeepWritten>(|actor, ctx| {
        let asked = ctx.message().clone();
        let asker = ctx.reply_envelope();
        let check = CheckId::new();
        let model = &mut actor.model;
        model
            .keeping
            .insert(check.clone(), asked.conversation.clone());
        let records = model.records.clone();
        let me = actor.handle().clone();
        actor.handle().tracker().spawn(async move {
            let of = asked.conversation.clone();
            let read = read(records, of, asked.turn.clone()).await;
            me.send(WrittenFor {
                asked,
                check,
                asker,
                read,
            })
            .await;
        });
    });

    desk.mutate_on::<WrittenFor>(|actor, ctx| {
        let WrittenFor {
            asked,
            check,
            asker,
            read,
        } = ctx.message().clone();
        let model = &mut actor.model;
        let stored = match read {
            // Its session was deleted while the record was read.
            Ok(_) if !model.keeping.contains_key(&check) => Err(CasesErrorKind::Skipped.into()),
            read => read,
        };
        let refused = match stored {
            Ok(StoredRecord { turn, record, .. }) => {
                // The name the model proposed for this turn is kept.
                let proposal = model.open.get(&asked.conversation);
                let proposal = proposal
                    .map(|open| &open.proposal)
                    .filter(|proposal| proposal.turn == turn);
                let write = Write {
                    conversation: asked.conversation,
                    turn,
                    check,
                    record,
                    name: proposal.map(|proposal| proposal.name.clone()),
                    expect: Checked::Written(asked.expect),
                    earlier: asked.earlier,
                    dataset: asked.dataset.unwrap_or_else(|| model.dataset.clone()),
                };
                let proposal = proposal.map(|proposal| proposal.check.clone());
                have_written(actor, write, proposal, asker.clone());
                None
            }
            Err(error) => {
                model.keeping.remove(&check);
                Some(error)
            }
        };
        Reply::pending(async move {
            if let Some(error) = refused {
                refuse(&asker, error).await;
            }
        })
    });

    desk.mutate_on::<Over>(|actor, ctx| {
        let Over {
            check,
            proposal,
            record,
            asker,
            kept,
        } = ctx.message().clone();
        let model = &mut actor.model;
        // Nothing is remembered of a session deleted since.
        if let Some(of) = model.keeping.remove(&check) {
            match &kept.result {
                Ok(kept) => {
                    let open = model.open.get(&of).map(|open| &open.proposal.check);
                    if open.is_some() && open == proposal.as_ref() {
                        model.open.remove(&of);
                    }
                    model.remember(of, kept.turn.clone(), kept.made.case.expect.clone());
                }
                Err(CasesError {
                    kind: CasesErrorKind::CarriesCalls(proposal),
                }) => {
                    let proposal = Proposal::clone(proposal);
                    model.opened(of, Open { record, proposal });
                }
                Err(_) => {}
            }
        }
        Reply::pending(async move { asker.send(kept).await })
    });
}

/// Says that a case was not kept.
async fn refuse(asker: &OutboundEnvelope, why: CasesError) {
    asker.send(CaseKept { result: Err(why) }).await;
}

/// Has the writer keep a case, and hears of it as [`Over`].
fn have_written(
    actor: &ManagedActor<Started, Desk, Supervising>,
    write: Write,
    proposal: Option<CheckId>,
    asker: OutboundEnvelope,
) {
    let writer = at_work(actor.model.writer.as_ref());
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let (check, record) = (write.check.clone(), Arc::clone(&write.record));
        let kept = match writer {
            Ok(writer) => writer.ask(write).await.map_err(lost),
            Err(error) => Err(error),
        };
        me.send(Over {
            check,
            proposal,
            record,
            asker,
            kept: kept.unwrap_or_else(|error| CaseKept { result: Err(error) }),
        })
        .await;
    });
}

/// Reads the record of a turn, or of the last one.
async fn read(
    records: Option<ActorHandle>,
    conversation: ConversationId,
    turn: Option<TurnId>,
) -> Result<StoredRecord, CasesError> {
    let records = records.ok_or(CasesErrorKind::NotOnRecord)?;
    let mut asked = ReadRecord::last(conversation);
    asked.turn = turn;
    match records.ask(asked).await.map_err(lost)?.result {
        Ok(None) => Err(CasesErrorKind::NotOnRecord.into()),
        Ok(Some(stored)) if stored.running => Err(CasesErrorKind::StillRuns.into()),
        Ok(Some(stored)) => Ok(stored),
        Err(error) if error.kind == RecordsErrorKind::JustBegan => {
            Err(CasesErrorKind::StillRuns.into())
        }
        Err(error) => {
            let why = error.to_string();
            Err(CasesErrorKind::RecordNotRead { why }.into())
        }
    }
}

/// Has a model propose the check for a turn, until `stop` is cancelled.
async fn propose(
    records: Option<ActorHandle>,
    secrets: SecretSource,
    suggestions: &SupervisedChild,
    conversation: ConversationId,
    turn: Option<TurnId>,
    stop: &CancellationToken,
) -> Result<Open, CasesError> {
    let StoredRecord { turn, record, .. } = read(records, conversation.clone(), turn).await?;
    // Said before a model is paid for it.
    let options = CaseOptions::new()
        .without_secrets(secrets.now().await)
        .earlier_calls(EarlierCalls::Keep);
    let mut made = Case::from_record(&record, options).map_err(CasesErrorKind::NoCase)?;
    let suggest = Suggest::of(conversation, &record).map_err(CasesErrorKind::NoCase)?;
    if stop.is_cancelled() {
        return Err(CasesErrorKind::Skipped.into());
    }

    let suggestions = at_work(Some(suggestions))?;
    let skip = SkipSuggestion::new(suggest.turn.clone());
    let asking = suggestions.ask(suggest);
    tokio::pin!(asking);
    let suggested = tokio::select! {
        biased;
        suggested = &mut asking => suggested,
        () = stop.cancelled() => {
            suggestions.send(skip).await;
            // It answers once the request has stopped.
            asking.await
        }
    };
    let Suggested { outcome, usage, .. } = suggested.map_err(lost)?;
    let ProposedCheck { id, expect } = match outcome {
        SuggestionOutcome::Check(check) => check,
        SuggestionOutcome::Skipped => return Err(CasesErrorKind::Skipped.into()),
        SuggestionOutcome::Failed(error) => return Err(CasesErrorKind::NoCheck(error).into()),
    };
    made.case.expect = expect;
    if let Some(name) = id.filter(|id| !id.is_empty()) {
        made.case.id = name;
    }
    let proposal = Proposal::of(CheckId::new(), turn, &record, made, usage);
    Ok(Open { record, proposal })
}

/// Writes cases to datasets, one after the other: a case is added to what
/// the dataset holds, so two at once could take the same name.
#[acton_actor]
struct Writer {
    /// The runtime's keys and sign-in tokens. Set before the actor starts.
    secrets: SecretSource,
}

/// Gives the writer its handler.
fn writes(writer: &mut ManagedActor<Idle, Writer>) {
    writer.mutate_on::<Write>(|actor, ctx| {
        let write = ctx.message().clone();
        let asker = ctx.reply_envelope();
        let secrets = actor.model.secrets.clone();
        Reply::pending(async move {
            // As they are now: a sign-in token can have been renewed since
            // the turn was recorded.
            let secrets = secrets.now().await;
            let written = runtime::task::spawn_blocking(move || keep(write, secrets)).await;
            let result = written.unwrap_or_else(|error| Err(lost(error)));
            asker.send(CaseKept { result }).await;
        })
    });
}

/// Makes the case and adds it to its dataset. Blocks on the file.
fn keep(write: Write, secrets: Secrets) -> Result<Kept, CasesError> {
    let Write {
        conversation,
        turn,
        check,
        record,
        name,
        expect,
        earlier,
        dataset,
    } = write;
    let mut options = CaseOptions::new()
        .without_secrets(secrets.clone())
        .earlier_calls(earlier.unwrap_or(EarlierCalls::Keep));
    Case::from_record(&record, options.clone()).map_err(CasesErrorKind::NoCase)?;
    let expect = match expect {
        Checked::Proposed(expect) => expect,
        // Before it is read: what is wrong with a check is said with the
        // words in it.
        Checked::Written(AsWritten(written)) if secrets.are_in(&written) => {
            let why = CaseError::new(CaseErrorKind::SecretInTheCheck);
            return Err(CasesErrorKind::BadCheck(why).into());
        }
        Checked::Written(AsWritten(written)) => {
            Expect::from_json(&written).map_err(CasesErrorKind::BadCheck)?
        }
    };
    options = options.checking(expect);
    if let Some(name) = name {
        options = options.named(name);
    }
    let made = Case::from_record(&record, options).map_err(CasesErrorKind::BadCheck)?;
    if earlier.is_none() && made.earlier_calls > 0 {
        let proposal = Proposal::of(check, turn, &record, made, Usage::default());
        return Err(CasesErrorKind::CarriesCalls(Box::new(proposal)).into());
    }
    // A second check for the same turn is a second case, not a clash: it
    // is kept under the same name with a number after it.
    let case = Dataset::keep(&dataset, &made, TakenId::Number).map_err(|why| {
        CasesErrorKind::NotAdded {
            dataset: dataset.clone(),
            why,
        }
    })?;
    Ok(Kept {
        conversation,
        turn,
        check,
        dataset,
        case,
        made,
    })
}
