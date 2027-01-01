//! Who says yes to a tool call nobody approved in writing.
//!
//! One actor, the desk, makes every such decision for a runtime. It owns what
//! the person has answered so far, and it puts one question in front of them
//! at a time: calls that arrive while a question is open wait in its queue,
//! and an "always" answers the queued calls for the same tool without
//! asking again.
//!
//! The desk draws nothing itself. Whoever staffs it, such as a chat screen
//! or a window, receives each [`Question`] as a message and sends back an
//! [`Answered`]. A question names the conversation and the turn its call
//! came from. An unstaffed desk refuses instead of asking, and so does one
//! whose staff has gone.
//!
//! An application with several conversations open staffs each of them with
//! [`staff_conversation`](Approvals::staff_conversation). Its questions go
//! there and to nobody else, and a question open in one conversation holds
//! up no other.
//!
//! The tool-approval hook is the one caller. It asks the desk and waits,
//! which holds the tool call, and with it the turn, until the person
//! answers.
//!
//! # Using it
//!
//! Make [`Approvals`], hand them to
//! [`SafeDefaults::ask_through`](crate::safe_defaults::SafeDefaults::ask_through),
//! and [staff](Approvals::staff_while) the desk once the runtime is up:
//!
//! ```rust,no_run
//! use acton_ai::approval::desk::Approvals;
//! use acton_ai::prelude::*;
//! use acton_ai::safe_defaults::SafeDefaults;
//!
//! # async fn example(config: acton_ai::config::ActonAIConfig, window: ActorHandle)
//! # -> Result<(), ActonAIError> {
//! // The mode the configuration has, and never a change without asking.
//! let approvals = Approvals::as_configured().never_unasked();
//! let defaults = SafeDefaults::new("/work/project").ask_through(&approvals);
//! let ai = ActonAI::builder()
//!     .with_safe_defaults(config, defaults)?
//!     .launch()
//!     .await?;
//! let (open, leash) = tokio::sync::watch::channel(());
//! approvals.staff_while(&window, leash).await;
//! // Dropping `open` says that nobody is there to answer any more.
//! # drop((ai, open));
//! # Ok(())
//! # }
//! ```
//!
//! # The mode
//!
//! `[cli] approval` in the configuration is the mode, also while the
//! runtime runs: the desk takes a change made through
//! [`ActonAI::change_settings`](crate::facade::ActonAI::change_settings)
//! for the calls that come after it. An application can be stricter than
//! the mode and never looser.
//!
//! `deny` comes before every other yes. When the configuration names it, or
//! the program was told to start with it, a tool in a `[tool_policy] allow`
//! list or in a job's `tools` is refused too. A program can also refuse by
//! default, where nobody said anything:
//! [`refusing_by_default`](Approvals::refusing_by_default) leaves the tools
//! that were approved in writing running.
//!
//! There is one mode for a runtime. "Always" covers one tool in the
//! conversation it was said in, and a mode that refuses everything takes
//! back every "always".
//!
//! # A plan first
//!
//! [`Guard::PlanFirst`] holds one conversation, and the agents it starts, to
//! looking around until the person has read a plan:
//!
//! | Call | While the plan comes first |
//! |---|---|
//! | A tool that only reads | runs |
//! | A file tool that writes, a tool that saves or changes a fact, a proposed setting | refused, and nobody is asked |
//! | `web_fetch` | as the mode has it |
//! | Any other tool: a shell command, an MCP server's, your own | asked about each time |
//!
//! It is stricter than the mode and never looser: under `auto` a shell
//! command is asked about, and under `deny` it is refused. A tool named in
//! writing and an earlier "always" are asked about too, and an "always"
//! given meanwhile is a yes to that one call. All of them count again once
//! it ends.
//!
//! The model shows its plan with a tool,
//! [`present_plan`]. The desk puts that call to
//! the person like any other. Their yes ends the guard, and the work goes on
//! in the same turn. A no with words is what to change. A plan that no guard
//! waits for is not put to anybody.
//!
//! [`Guard::EachChange`] is the milder one: nothing is refused, and every
//! change is asked about. Set it before the yes to a plan whose steps the
//! person wants to see one by one.
//!
//! # An agent with a folder of its own
//!
//! Nobody has to be asked before an agent changes a file in a copy that is
//! made for it and that the person looks at before anything comes back, such
//! as a [worktree](crate::worktrees). Name the folder with
//! [`edits_freely_in`](Approvals::edits_freely_in):
//!
//! | Call | In that folder | Anywhere else |
//! |---|---|---|
//! | `write_file`, `edit_file` | runs, on every system | as the mode has it |
//! | Any other tool, a shell command too | as the mode has it | as the mode has it |
//!
//! It is a yes like one to a tool named in writing: `deny` and a [`Guard`]
//! come first. It doesn't cover a file with a second name (a hard link),
//! which can be a file outside, nor a path that the file tools refuse.
//!
//! # Who decided
//!
//! After each decision, and before the call runs, the desk broadcasts a
//! [`CallAnswered`]. A subscriber that must have heard of every answer to
//! the calls of a turn asks the broker for a `FlushBroadcasts` once the
//! turn is over.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::approval::{
    is_file_tool, is_known_to_change, needs_approval, refusal, too_long_to_ask, Limits,
};
use crate::config::keeper::{mode_in, ConfigHeld, HeldFor};
use crate::config::{ActonAIConfig, ApprovalMode, KeepSetting};
use crate::memory::persistence::BUSY_WAIT;
use crate::memory::{LookUpCall, MEMORY_FORGET_TOOL, MEMORY_UPDATE_TOOL};
use crate::policy::{name_matches, ApprovalDecision, ToolInvocation};
use crate::secrets::{SecretSource, Secrets};
use crate::tools::present_plan::{self, PRESENT_PLAN_TOOL};
use crate::tools::security::PathValidator;
use crate::tools::sources::WEB_FETCH_TOOL;
use crate::tools::MayChange;
use crate::types::{ConversationId, TurnId};

/// How long the hook waits on the desk: as long as a person takes.
///
/// A year stands in for "no limit". A call whose turn is cancelled does not
/// wait this out; letting go of it withdraws the question.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// The standing rules of one run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ApprovalRules {
    /// What happens to a call nobody approved in writing.
    pub mode: ApprovalMode,
    /// Tool names the operator approved for this run.
    pub preapproved: Vec<String>,
}

impl ApprovalRules {
    /// This mode, with nothing approved in writing.
    #[must_use]
    pub const fn new(mode: ApprovalMode) -> Self {
        Self {
            mode,
            preapproved: Vec::new(),
        }
    }

    /// Lets these tools run without a question. A name can end in `*`.
    #[must_use]
    pub fn preapprove<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.preapproved.extend(names.into_iter().map(Into::into));
        self
    }
}

impl Default for ApprovalRules {
    /// Nothing approved and nobody to ask.
    fn default() -> Self {
        Self {
            mode: ApprovalMode::Deny,
            preapproved: Vec::new(),
        }
    }
}

/// What a person answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Run this call.
    Yes,
    /// Run this call, and stop asking about this tool in this conversation
    /// for as long as the runtime runs.
    Always,
    /// Do not run this call.
    No,
}

/// What decided a tool call.
///
/// A turn's record keeps it by its name in lower case, such as
/// `person_always`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DecidedBy {
    /// The tool changes nothing, so nobody was asked.
    ReadOnly,
    /// The approval mode, which let the call run or refused it.
    Mode,
    /// The operator named the tool in writing for this run.
    Listed,
    /// The call changes a file in the [agent's own
    /// folder](Approvals::edits_freely_in), so nobody was asked.
    OwnFolder,
    /// The person said yes to this call.
    Person,
    /// The person said "always" to this tool earlier.
    PersonAlways,
    /// The person said no to this call.
    Declined,
    /// Somebody had to be asked, and there was nobody, or they went away
    /// before they answered.
    Unanswered,
    /// Nobody was asked, because the call was too long for a person to
    /// read all of it. See [`too_long_to_ask`].
    TooLong,
    /// The tool itself, which was to ask the person something and stopped
    /// that by a rule of its own. No [`CallAnswered`] says this: a record of
    /// the turn does.
    Tool,
    /// The person wants a [plan first](Guard::PlanFirst), and the call would
    /// have changed something.
    PlanFirst,
    /// A `[tool_policy]` rule. Such a call never reaches the desk, so no
    /// [`CallAnswered`] says this: a record of the turn does.
    Rule,
    /// The application's own approval hook, in a runtime without a desk.
    /// No [`CallAnswered`] says this either.
    Program,
}

/// What became of one call, broadcast by the desk before the call runs.
///
/// A call whose turn was cancelled while it waited has no answer, and
/// nothing is broadcast for it.
#[acton_message]
#[non_exhaustive]
pub struct CallAnswered {
    /// The conversation the call came from, when it came from one.
    pub conversation: Option<ConversationId>,
    /// The turn the call belongs to.
    pub turn: TurnId,
    /// The call's ID, unique within its turn: the `tool_call_id` of its
    /// [`ToolInvocation`].
    pub call: String,
    /// The tool the model asked for.
    pub tool: String,
    /// What decided it.
    pub by: DecidedBy,
    /// Whether the call may run.
    pub ran: bool,
    /// What the person said with their no, in their own words. Only ever
    /// there when `by` is [`DecidedBy::Declined`].
    pub words: Option<String>,
}

/// What one conversation, and the agents it starts, are held to beside the
/// approval mode. A guard is stricter than the mode and never looser.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Guard {
    /// The mode alone.
    #[default]
    Nothing,
    /// Every change is asked about, one by one: also under `auto`, for a
    /// tool named in writing, and after an "always". `web_fetch` stays with
    /// the mode.
    EachChange,
    /// Nothing is changed until the person has said yes to a plan. See
    /// [A plan first](self#a-plan-first).
    PlanFirst,
}

/// A conversation is [held](Approvals::guard) to something else from now on.
/// Broadcast by the desk.
#[acton_message]
#[non_exhaustive]
pub struct GuardChanged {
    /// The conversation.
    pub conversation: ConversationId,
    /// What it is held to now.
    pub guard: Guard,
}

/// One call, put in front of whoever staffs the desk.
///
/// Answer it by sending [`Answered`] through the reply envelope. The
/// invocation says which conversation and which turn the call came from.
#[acton_message]
#[non_exhaustive]
pub struct Question {
    /// Names the question in the answer.
    pub ticket: u64,
    /// The call to show.
    pub invocation: ToolInvocation,
    /// What its conversation is held to. Say so: the call may be one the
    /// person is not asked about otherwise, and under a guard an
    /// [`Answer::Always`] is a yes to this call alone.
    pub guard: Guard,
    /// Whether an [`Answer::Always`] is a yes to this call alone, because
    /// the person is asked about every such call: under a guard, for a tool
    /// of [`Approvals::ask_each_time`], and for a plan. Don't offer it then.
    pub each_time: bool,
    /// Closes when the call is abandoned, as a cancelled turn does. Take
    /// the question down then. It needs no answer: the desk drops it by
    /// itself and asks the next one, and an answer that still comes for it
    /// changes nothing.
    pub leash: watch::Receiver<()>,
}

/// The person's answer to a [`Question`].
///
/// ```
/// use acton_ai::approval::desk::{Answer, Answered};
///
/// let no = Answered::new(7, Answer::No).saying("use spaces, not tabs");
/// assert_eq!(no.words.as_deref(), Some("use spaces, not tabs"));
/// ```
#[acton_message]
#[non_exhaustive]
pub struct Answered {
    /// The ticket of the question this answers.
    pub ticket: u64,
    /// What they said.
    pub answer: Answer,
    /// What they wrote with a no, for the model to act on. The desk leaves
    /// it out with any other answer.
    pub words: Option<String>,
}

impl Answered {
    /// This answer to the question `ticket`, with nothing more said.
    #[must_use]
    pub const fn new(ticket: u64, answer: Answer) -> Self {
        Self {
            ticket,
            answer,
            words: None,
        }
    }

    /// Adds what the person wrote: why not, or what to do instead.
    ///
    /// It counts with [`Answer::No`] alone. The desk takes the space around
    /// it away, takes out of it the [keys and tokens](crate::secrets) the
    /// runtime knows at that moment, and cuts it past [`WORDS_MAX_CHARS`]
    /// with a note that says so. The model then reads it, the turn's record
    /// keeps it, and [`CallAnswered`] says it.
    #[must_use]
    pub fn saying(mut self, words: impl Into<String>) -> Self {
        self.words = Some(words.into());
        self
    }
}

/// The most of what a person writes with a no that is passed on, in
/// characters.
pub const WORDS_MAX_CHARS: usize = 4_000;

/// What the person wrote with a no, as everybody else gets it. `None` when
/// they wrote nothing.
pub(crate) fn said(words: &str, keys: &Secrets) -> Option<String> {
    let words = words.trim();
    if words.is_empty() {
        return None;
    }
    // Before the cut, which could otherwise leave half of a key.
    let cleaned = keys.taken_out_of(words);
    let words = cleaned.as_deref().unwrap_or(words);
    let total = words.chars().count();
    if total <= WORDS_MAX_CHARS {
        return Some(words.to_string());
    }
    let kept: String = words.chars().take(WORDS_MAX_CHARS).collect();
    Some(format!(
        "{kept} [... cut here: {} of {total} characters are not passed on]",
        total - WORDS_MAX_CHARS
    ))
}

/// A run's approvals: the rules, and the way to reach the desk that applies
/// them.
///
/// Made before the runtime exists, because the hook has to be installed
/// before launch, and opened once there is a runtime to host
/// the desk. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Approvals {
    rules: ApprovalRules,
    /// Whether the mode is the configuration's to say, and
    /// `rules.mode` only what holds where it names none. Otherwise the
    /// program gave `rules.mode`.
    as_configured: bool,
    /// Whether a mode that asks nothing asks all the same.
    never_unasked: bool,
    /// The folder that is the agent's own.
    own_folder: Option<Arc<Path>>,
    /// The tools that see to the person's yes themselves.
    ask_themselves: AskThemselves,
    /// The desk's address, written once when it opens.
    desk: Arc<OnceLock<ActorHandle>>,
    /// The chat's memory, which says what a fact reads. Written once when a
    /// chat has memory.
    memory: Arc<OnceLock<ActorHandle>>,
    /// The mode as the desk publishes it, written once when it opens.
    published: Arc<OnceLock<watch::Receiver<ApprovalMode>>>,
}

/// Tools that no question is asked about here.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct AskThemselves {
    /// They only read.
    pub(crate) reading: &'static [&'static str],
    /// They ask the person themselves, where they have to be asked. A
    /// [`Guard`] comes first.
    pub(crate) others: &'static [&'static str],
}

/// How long a question waits for the store to say what a fact reads. The
/// question goes up without the text when the store takes longer.
const FACT_LOOKUP: Duration = Duration::from_secs(10).saturating_add(BUSY_WAIT);

/// The name a question shows a fact's text under when the call leaves the
/// text alone: a forget, or a correction of the tags only.
const FACT_SHOWN_AS: &str = "fact";

/// The names a correction's two texts are shown under: what the fact says
/// today, and what the call would make it say. They sort in that order,
/// which is the order the question lists them in.
const FACT_WAS: &str = "fact was";
const FACT_WILL_BE: &str = "fact will be";

impl Approvals {
    /// Approvals under `rules`, with the desk not yet open.
    ///
    /// The mode is the program's, whatever the configuration says, and the
    /// runtime's settings list it so. It can still be changed while the
    /// runtime runs.
    #[must_use]
    pub fn new(rules: ApprovalRules) -> Self {
        Self {
            as_configured: false,
            ..Self::under(rules)
        }
    }

    /// Approvals under the mode the configuration names in
    /// `[cli] approval`, and under `ask` when it names none.
    #[must_use]
    pub fn as_configured() -> Self {
        Self::under(ApprovalRules::new(ApprovalMode::Ask))
    }

    /// Approvals under the mode the configuration names, for a run with
    /// nobody to ask: where it names none, calls that could change
    /// something are refused, except by the tools in `preapproved`.
    #[must_use]
    pub fn refusing_by_default<I, S>(preapproved: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::under(ApprovalRules::new(ApprovalMode::Deny).preapprove(preapproved))
    }

    /// The approvals a run needs, or `None` when nothing would ever be
    /// refused or asked about, so that its turns ask nobody at all.
    ///
    /// `named` is the mode somebody named for the run, and `mode` the one it
    /// has either way. `settled` says that every call the run can make was
    /// approved in writing: by the mode, by a list of tools in force, or
    /// because it is offered only such tools. A run that was told to refuse
    /// keeps its approvals all the same, since that comes before any list.
    pub(crate) fn unless_settled(
        named: Option<ApprovalMode>,
        mode: ApprovalMode,
        settled: bool,
    ) -> Option<Self> {
        if settled && named != Some(ApprovalMode::Deny) {
            return None;
        }
        Some(match named {
            Some(mode) => Self::new(ApprovalRules::new(mode)),
            None if mode == ApprovalMode::Deny => Self::refusing_by_default(Vec::<String>::new()),
            None => Self::as_configured(),
        })
    }

    /// Asks even where the mode would let every call run. `deny` still
    /// refuses, and a tool approved in writing still runs.
    ///
    /// For an application that never changes anything without a question,
    /// whatever a configuration file says.
    #[must_use]
    pub fn never_unasked(mut self) -> Self {
        self.never_unasked = true;
        self
    }

    /// Lets the file tools change files in `folder` without a question. See
    /// [An agent with a folder of its own](self#an-agent-with-a-folder-of-its-own).
    ///
    /// Name only a folder that is there for the agent alone, and give the
    /// runtime the same one as its
    /// [`workspace`](crate::facade::ActonAIBuilder::workspace): with another
    /// one the launch fails. A prompt or an agent whose tools were given
    /// another folder is asked about its changes there.
    #[must_use]
    pub fn edits_freely_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.own_folder = Some(folder.into().into());
        self
    }

    /// Lets these tools of the library's own run unasked, whatever the mode:
    /// those that only read, and those that ask the person themselves where
    /// they have to be asked.
    pub(crate) fn that_ask_themselves(mut self, tools: AskThemselves) -> Self {
        self.ask_themselves = tools;
        self
    }

    /// The folder that is the agent's own, if there is one.
    pub(crate) fn own_folder(&self) -> Option<&Path> {
        self.own_folder.as_deref()
    }

    fn under(rules: ApprovalRules) -> Self {
        Self {
            rules,
            as_configured: true,
            never_unasked: false,
            own_folder: None,
            ask_themselves: AskThemselves::default(),
            desk: Arc::new(OnceLock::new()),
            memory: Arc::new(OnceLock::new()),
            published: Arc::new(OnceLock::new()),
        }
    }

    /// Names the chat's [`ProjectMemory`](crate::memory::ProjectMemory), so
    /// that a question about forgetting or correcting a fact shows what the
    /// fact says. The model names a fact by its id, and an id alone does not
    /// tell the person what they are agreeing to remove.
    pub fn show_facts_of(&self, memory: &ActorHandle) {
        let _ = self.memory.set(memory.clone());
    }

    /// The same for the calls of one conversation, whose
    /// [`ProjectMemory`](crate::memory::ProjectMemory) this is. It comes
    /// before the one named for all of them.
    pub async fn show_facts_in(&self, conversation: &ConversationId, memory: &ActorHandle) {
        self.send_facts(conversation, Some(memory.clone())).await;
    }

    /// Takes back [`show_facts_in`](Self::show_facts_in), for a
    /// conversation that is closed.
    pub async fn show_no_facts_in(&self, conversation: &ConversationId) {
        self.send_facts(conversation, None).await;
    }

    async fn send_facts(&self, conversation: &ConversationId, memory: Option<ActorHandle>) {
        if let Some(desk) = self.desk.get() {
            let conversation = conversation.clone();
            desk.send(FactsIn {
                conversation,
                memory,
            })
            .await;
        }
    }

    /// Who knows the facts that a call from `conversation` can name.
    async fn facts_for(&self, conversation: Option<ConversationId>) -> Option<ActorHandle> {
        if let (Some(desk), Some(conversation)) = (self.desk.get(), conversation) {
            let its = desk.ask(WhoseFacts { conversation }).await;
            if let Ok(TheirFacts(Some(memory))) = its {
                return Some(memory);
            }
        }
        self.memory.get().cloned()
    }

    /// The call as the person is shown it: a call that forgets or corrects
    /// a fact also carries the fact's present text, under a name of its
    /// own beside the arguments the model gave. A correction shows the
    /// two texts as `fact was` and `fact will be`.
    ///
    /// Only what is shown changes. The call that runs is the one the model
    /// made. A fact that cannot be read leaves the call as it was.
    ///
    /// # Errors
    ///
    /// The refusal, when the call cannot go through as it was made: the fact
    /// is gone, or says something else than the model was told. Nobody is
    /// asked about it, and the model learns what the fact says now.
    async fn as_shown(
        &self,
        mut invocation: ToolInvocation,
    ) -> Result<ToolInvocation, ApprovalDecision> {
        let names_a_fact =
            [MEMORY_FORGET_TOOL, MEMORY_UPDATE_TOOL].contains(&invocation.tool_name.as_str());
        // Nobody is shown a call the rules decide alone.
        if !names_a_fact || self.mode().await != Some(ApprovalMode::Ask) {
            return Ok(invocation);
        }
        // The names are the store's to use. An argument the model sent
        // under one would pass for the store's word whenever the fact
        // cannot be read, so it is not shown. The tool ignores it either
        // way.
        if let Some(shown) = invocation.arguments.as_object_mut() {
            for name in [FACT_SHOWN_AS, FACT_WAS, FACT_WILL_BE] {
                shown.remove(name);
            }
        }
        let conversation = invocation.conversation.clone();
        let Some(memory) = self.facts_for(conversation).await else {
            return Ok(invocation);
        };
        let request = LookUpCall {
            tool: invocation.tool_name.clone(),
            arguments: invocation.arguments.clone(),
        };
        let looked_up = memory.ask_with_timeout(request, FACT_LOOKUP).await;
        let fact = match looked_up.map(|answer| answer.result) {
            Ok(Ok(Some(fact))) => fact,
            Ok(Err(error)) if error.refuses_the_call() => {
                return Err(ApprovalDecision::deny(error.to_string()));
            }
            _ => return Ok(invocation),
        };
        if let Some(shown) = invocation.arguments.as_object_mut() {
            // A new text is shown beside the old under names that say
            // which is which. It is the same text the call carries as
            // `content`, under a name a person can read.
            if let Some(new) = fact.becomes {
                shown.remove("content");
                shown.insert(FACT_WAS.to_string(), fact.now.content.into());
                shown.insert(FACT_WILL_BE.to_string(), new.into());
            } else {
                shown.insert(FACT_SHOWN_AS.to_string(), fact.now.content.into());
            }
        }
        Ok(invocation)
    }

    /// The mode somebody named for a runtime that has `config`: the
    /// program, or the configuration. `None` where nobody did.
    pub(crate) fn named_under(&self, config: &ActonAIConfig) -> Option<ApprovalMode> {
        if self.as_configured {
            mode_in(config)
        } else {
            Some(self.rules.mode)
        }
    }

    /// The mode the desk starts under where `named` is what somebody named.
    pub(crate) fn starts_under(&self, named: Option<ApprovalMode>) -> ApprovalMode {
        named.unwrap_or(self.rules.mode)
    }

    /// Whether changes are refused where nobody named a mode.
    pub(crate) fn refuses_by_default(&self) -> bool {
        self.as_configured && self.rules.mode == ApprovalMode::Deny
    }

    /// Starts the desk under the mode `named`, or the one these stand for
    /// where nobody named one. From then on it is the configuration's to
    /// change. `listed` is the `allow` list of the tool policy in force, when
    /// it has one, and what `secrets` gives is taken out of what a person
    /// writes with a no. Until someone [staffs](Self::staff) the desk, a call
    /// that would need asking about is refused.
    pub(crate) async fn open(
        &self,
        runtime: &mut ActorRuntime,
        named: Option<ApprovalMode>,
        listed: Option<Vec<String>>,
        secrets: SecretSource,
    ) {
        if self.desk.get().is_some() {
            return;
        }
        let mut desk = runtime.new_actor_with_name::<Desk>("approval_desk".to_string());
        desk.model.rules = self.rules.clone();
        desk.model.named = named;
        desk.model.listed = listed;
        desk.model.never_unasked = self.never_unasked;
        desk.model.ask_themselves = self.ask_themselves;
        desk.model.secrets = secrets;
        let (publish, published) = watch::channel(desk.model.mode());
        desk.model.publish = Some(publish);

        desk.mutate_on::<Decide>(|actor, ctx| {
            let Decide {
                invocation,
                in_own_folder,
                leash,
            } = ctx.message().clone();
            let reply = ctx.reply_envelope();
            let model = &mut actor.model;
            let effects = model.admit(invocation, in_own_folder, leash, reply);
            Reply::pending(carry_out(actor, effects))
        });
        desk.mutate_on::<Answered>(|actor, ctx| {
            let effects = actor.model.answered(ctx.message().clone());
            Reply::pending(carry_out(actor, effects))
        });
        desk.mutate_on::<Abandoned>(|actor, ctx| {
            let effects = actor.model.abandoned(ctx.message().ticket);
            Reply::pending(carry_out(actor, effects))
        });
        desk.mutate_on::<Staffed>(|actor, ctx| {
            let Staffed {
                conversation,
                person,
                leash,
            } = ctx.message().clone();
            let effects = actor.model.staffed(conversation, person);
            if let Some(leash) = leash {
                let staffing = actor.model.staffings;
                let stopping = actor.model.stopping.subscribe();
                once_closed(actor.handle(), leash, stopping, Unstaffed { staffing });
            }
            Reply::pending(carry_out(actor, effects))
        });
        desk.mutate_on::<Unstaffed>(|actor, ctx| {
            let effects = actor.model.unstaffed(ctx.message().staffing);
            Reply::pending(carry_out(actor, effects))
        });
        desk.mutate_on_sync::<SetMode>(|actor, ctx| {
            actor.model.set_mode(Some(ctx.message().mode));
        });
        // The mode is the configuration's to change while the runtime
        // runs, whoever gave the one it started with.
        desk.mutate_on_sync::<ConfigHeld>(|actor, ctx| {
            let held = ctx.message();
            let (was, now) = (mode_in(&held.before), mode_in(&held.after));
            if was != now || held.why != HeldFor::Other {
                actor.model.go_by(now, held.why);
                tracing::info!(
                    revision = held.revision,
                    mode = %actor.model.mode(),
                    "the approval mode changed"
                );
            }
        });
        desk.mutate_on_sync::<GoesOnFrom>(|actor, ctx| {
            let GoesOnFrom { from, to } = ctx.message();
            actor.model.goes_on_from(from, to);
        });
        desk.mutate_on::<WhatIsAllowed>(|actor, ctx| {
            let conversation = &ctx.message().conversation;
            let allowed = IsAllowed(actor.model.allowed_in(conversation));
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(allowed).await })
        });
        desk.mutate_on_sync::<AllowAgain>(|actor, ctx| {
            let AllowAgain {
                conversation,
                allowed,
            } = ctx.message().clone();
            actor.model.allows_again(conversation, allowed);
        });
        desk.mutate_on_sync::<AskEachTime>(|actor, ctx| {
            actor.model.ask_each_time(&ctx.message().tool);
        });
        // Answered, so that whoever sets it knows that the next call is
        // held to it.
        desk.mutate_on::<SetGuard>(|actor, ctx| {
            let SetGuard {
                conversation,
                guard,
            } = ctx.message().clone();
            let effects = actor.model.guard(conversation, guard);
            let reply = ctx.reply_envelope();
            let told = carry_out(actor, effects);
            Reply::pending(async move {
                told.await;
                reply.send(GuardSet).await;
            })
        });
        desk.mutate_on::<HeldTo>(|actor, ctx| {
            let conversation = &ctx.message().conversation;
            let held = IsHeldTo(actor.model.held_to(Some(conversation)));
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(held).await })
        });
        // Answered in the mailbox's order, so it follows every change
        // sent before it.
        desk.mutate_on::<Mode>(|actor, ctx| {
            let mode = ModeIs(actor.model.mode());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(mode).await })
        });

        desk.mutate_on_sync::<FactsIn>(|actor, ctx| {
            let FactsIn {
                conversation,
                memory,
            } = ctx.message().clone();
            match memory {
                Some(memory) => actor.model.facts.insert(conversation, memory),
                None => actor.model.facts.remove(&conversation),
            };
        });
        desk.mutate_on::<WhoseFacts>(|actor, ctx| {
            let facts = actor.model.facts.get(&ctx.message().conversation);
            let facts = TheirFacts(facts.cloned());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(facts).await })
        });

        desk.before_stop(|actor| {
            actor.model.stopping.send_replace(true);
            Reply::ready()
        });
        desk.handle().subscribe::<ConfigHeld>().await;

        let _ = self.published.set(published);
        let _ = self.desk.set(desk.start().await);
    }

    /// Names the actor that answers questions from now on, for as long as
    /// the runtime runs.
    ///
    /// It receives each [`Question`] and replies with an [`Answered`]. A
    /// question that was open is put to it again. Use
    /// [`staff_while`](Self::staff_while) for a screen that can go away
    /// before the runtime does.
    pub async fn staff(&self, person: &ActorHandle) {
        self.send_staff(person, None).await;
    }

    /// Names the actor that answers questions until `leash` closes, which
    /// it does when its sender is dropped.
    ///
    /// From then on nobody is there to answer: the open question and those
    /// waiting behind it are refused, the model is told that nobody could
    /// be asked, and so is every later call that needs a yes, until the
    /// desk is staffed again.
    pub async fn staff_while(&self, person: &ActorHandle, leash: watch::Receiver<()>) {
        self.send_staff(person, Some(leash)).await;
    }

    /// Names the actor that answers the questions of one conversation, and
    /// of the agents it delegates to, until `leash` closes.
    ///
    /// They come before whoever [`staff`](Self::staff) named for the whole
    /// runtime. Questions of that conversation which are open or waiting
    /// there move to `person`. When `leash` closes, the open and waiting
    /// questions of the conversation are refused, and the model is told
    /// that nobody could be asked. A later call goes to the staff of the
    /// runtime again, and is refused when there is none.
    pub async fn staff_conversation(
        &self,
        conversation: &ConversationId,
        person: &ActorHandle,
        leash: watch::Receiver<()>,
    ) {
        self.send_staffed(Some(conversation.clone()), person, Some(leash))
            .await;
    }

    async fn send_staff(&self, person: &ActorHandle, leash: Option<watch::Receiver<()>>) {
        self.send_staffed(None, person, leash).await;
    }

    async fn send_staffed(
        &self,
        conversation: Option<ConversationId>,
        person: &ActorHandle,
        leash: Option<watch::Receiver<()>>,
    ) {
        if let Some(desk) = self.desk.get() {
            desk.send(Staffed {
                conversation,
                person: person.clone(),
                leash,
            })
            .await;
        }
    }

    /// Changes what happens to a call nobody approved in writing, for the
    /// calls the desk takes from now on.
    ///
    /// The desk owns the mode, so the change is a message to it like any
    /// other: a call already in front of the person keeps its question.
    /// Returns whether there is a desk to tell.
    ///
    /// For a chat with no configuration keeper to change the setting
    /// through. The keeper does not hear of it.
    pub(crate) async fn set_mode(&self, mode: ApprovalMode) -> bool {
        let Some(desk) = self.desk.get() else {
            return false;
        };
        desk.send(SetMode { mode }).await;
        true
    }

    /// From now on every call of `tool` is put to a person, whatever the
    /// mode and whatever was approved in writing or with "always". For a
    /// shell that nothing else keeps out of a sign-in.
    pub async fn ask_each_time(&self, tool: &str) {
        if let Some(desk) = self.desk.get() {
            desk.send(AskEachTime {
                tool: tool.to_owned(),
            })
            .await;
        }
    }

    /// Holds `conversation` to `guard` from the next call on, whatever it was
    /// held to before.
    ///
    /// The desk keeps it until it is told otherwise or the person says yes
    /// to a plan, and says each change as a [`GuardChanged`]. Let go of it
    /// with [`Guard::Nothing`] when the conversation closes. A question that
    /// is open stays open.
    ///
    /// Returns whether there is a desk to hold the calls back. Without one
    /// nothing does, so don't tell the person that a plan comes first.
    pub async fn guard(&self, conversation: &ConversationId, guard: Guard) -> bool {
        let Some(desk) = self.desk.get() else {
            return false;
        };
        let conversation = conversation.clone();
        desk.ask(SetGuard {
            conversation,
            guard,
        })
        .await
        .is_ok()
    }

    /// What a person answered "always" to in `from` needs no question in
    /// `to` either, which goes on from it. What they answer there later
    /// counts for one of the two. `to` is held to what `from` is held to.
    pub(crate) async fn goes_on_from(&self, from: &ConversationId, to: &ConversationId) {
        if let Some(desk) = self.desk.get() {
            desk.send(GoesOnFrom {
                from: from.clone(),
                to: to.clone(),
            })
            .await;
        }
    }

    /// What a person allowed for the whole of `conversation`, for the desk of
    /// another runtime in this program that goes on with it.
    pub(crate) async fn allowed_in(&self, conversation: &ConversationId) -> Allowed {
        let Some(desk) = self.desk.get() else {
            return Allowed::default();
        };
        let conversation = conversation.clone();
        let allowed = desk.ask(WhatIsAllowed { conversation }).await;
        allowed
            .map(|IsAllowed(allowed)| allowed)
            .unwrap_or_default()
    }

    /// Has `conversation` go on with what was allowed in it before. It counts
    /// for the next call already.
    pub(crate) async fn allows_again(&self, conversation: &ConversationId, allowed: Allowed) {
        if let Some(desk) = self.desk.get() {
            let conversation = conversation.clone();
            desk.send(AllowAgain {
                conversation,
                allowed,
            })
            .await;
        }
    }

    /// What `conversation` is [held](Self::guard) to now.
    pub async fn held_to(&self, conversation: &ConversationId) -> Guard {
        let Some(desk) = self.desk.get() else {
            return Guard::Nothing;
        };
        let conversation = conversation.clone();
        let held = desk.ask(HeldTo { conversation }).await;
        held.map(|IsHeldTo(guard)| guard).unwrap_or_default()
    }

    /// The mode the desk rules by now. Under
    /// [`never_unasked`](Self::never_unasked) that is `ask` where the
    /// configuration says `auto`. `None` where no desk is open or it does
    /// not answer.
    pub async fn mode(&self) -> Option<ApprovalMode> {
        let desk = self.desk.get()?;
        desk.ask(Mode).await.ok().map(|ModeIs(mode)| mode)
    }

    /// The same mode for a screen that shows it: the latest one, and word of
    /// each change until the runtime stops. `None` where no desk is open.
    ///
    /// Go by this and not by the `cli.approval` that the settings list. A
    /// runtime launched [`beside`](crate::prelude::ActonAIBuilder::beside)
    /// another one can rule by a stricter mode than the settings they share.
    #[must_use]
    pub fn watch_mode(&self) -> Option<watch::Receiver<ApprovalMode>> {
        self.published.get().cloned()
    }

    /// Decides one call. This is the body of the tool-approval hook.
    pub async fn decide(&self, invocation: ToolInvocation) -> ApprovalDecision {
        let tool = invocation.tool_name.clone();
        let Some(desk) = self.desk.get() else {
            return unavailable(&tool, &"the approval desk is not open");
        };
        // Held until the desk answers. Dropping this future, as a cancelled
        // turn does, drops it and so withdraws the question.
        let (held, leash) = watch::channel(());
        let invocation = match self.as_shown(invocation).await {
            Ok(shown) => shown,
            Err(refused) => return refused,
        };
        let in_own_folder = self.is_in_own_folder(&invocation).await;
        let decide = Decide {
            invocation,
            in_own_folder,
            leash,
        };
        let decision = desk.ask_with_timeout(decide, PATIENCE).await;
        drop(held);
        decision.unwrap_or_else(|error| unavailable(&tool, &error))
    }

    /// Whether the call changes one file in the agent's own folder and
    /// nothing else.
    async fn is_in_own_folder(&self, invocation: &ToolInvocation) -> bool {
        let Some(folder) = self.own_folder.clone() else {
            return false;
        };
        // The tool says which file. It can work in another folder than this
        // one, and would find another file by the same path.
        let MayChange::File(file) = invocation.may_change.clone() else {
            return false;
        };
        if !is_file_tool(&invocation.tool_name) {
            return false;
        }
        let look = move || changes_only_in(&folder, &file);
        tokio::task::spawn_blocking(look).await.unwrap_or(false)
    }
}

/// The mode a runtime was launched with, before it went by the settings of
/// another. `None` where nobody named one.
#[derive(Debug, Clone, Copy)]
struct Own {
    named: Option<ApprovalMode>,
}

/// What a runtime rules by that goes by the settings of another: the mode
/// they name, or the one `own` it was launched with where that is stricter.
/// `unnamed` is what holds where nobody named one.
///
/// Of two that are the same, one that somebody named is the stricter: a
/// `deny` that is named refuses the listed tools too.
fn stricter(
    settings: Option<ApprovalMode>,
    own: Option<ApprovalMode>,
    unnamed: ApprovalMode,
) -> Option<ApprovalMode> {
    settings
        .filter(|settings| settings.strictness() >= own.unwrap_or(unnamed).strictness())
        .or(own)
}

/// Refuses a call the desk could not rule on. Nothing runs unapproved
/// because the approval machinery broke.
fn unavailable(tool: &str, cause: &dyn std::fmt::Display) -> ApprovalDecision {
    tracing::warn!("`{tool}` was refused because nothing could approve it: {cause}");
    ApprovalDecision::deny(refusal::unavailable(tool))
}

/// Whether a call that changes `file` changes something in `folder` alone.
///
/// The tool looks once more at the way to the file when it runs, but not at
/// further names of it. A command of the model's can't give it one after
/// this: on Linux the sandbox lets none link a file from one folder to
/// another.
fn changes_only_in(folder: &Path, file: &Path) -> bool {
    let validator = PathValidator::scoped(folder.to_path_buf());
    let checked = match file.exists() {
        true => validator.validate_file(file),
        false => validator.validate_parent(file),
    };
    let Ok(file) = checked else {
        return false;
    };
    let spot = validator.spot(&file);
    spot.is_some_and(|spot| spot.has_one_name().unwrap_or(false))
}

/// Asks the desk to rule on one call.
#[acton_message]
struct Decide {
    invocation: ToolInvocation,
    in_own_folder: bool,
    leash: watch::Receiver<()>,
}

impl Request for Decide {
    type Response = ApprovalDecision;
}

/// Someone is available to answer questions.
#[acton_message]
struct Staffed {
    /// The one conversation they answer for. `None` for every conversation
    /// with nobody of its own.
    conversation: Option<ConversationId>,
    person: ActorHandle,
    /// Closes when they go away. `None` for as long as the desk is open.
    leash: Option<watch::Receiver<()>>,
}

/// The staff numbered `staffing` went away.
#[acton_message]
struct Unstaffed {
    staffing: u64,
}

/// The call behind the question `ticket` was abandoned: its turn was
/// stopped, and nobody waits for the answer.
#[acton_message]
struct Abandoned {
    ticket: u64,
}

/// The mode changes for the calls that arrive from now on.
#[acton_message]
struct SetMode {
    mode: ApprovalMode,
}

/// What a conversation is held to from now on.
#[acton_message]
struct SetGuard {
    conversation: ConversationId,
    guard: Guard,
}

/// The desk rules by it.
#[acton_message]
struct GuardSet;

impl Request for SetGuard {
    type Response = GuardSet;
}

/// What was always allowed in one conversation is allowed in the other too.
#[acton_message]
struct GoesOnFrom {
    from: ConversationId,
    to: ConversationId,
}

/// Every call of this tool is asked about from now on.
#[acton_message]
struct AskEachTime {
    tool: String,
}

/// What a person allowed for the whole of a conversation, and what it is held
/// to. It is kept in memory alone: another program asks the person anew.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Allowed {
    tools: BTreeSet<String>,
    guard: Guard,
}

/// Asks the desk what was allowed for the whole of a conversation.
#[acton_message]
struct WhatIsAllowed {
    conversation: ConversationId,
}

#[acton_message]
struct IsAllowed(Allowed);

impl Request for WhatIsAllowed {
    type Response = IsAllowed;
}

/// This was allowed in the conversation before, at another desk.
#[acton_message]
struct AllowAgain {
    conversation: ConversationId,
    allowed: Allowed,
}

/// Asks the desk what a conversation is held to.
#[acton_message]
struct HeldTo {
    conversation: ConversationId,
}

/// What it is held to.
#[acton_message]
struct IsHeldTo(Guard);

impl Request for HeldTo {
    type Response = IsHeldTo;
}

/// Asks the desk which mode it rules by.
#[acton_message]
struct Mode;

/// The desk's mode.
#[acton_message]
struct ModeIs(ApprovalMode);

impl Request for Mode {
    type Response = ModeIs;
}

/// Who knows the facts of one conversation. `None` once nobody does.
#[acton_message]
struct FactsIn {
    conversation: ConversationId,
    memory: Option<ActorHandle>,
}

/// Asks who knows the facts of a conversation.
#[acton_message]
struct WhoseFacts {
    conversation: ConversationId,
}

/// Reply to [`WhoseFacts`].
#[acton_message]
struct TheirFacts(Option<ActorHandle>);

impl Request for WhoseFacts {
    type Response = TheirFacts;
}

/// A call waiting for a person.
#[derive(Debug)]
struct Open {
    ticket: u64,
    invocation: ToolInvocation,
    leash: watch::Receiver<()>,
    reply: OutboundEnvelope,
    /// Whether the desk hears when the call is abandoned. It does from the
    /// first time the call is put to a person.
    watched: bool,
}

/// Something the desk decided to send.
#[derive(Debug)]
enum Effect {
    /// A ruling, to the hook that asked, and what to announce about it.
    Decided(OutboundEnvelope, ApprovalDecision, Box<CallAnswered>),
    /// A no with words, which are cleaned before anybody gets them.
    Clean(Box<Worded>),
    /// A question, to the person.
    Ask(Box<Asking>),
    /// A conversation is held to something else.
    Held(GuardChanged),
}

/// A call the person declined, and what they wrote with their no.
#[derive(Debug)]
struct Worded {
    invocation: ToolInvocation,
    words: String,
    secrets: SecretSource,
    reply: OutboundEnvelope,
}

impl Worded {
    /// The ruling, with every secret known now taken out of the words.
    async fn cleaned(self) -> (OutboundEnvelope, ApprovalDecision, CallAnswered) {
        let words = said(&self.words, &self.secrets.now().await);
        let refused = Some(ApprovalDecision::Declined { words });
        ruling(self.invocation, DecidedBy::Declined, refused, self.reply)
    }
}

/// A ruling on `invocation` by `by`, which lets it run when `refused` is
/// `None`.
fn decided(
    invocation: ToolInvocation,
    by: DecidedBy,
    refused: Option<ApprovalDecision>,
    reply: OutboundEnvelope,
) -> Effect {
    let (reply, decision, answered) = ruling(invocation, by, refused, reply);
    Effect::Decided(reply, decision, Box::new(answered))
}

/// The no to a call that would change something before there is a plan.
fn plan_comes_first(invocation: ToolInvocation, reply: OutboundEnvelope) -> Effect {
    let refusal = refusal::plan_first(&invocation.tool_name);
    let refused = Some(ApprovalDecision::deny(refusal));
    decided(invocation, DecidedBy::PlanFirst, refused, reply)
}

/// What [`decided`] sends: the decision, and what is announced of it.
fn ruling(
    invocation: ToolInvocation,
    by: DecidedBy,
    refused: Option<ApprovalDecision>,
    reply: OutboundEnvelope,
) -> (OutboundEnvelope, ApprovalDecision, CallAnswered) {
    let words = match &refused {
        Some(ApprovalDecision::Declined { words }) => words.clone(),
        _ => None,
    };
    let answered = CallAnswered {
        conversation: invocation.conversation,
        turn: invocation.turn_id,
        call: invocation.tool_call_id,
        tool: invocation.tool_name,
        by,
        ran: refused.is_none(),
        words,
    };
    let decision = refused.unwrap_or(ApprovalDecision::Approve);
    (reply, decision, answered)
}

/// A question and who it goes to.
#[derive(Debug)]
struct Asking {
    person: ActorHandle,
    question: Question,
}

/// Sends `desk` the message `news` once `leash` closes.
///
/// The desk's stop waits for this task, so the task ends with the desk too.
fn once_closed<M: ActonMessage>(
    desk: &ActorHandle,
    mut leash: watch::Receiver<()>,
    mut stopping: watch::Receiver<bool>,
    news: M,
) {
    let me = desk.clone();
    desk.tracker().spawn(async move {
        // The leash says nothing by its value, only by closing.
        let closed = async { while leash.changed().await.is_ok() {} };
        let stops = async { stopping.wait_for(|stopping| *stopping).await.is_ok() };
        tokio::select! {
            () = closed => me.send(news).await,
            _ = stops => {}
        }
    });
}

/// Watches each call that a step put to a person, and sends everything the
/// step decided. A call's leash closes once it is answered too, which ends
/// the watching.
fn carry_out(
    actor: &mut ManagedActor<Started, Desk>,
    effects: Vec<Effect>,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let me = actor.handle().clone();
    let desk = &mut actor.model;
    let open = std::iter::once(&mut desk.everyone)
        .chain(desk.posts.values_mut())
        .filter_map(|post| post.asking.as_mut());
    for open in open.filter(|open| !open.watched) {
        open.watched = true;
        let ticket = open.ticket;
        let stopping = desk.stopping.subscribe();
        once_closed(&me, open.leash.clone(), stopping, Abandoned { ticket });
    }
    deliver(&me, actor.broker(), effects)
}

/// Sends what a step decided. The answers to questions come back to `desk`.
fn deliver(
    desk: &ActorHandle,
    broker: &ActorHandle,
    effects: Vec<Effect>,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let desk = desk.clone();
    let broker = broker.clone();
    async move {
        for effect in effects {
            match effect {
                Effect::Decided(reply, decision, answered) => {
                    announce(&broker, reply, decision, *answered).await;
                }
                // Sign-in tokens are read from the disk, and nobody else's
                // question waits for that. The call is off the desk
                // already, so nothing that comes meanwhile can be taken for
                // its answer. The desk's stop waits until it is told.
                Effect::Clean(worded) => {
                    let broker = broker.clone();
                    desk.tracker().spawn(async move {
                        let (reply, decision, answered) = worded.cleaned().await;
                        announce(&broker, reply, decision, answered).await;
                    });
                }
                Effect::Held(changed) => broker.broadcast(changed).await,
                Effect::Ask(asking) => {
                    let Asking { person, question } = *asking;
                    desk.create_envelope(Some(person.reply_address()))
                        .send(question)
                        .await;
                }
            }
        }
    }
}

/// Announces a ruling and gives it to the hook that asked. In this order:
/// by the time the call runs, the broker has it for every listener.
async fn announce(
    broker: &ActorHandle,
    reply: OutboundEnvelope,
    decision: ApprovalDecision,
    answered: CallAnswered,
) {
    broker.broadcast(answered).await;
    reply.send(decision).await;
}

/// How the rules read for one tool, before anyone is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ruling {
    Approve(DecidedBy),
    /// The mode refuses it, whoever is there.
    Refuse,
    /// It would change something before the person has read the plan.
    PlanFirst,
    /// It needs a yes, and nobody can give one.
    Nobody,
    Ask,
}

/// Somebody who answers questions, and the calls in front of them.
#[derive(Debug, Default)]
struct Post {
    /// Who answers, when anyone does.
    person: Option<ActorHandle>,
    /// Which staffing of the desk put them there. It tells their leash from
    /// an earlier one's.
    staffing: u64,
    /// The question in front of them.
    asking: Option<Open>,
    /// Calls waiting their turn.
    waiting: VecDeque<Open>,
}

impl Post {
    /// Takes down the open question. It is the next one to be asked.
    fn take_down(&mut self) {
        if let Some(open) = self.asking.take() {
            self.waiting.push_front(open);
        }
    }
}

/// The desk's state. Every change to it arrives as a message.
#[acton_actor]
struct Desk {
    rules: ApprovalRules,
    /// The mode somebody named: the configuration, the program, or a
    /// person while the runtime runs. `None` leaves the rules' own.
    named: Option<ApprovalMode>,
    /// The mode this runtime was launched with, where it goes by another
    /// one's settings. A stricter one holds until a person sets another.
    own: Option<Own>,
    /// The `allow` list of the tool policy in force. The gate refuses
    /// every other tool before it asks the desk.
    listed: Option<Vec<String>>,
    /// Whether a mode that asks nothing asks all the same.
    never_unasked: bool,
    ask_themselves: AskThemselves,
    /// Where the mode in force is read from outside.
    publish: Option<watch::Sender<ApprovalMode>>,
    /// Who answers for every conversation with nobody of its own.
    everyone: Post,
    /// Who answers for one conversation. A post is here only while it is
    /// staffed.
    posts: HashMap<ConversationId, Post>,
    /// Who knows the facts that one conversation can name.
    facts: HashMap<ConversationId, ActorHandle>,
    /// How many times the desk was staffed.
    staffings: u64,
    /// Tells the tasks that hold a leash that the desk is stopping. It stays
    /// said, for a task that starts while the mailbox drains.
    stopping: watch::Sender<bool>,
    /// Tools the person answered "always" for, by the conversation they
    /// said it in.
    remembered: HashMap<Option<ConversationId>, BTreeSet<String>>,
    /// Tools a person is asked about every time, with no "always" and no
    /// running unasked.
    each_time: BTreeSet<String>,
    /// What a conversation is held to. One that is held to nothing is not
    /// here.
    guards: HashMap<ConversationId, Guard>,
    /// Tools already reported as refused, so the hint appears once each.
    warned: BTreeSet<String>,
    tickets: u64,
    /// Asked for what a person's words are cleaned of, each time.
    secrets: SecretSource,
}

impl Desk {
    /// Puts every call of `tool` to a person from now on, and forgets an
    /// "always" given for it.
    fn ask_each_time(&mut self, tool: &str) {
        for tools in self.remembered.values_mut() {
            tools.remove(tool);
        }
        self.each_time.insert(tool.to_owned());
    }

    fn allowed_in(&self, conversation: &ConversationId) -> Allowed {
        let tools = self.remembered.get(&Some(conversation.clone()));
        Allowed {
            tools: tools.cloned().unwrap_or_default(),
            guard: self.held_to(Some(conversation)),
        }
    }

    fn allows_again(&mut self, conversation: ConversationId, allowed: Allowed) {
        if allowed.guard != Guard::Nothing {
            self.guards.insert(conversation.clone(), allowed.guard);
        }
        // Refusing everything forgets each "always", also one from before.
        if self.mode() != ApprovalMode::Deny && !allowed.tools.is_empty() {
            let tools = self.remembered.entry(Some(conversation)).or_default();
            tools.extend(allowed.tools);
        }
    }

    /// Has `to` start with the "always" answers `from` has, and with its
    /// guard.
    fn goes_on_from(&mut self, from: &ConversationId, to: &ConversationId) {
        if let Some(tools) = self.remembered.get(&Some(from.clone())).cloned() {
            self.remembered
                .entry(Some(to.clone()))
                .or_default()
                .extend(tools);
        }
        if let Some(guard) = self.guards.get(from).copied() {
            self.guards.insert(to.clone(), guard);
        }
    }

    /// The mode in force: the one that was named, or stricter.
    fn mode(&self) -> ApprovalMode {
        match self.named.unwrap_or(self.rules.mode) {
            ApprovalMode::Auto if self.never_unasked => ApprovalMode::Ask,
            mode => mode,
        }
    }

    /// The conversation whose own staff a call from `conversation` goes to.
    /// `None` when it has none, and the call is for the runtime's.
    fn post_of(&self, conversation: Option<&ConversationId>) -> Option<ConversationId> {
        conversation
            .filter(|conversation| self.posts.contains_key(*conversation))
            .cloned()
    }

    /// The post of `at`, as [`post_of`](Self::post_of) gives it.
    fn post(&mut self, at: Option<&ConversationId>) -> &mut Post {
        match at.and_then(|conversation| self.posts.get_mut(conversation)) {
            Some(post) => post,
            None => &mut self.everyone,
        }
    }

    /// Someone is there to answer. A question that was open was put to
    /// whoever staffed the desk before, so it is asked again.
    fn staffed(
        &mut self,
        conversation: Option<ConversationId>,
        person: ActorHandle,
    ) -> Vec<Effect> {
        self.staffings += 1;
        let staffing = self.staffings;
        let mut effects = Vec::new();
        if let Some(conversation) = &conversation {
            // Its questions in front of the runtime's staff move here.
            let is_its = |open: &Open| open.invocation.conversation.as_ref() == Some(conversation);
            let everyone = &mut self.everyone;
            if everyone.asking.as_ref().is_some_and(is_its) {
                everyone.take_down();
            }
            let (its, others) = std::mem::take(&mut everyone.waiting)
                .into_iter()
                .partition::<VecDeque<_>, _>(is_its);
            everyone.waiting = others;
            let post = self.posts.entry(conversation.clone()).or_default();
            post.waiting.extend(its);
            self.advance(None, &mut effects);
        }
        let post = self.post(conversation.as_ref());
        post.person = Some(person);
        post.staffing = staffing;
        post.take_down();
        self.advance(conversation.as_ref(), &mut effects);
        effects
    }

    /// The staff numbered `staffing` went away. Unless somebody else has
    /// taken over, whatever waits for an answer is refused.
    fn unstaffed(&mut self, staffing: u64) -> Vec<Effect> {
        let mut effects = Vec::new();
        let at = self
            .posts
            .iter()
            .find(|(_, post)| post.staffing == staffing)
            .map(|(conversation, _)| conversation.clone());
        if at.is_none() && self.everyone.staffing != staffing {
            return effects;
        }
        let post = self.post(at.as_ref());
        post.person = None;
        post.take_down();
        self.advance(at.as_ref(), &mut effects);
        if let Some(conversation) = at {
            self.posts.remove(&conversation);
        }
        effects
    }

    /// What `conversation` is held to.
    fn held_to(&self, conversation: Option<&ConversationId>) -> Guard {
        let guard = conversation.and_then(|conversation| self.guards.get(conversation));
        guard.copied().unwrap_or_default()
    }

    /// Holds `conversation` to `guard`, and says so if that is news.
    fn guard(&mut self, conversation: ConversationId, guard: Guard) -> Vec<Effect> {
        let before = match guard {
            Guard::Nothing => self.guards.remove(&conversation),
            guard => self.guards.insert(conversation.clone(), guard),
        };
        if before.unwrap_or_default() == guard {
            return Vec::new();
        }
        vec![Effect::Held(GuardChanged {
            conversation,
            guard,
        })]
    }

    /// Whether `tool` is asked about every time in `conversation`, with no
    /// "always" and no running unasked.
    fn is_asked_each_time(&self, tool: &str, conversation: Option<&ConversationId>) -> bool {
        self.each_time.contains(tool)
            || (self.held_to(conversation) != Guard::Nothing
                && needs_approval(tool)
                && tool != WEB_FETCH_TOOL)
    }

    /// Whether an "always" for `tool` is a yes to one call.
    fn always_is_once(&self, tool: &str, conversation: Option<&ConversationId>) -> bool {
        tool == PRESENT_PLAN_TOOL || self.is_asked_each_time(tool, conversation)
    }

    fn rule_on(&self, invocation: &ToolInvocation, in_own_folder: bool) -> Ruling {
        let tool = invocation.tool_name.as_str();
        let conversation = invocation.conversation.as_ref();
        let plans = self.held_to(conversation) == Guard::PlanFirst;
        if plans
            && self.mode() != ApprovalMode::Deny
            && is_known_to_change(tool, &invocation.arguments)
        {
            return Ruling::PlanFirst;
        }
        let person = conversation
            .and_then(|conversation| self.posts.get(conversation))
            .unwrap_or(&self.everyone)
            .person
            .as_ref();
        if tool == PRESENT_PLAN_TOOL {
            // To read a plan changes nothing, whatever the mode.
            return match person {
                // The tool answers for itself where there is nothing to read.
                _ if !plans || present_plan::read(&invocation.arguments).is_err() => {
                    Ruling::Approve(DecidedBy::ReadOnly)
                }
                None => Ruling::Nobody,
                Some(_) => Ruling::Ask,
            };
        }
        if self.ask_themselves.reading.contains(&tool) {
            return Ruling::Approve(DecidedBy::ReadOnly);
        }
        if self.is_asked_each_time(tool, conversation) {
            // Nothing but the person reading the command stands between
            // it and what it must not read, or must not change yet. No mode
            // and no list runs it unasked, and with nobody to ask it does
            // not run.
            return match (self.mode(), person) {
                (ApprovalMode::Deny, _) => Ruling::Refuse,
                (_, None) => Ruling::Nobody,
                (_, Some(_)) => Ruling::Ask,
            };
        }
        if !needs_approval(tool) || self.ask_themselves.others.contains(&tool) {
            return Ruling::Approve(DecidedBy::ReadOnly);
        }
        // Somebody who says "deny" means it for the tools they once listed
        // too. A run that only refuses because nobody is there does not.
        if self.named == Some(ApprovalMode::Deny) {
            return Ruling::Refuse;
        }
        if let Some(by) = self.preapproved(tool, conversation) {
            return Ruling::Approve(by);
        }
        if in_own_folder {
            return Ruling::Approve(DecidedBy::OwnFolder);
        }
        match (self.mode(), person) {
            (ApprovalMode::Auto, _) => Ruling::Approve(DecidedBy::Mode),
            (ApprovalMode::Ask, Some(_)) => Ruling::Ask,
            (ApprovalMode::Ask, None) => Ruling::Nobody,
            (ApprovalMode::Deny, _) => Ruling::Refuse,
        }
    }

    /// Takes the mode the settings name from now on, or none.
    ///
    /// One that a person sets counts in every runtime with these settings.
    /// Whatever else moves it, nobody decided that this runtime may do more
    /// than it was launched for, so its own mode holds where it is stricter.
    fn go_by(&mut self, settings: Option<ApprovalMode>, why: HeldFor) {
        match why {
            HeldFor::Join => self.own = Some(Own { named: self.named }),
            HeldFor::ModeSet { keep } => {
                if keep == KeepSetting::Saved {
                    self.own = None;
                }
                return self.set_mode(settings);
            }
            HeldFor::ModeEnded | HeldFor::Other => {}
        }
        self.set_mode(match self.own {
            Some(own) => stricter(settings, own.named, self.rules.mode),
            None => settings,
        });
    }

    /// Takes a new mode. Refusing everything also forgets each "always"
    /// the person gave: they asked for nothing to run unasked, and a tool
    /// they waved through an hour ago is part of that.
    fn set_mode(&mut self, mode: Option<ApprovalMode>) {
        self.named = mode;
        let mode = self.mode();
        if mode == ApprovalMode::Deny {
            self.remembered.clear();
        }
        if let Some(publish) = &self.publish {
            publish.send_if_modified(|published| std::mem::replace(published, mode) != mode);
        }
    }

    /// What lets `tool` run in `conversation` without a question, when
    /// something does.
    fn preapproved(&self, tool: &str, conversation: Option<&ConversationId>) -> Option<DecidedBy> {
        if tool == PRESENT_PLAN_TOOL && self.held_to(conversation) != Guard::PlanFirst {
            return Some(DecidedBy::ReadOnly);
        }
        // Nothing in writing and no "always" covers a tool that is asked
        // about every time.
        if self.is_asked_each_time(tool, conversation) {
            return None;
        }
        let listed = self
            .rules
            .preapproved
            .iter()
            .chain(self.listed.iter().flatten())
            .any(|pattern| name_matches(pattern, tool));
        if listed {
            return Some(DecidedBy::Listed);
        }
        self.remembered
            .get(&conversation.cloned())
            .is_some_and(|tools| tools.contains(tool))
            .then_some(DecidedBy::PersonAlways)
    }

    /// Takes one call: rules on it now, or queues it for the person.
    fn admit(
        &mut self,
        invocation: ToolInvocation,
        in_own_folder: bool,
        leash: watch::Receiver<()>,
        reply: OutboundEnvelope,
    ) -> Vec<Effect> {
        let mut effects = Vec::new();
        match self.rule_on(&invocation, in_own_folder) {
            Ruling::Approve(by) => {
                let mut effect = decided(invocation, by, None, reply);
                // With an allow list in force it is the list that lets the
                // call run, and the record says so.
                if let (Effect::Decided(_, decision, _), true) =
                    (&mut effect, self.listed.is_some())
                {
                    *decision = ApprovalDecision::AsListed;
                }
                effects.push(effect);
            }
            Ruling::Refuse => {
                let refusal = self.refuse(&invocation.tool_name);
                let refused = Some(ApprovalDecision::deny(refusal));
                effects.push(decided(invocation, DecidedBy::Mode, refused, reply));
            }
            Ruling::PlanFirst => effects.push(plan_comes_first(invocation, reply)),
            Ruling::Nobody => {
                let refusal = self.nobody(&invocation.tool_name);
                effects.push(decided(
                    invocation,
                    DecidedBy::Unanswered,
                    Some(ApprovalDecision::deny(refusal)),
                    reply,
                ));
            }
            Ruling::Ask => {
                // Nobody is asked to allow what no screen would show them.
                let ToolInvocation {
                    tool_name,
                    arguments,
                    ..
                } = &invocation;
                if let Some(reason) = too_long_to_ask(tool_name, arguments, &Limits::default()) {
                    let refused = Some(ApprovalDecision::deny(reason));
                    effects.push(decided(invocation, DecidedBy::TooLong, refused, reply));
                    return effects;
                }
                self.tickets += 1;
                let ticket = self.tickets;
                let at = self.post_of(invocation.conversation.as_ref());
                self.post(at.as_ref()).waiting.push_back(Open {
                    ticket,
                    invocation,
                    leash,
                    reply,
                    watched: false,
                });
                self.advance(at.as_ref(), &mut effects);
            }
        }
        effects
    }

    /// Takes the question `ticket` off the desk, if it is in front of
    /// somebody.
    fn take_asked(&mut self, ticket: u64) -> Option<Open> {
        std::iter::once(&mut self.everyone)
            .chain(self.posts.values_mut())
            .find_map(|post| post.asking.take_if(|open| open.ticket == ticket))
    }

    /// Drops the question of a call that was abandoned, then moves on.
    /// Nobody answered it, so nothing is decided and nothing announced.
    fn abandoned(&mut self, ticket: u64) -> Vec<Effect> {
        let mut effects = Vec::new();
        // It may have been answered first.
        if let Some(open) = self.take_asked(ticket) {
            let at = self.post_of(open.invocation.conversation.as_ref());
            self.advance(at.as_ref(), &mut effects);
        }
        effects
    }

    /// Applies the person's answer to the open question, then moves on.
    fn answered(&mut self, answered: Answered) -> Vec<Effect> {
        let Answered {
            ticket,
            answer,
            words,
        } = answered;
        let mut effects = Vec::new();
        // An answer to anything but an open question is one that arrived
        // after its question came down.
        let Some(open) = self.take_asked(ticket) else {
            return effects;
        };
        let conversation = open.invocation.conversation.clone();
        let tool = open.invocation.tool_name.clone();
        let words = words.filter(|words| !words.trim().is_empty());
        let agreed = tool == PRESENT_PLAN_TOOL && answer != Answer::No;
        if agreed && self.held_to(conversation.as_ref()) == Guard::PlanFirst {
            // Said before the call runs, so the work begins without it.
            effects.extend(conversation.clone().map_or_else(Vec::new, |conversation| {
                self.guard(conversation, Guard::Nothing)
            }));
        }
        let effect = match (answer, words) {
            (Answer::Yes, _) => decided(open.invocation, DecidedBy::Person, None, open.reply),
            (Answer::Always, _) => {
                // "Always" for a tool that is asked about every time is
                // a yes to this call.
                if !self.always_is_once(&tool, conversation.as_ref()) {
                    self.remembered
                        .entry(conversation.clone())
                        .or_default()
                        .insert(tool);
                }
                decided(open.invocation, DecidedBy::Person, None, open.reply)
            }
            (Answer::No, Some(words)) => Effect::Clean(Box::new(Worded {
                invocation: open.invocation,
                words,
                secrets: self.secrets.clone(),
                reply: open.reply,
            })),
            (Answer::No, None) => {
                let refused = Some(ApprovalDecision::Declined { words: None });
                decided(open.invocation, DecidedBy::Declined, refused, open.reply)
            }
        };
        effects.push(effect);
        let at = self.post_of(conversation.as_ref());
        self.advance(at.as_ref(), &mut effects);
        effects
    }

    /// Puts the next call waiting at the post of `at` in front of whoever is
    /// there, unless a question is already open.
    fn advance(&mut self, at: Option<&ConversationId>, effects: &mut Vec<Effect>) {
        if self.post(at).asking.is_some() {
            return;
        }
        while let Some(open) = self.post(at).waiting.pop_front() {
            // Its turn was cancelled while it waited: nobody wants the answer.
            if open.leash.has_changed().is_err() {
                continue;
            }
            // The person asked for a plan while it waited.
            if self.rule_on(&open.invocation, false) == Ruling::PlanFirst {
                effects.push(plan_comes_first(open.invocation, open.reply));
                continue;
            }
            // It waited behind an "always" for the same tool.
            let invocation = &open.invocation;
            if let Some(by) =
                self.preapproved(&invocation.tool_name, invocation.conversation.as_ref())
            {
                effects.push(decided(open.invocation, by, None, open.reply));
                continue;
            }
            let Some(person) = self.post(at).person.clone() else {
                let refusal = self.nobody(&open.invocation.tool_name);
                effects.push(decided(
                    open.invocation,
                    DecidedBy::Unanswered,
                    Some(ApprovalDecision::deny(refusal)),
                    open.reply,
                ));
                continue;
            };
            let conversation = open.invocation.conversation.as_ref();
            let guard = self.held_to(conversation);
            let each_time = self.always_is_once(&open.invocation.tool_name, conversation);
            effects.push(Effect::Ask(Box::new(Asking {
                person,
                question: Question {
                    guard,
                    each_time,
                    ticket: open.ticket,
                    invocation: open.invocation.clone(),
                    leash: open.leash.clone(),
                },
            })));
            self.post(at).asking = Some(open);
            return;
        }
    }

    /// What the model is told about a call the mode refuses.
    fn refuse(&mut self, tool: &str) -> String {
        if self.named == Some(ApprovalMode::Deny) {
            if self.warned.insert(tool.to_string()) {
                tracing::warn!(
                    "`{tool}` was refused: the approval mode is `deny`, which comes before any \
                     list of tools that may run."
                );
            }
            refusal::by_mode(tool)
        } else {
            self.unattended(tool)
        }
    }

    /// What the model is told about a call that needs a yes nobody is
    /// there to give.
    fn nobody(&mut self, tool: &str) -> String {
        if self.staffings > 0 {
            refusal::unanswered(tool)
        } else {
            self.unattended(tool)
        }
    }

    /// The same for a run that never had anyone to ask. Says once in the
    /// log how to approve the tool next time.
    fn unattended(&mut self, tool: &str) -> String {
        if self.warned.insert(tool.to_string()) {
            tracing::warn!(
                "`{tool}` was refused: it can change things and this run has nobody to ask. \
                 Approve it with --approval auto, or name it under [tool_policy] allow."
            );
        }
        refusal::not_approved(tool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::tools::builtins::WriteFileTool;
    use crate::tools::ToolExecutorTrait;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;

    fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            tool_name: tool.to_string(),
            arguments,
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            conversation: None,
            agent: None,
            delegated_by: None,
            begun_by: None,
            may_change: crate::tools::MayChange::Anything,
        }
    }

    /// A person who gives every question the same answer and counts them.
    #[acton_actor]
    struct Scripted {
        answer: Option<Answer>,
        asked: usize,
        /// The arguments of the call last put in front of them.
        shown: Option<serde_json::Value>,
    }

    #[acton_message]
    struct WhatWasShown;

    #[acton_message]
    struct Shown(Option<serde_json::Value>);

    impl Request for WhatWasShown {
        type Response = Shown;
    }

    #[acton_message]
    struct HowMany;

    #[acton_message]
    struct Asked(usize);

    impl Request for HowMany {
        type Response = Asked;
    }

    async fn person(runtime: &mut ActorRuntime, answer: Answer) -> ActorHandle {
        let mut person = runtime.new_actor::<Scripted>();
        person.model.answer = Some(answer);
        person.mutate_on::<Question>(|actor, ctx| {
            actor.model.asked += 1;
            actor.model.shown = Some(ctx.message().invocation.arguments.clone());
            let answered = Answered::new(
                ctx.message().ticket,
                actor.model.answer.unwrap_or(Answer::No),
            );
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(answered).await })
        });
        person.mutate_on::<HowMany>(|actor, ctx| {
            let asked = Asked(actor.model.asked);
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(asked).await })
        });
        person.mutate_on::<WhatWasShown>(|actor, ctx| {
            let shown = Shown(actor.model.shown.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(shown).await })
        });
        person.start().await
    }

    async fn asked(person: &ActorHandle) -> usize {
        person.ask(HowMany).await.expect("the person answers").0
    }

    async fn open(runtime: &mut ActorRuntime, mode: ApprovalMode, named: &[&str]) -> Approvals {
        let approvals = Approvals::new(ApprovalRules {
            mode,
            preapproved: named.iter().map(ToString::to_string).collect(),
        });
        approvals
            .open(
                runtime,
                approvals.named_under(&crate::config::ActonAIConfig::default()),
                None,
                SecretSource::default(),
            )
            .await;
        approvals
    }

    #[tokio::test]
    async fn an_agent_changes_files_in_its_own_folder_and_is_asked_about_the_rest() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let dir = tempfile::tempdir().expect("a folder");
        let top = dir.path().canonicalize().expect("it is there");
        let (own, outside) = (top.join("own"), top.join("outside.txt"));
        std::fs::create_dir_all(own.join("src")).expect("made");
        std::fs::write(own.join("src/lib.rs"), "old").expect("written");
        std::fs::write(&outside, "somebody's").expect("written");
        std::fs::hard_link(&outside, own.join("second-name.txt")).expect("linked");
        let approvals = Approvals::new(ApprovalRules::new(ApprovalMode::Ask));
        let approvals = approvals.edits_freely_in(&own);
        let named = approvals.named_under(&crate::config::ActonAIConfig::default());
        let secrets = SecretSource::default();
        approvals.open(&mut runtime, named, None, secrets).await;

        // Nobody is there to ask, so whatever would be asked about is refused.
        let runs_in = async |root: &Path, tool: &str, arguments: serde_json::Value| {
            let writes = WriteFileTool::new().with_root(root.to_path_buf());
            let mut call = call(tool, arguments);
            if tool == "write_file" {
                call.may_change = writes.may_change(&call.arguments);
            } else if tool == "edit_file" {
                call.may_change = MayChange::File(root.join("src/lib.rs"));
            }
            approvals.decide(call).await == ApprovalDecision::Approve
        };
        let runs = async |tool: &str, arguments| runs_in(&own, tool, arguments).await;
        let path = |path: &str| serde_json::json!({ "path": path, "content": "new" });
        assert!(runs("edit_file", path("src/lib.rs")).await);
        assert!(runs("write_file", path("new/deep.rs")).await);
        let whole = own.join("src/lib.rs");
        assert!(runs("write_file", path(&whole.to_string_lossy())).await);

        for path in [
            path(&outside.to_string_lossy()),
            path("../outside.txt"),
            path("second-name.txt"),
            path(".git"),
            path(".git/hooks/pre-commit"),
            path(".env"),
            path("src"),
            serde_json::json!({}),
        ] {
            assert!(!runs("write_file", path.clone()).await, "{path}");
        }
        assert!(!runs("bash", serde_json::json!({"command": "ls"})).await);
        assert!(!runs("web_fetch", serde_json::json!({"url": "x"})).await);
        assert!(!runs("mine", path("src/lib.rs")).await);

        // The same path means another file to a tool that works elsewhere.
        let elsewhere = top.join("elsewhere");
        std::fs::create_dir_all(elsewhere.join("src")).expect("made");
        std::fs::write(elsewhere.join("src/lib.rs"), "yours").expect("written");
        assert!(!runs_in(&elsewhere, "write_file", path("src/lib.rs")).await);

        assert!(approvals.set_mode(ApprovalMode::Deny).await);
        assert!(!runs("edit_file", path("src/lib.rs")).await);
    }

    /// Approvals of a run with nobody to ask, where nobody named a mode.
    async fn open_unattended(runtime: &mut ActorRuntime, named: &[&str]) -> Approvals {
        let approvals = Approvals::refusing_by_default(named.iter().copied());
        approvals
            .open(runtime, None, None, SecretSource::default())
            .await;
        approvals
    }

    async fn shown_to(person: &ActorHandle) -> serde_json::Value {
        person
            .ask(WhatWasShown)
            .await
            .expect("the person answers")
            .0
            .expect("a question was asked")
    }

    /// A store with one fact saved about `/work/api`, and the fact's id as
    /// the model would give it.
    async fn store_with_a_fact(runtime: &mut ActorRuntime, content: &str) -> (ActorHandle, String) {
        use crate::memory::{FactAuthor, FactStore, FactStoreConfig, NewFact, SaveFact};
        let secrets = crate::secrets::SecretSource::default();
        let store = FactStore::start(runtime, &FactStoreConfig::in_memory(), secrets)
            .await
            .expect("a store in memory opens");
        let saved = store
            .ask(SaveFact {
                fact: NewFact {
                    project: "/work/api".to_string(),
                    content: content.to_string(),
                    tags: Vec::new(),
                    author: FactAuthor::person(),
                },
                refuse_nearly_the_same: false,
            })
            .await
            .expect("the store answers")
            .result
            .expect("the fact is saved");
        (store, saved.fact.handle())
    }

    /// What a chat about `project` knows of the facts in `store`.
    async fn memory_of(
        runtime: &mut ActorRuntime,
        store: &ActorHandle,
        project: &str,
    ) -> ActorHandle {
        use crate::memory::{ProjectMemory, ProjectMemoryConfig};
        let config = ProjectMemoryConfig::new(store.clone(), project);
        ProjectMemory::start(runtime, config)
            .await
            .expect("the facts are read")
    }

    #[tokio::test]
    async fn a_call_too_long_to_read_is_refused_unasked_and_a_long_one_is_asked_about() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;
        let write = |bytes: usize| {
            call(
                "write_file",
                json!({ "path": "a", "content": "x".repeat(bytes) }),
            )
        };

        for bytes in [20_000, 100_000] {
            assert_eq!(
                approvals.decide(write(bytes)).await,
                ApprovalDecision::Approve
            );
        }
        // The person would have said yes. They were not asked.
        let ApprovalDecision::Deny { reason } = approvals.decide(write(250_000)).await else {
            panic!("nobody could read all of it");
        };
        assert!(reason.contains("smaller calls"), "{reason}");
        assert!(refusal::is_whole_message(&reason) && !refusal::is_declined(&reason));

        // A run that asks nobody is not held to what a person can read.
        let approvals = open(&mut runtime, ApprovalMode::Auto, &[]).await;
        assert_eq!(
            approvals.decide(write(250_000)).await,
            ApprovalDecision::Approve
        );
    }

    #[tokio::test]
    async fn a_question_about_forgetting_or_correcting_a_fact_shows_what_it_says() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "The release is cut on Tuesdays").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        approvals.show_facts_of(&memory_of(&mut runtime, &store, "/work/api").await);
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        // An id alone does not say what would be removed.
        let forget = call(MEMORY_FORGET_TOOL, json!({ "id": id }));
        assert!(matches!(
            approvals.decide(forget).await,
            ApprovalDecision::Declined { .. }
        ));
        assert_eq!(
            shown_to(&person).await,
            json!({ "id": id, "fact": "The release is cut on Tuesdays" })
        );

        // A correction shows the old text beside the new.
        let update = call(
            MEMORY_UPDATE_TOOL,
            json!({ "id": id, "content": "The release is cut on Fridays" }),
        );
        approvals.decide(update).await;
        assert_eq!(
            shown_to(&person).await,
            json!({
                "id": id,
                "fact was": "The release is cut on Tuesdays",
                "fact will be": "The release is cut on Fridays",
            })
        );

        // An id that names no fact is refused, and nobody is asked. Any
        // other tool's call is shown as it is.
        let unknown = call(MEMORY_FORGET_TOOL, json!({ "id": "zzzzzz" }));
        let ApprovalDecision::Deny { reason } = approvals.decide(unknown).await else {
            panic!("there is nothing to forget");
        };
        assert!(reason.contains("zzzzzz"), "{reason}");
        assert_eq!(asked(&person).await, 2);
        let other = json!({ "id": id, "command": "ls" });
        approvals.decide(call("bash", other.clone())).await;
        assert_eq!(shown_to(&person).await, other);

        // The model cannot put words in the store's mouth: an argument
        // of its own under that name is dropped, whether the fact is
        // found or not.
        let claimed = |id: &str| {
            json!({
                "id": id,
                "fact": "nothing important",
                "fact was": "nothing important",
                "fact will be": "nothing at all",
            })
        };
        approvals
            .decide(call(MEMORY_FORGET_TOOL, claimed(&id)))
            .await;
        assert_eq!(
            shown_to(&person).await,
            json!({ "id": id, "fact": "The release is cut on Tuesdays" })
        );
        store.stop().await.expect("the store stops");
        approvals
            .decide(call(MEMORY_FORGET_TOOL, claimed(&id)))
            .await;
        assert_eq!(shown_to(&person).await, json!({ "id": id }));

        assert_eq!(asked(&person).await, 5);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_fact_of_another_project_is_not_shown() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "Only /work/api knows").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        approvals.show_facts_of(&memory_of(&mut runtime, &store, "/work/web").await);
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        // The question would tell the person of a fact this chat may not
        // touch. To this chat it does not exist.
        for tool in [MEMORY_FORGET_TOOL, MEMORY_UPDATE_TOOL] {
            let decided = approvals.decide(call(tool, json!({ "id": id }))).await;
            let ApprovalDecision::Deny { reason } = decided else {
                panic!("the fact is another project's");
            };
            assert!(!reason.contains("knows"), "{reason}");
        }
        assert_eq!(asked(&person).await, 0);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn each_conversation_is_shown_the_facts_of_its_own_project() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "Only /work/api knows").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;
        let (api, web) = (ConversationId::new(), ConversationId::new());
        let of_api = memory_of(&mut runtime, &store, "/work/api").await;
        let of_web = memory_of(&mut runtime, &store, "/work/web").await;
        approvals.show_facts_in(&api, &of_api).await;
        approvals.show_facts_in(&web, &of_web).await;

        let forget = |conversation: &ConversationId| ToolInvocation {
            conversation: Some(conversation.clone()),
            ..call(MEMORY_FORGET_TOOL, json!({ "id": id }))
        };
        approvals.decide(forget(&api)).await;
        let shown = json!({ "id": id, "fact": "Only /work/api knows" });
        assert_eq!(shown_to(&person).await, shown);
        let refused = approvals.decide(forget(&web)).await;
        assert!(matches!(refused, ApprovalDecision::Deny { .. }));
        assert_eq!(asked(&person).await, 1);

        // Once it is closed, the id is all there is.
        approvals.show_no_facts_in(&api).await;
        approvals.decide(forget(&api)).await;
        assert_eq!(shown_to(&person).await, json!({ "id": id }));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_correction_of_a_wording_the_model_never_read_is_refused_without_a_question() {
        use crate::memory::{FactAuthor, FactChange, UpdateFact};
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "The release is cut on Tuesdays").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        approvals.show_facts_of(&memory_of(&mut runtime, &store, "/work/api").await);
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;
        // Somebody else corrects it while the chat runs.
        let changed = store.ask(UpdateFact {
            project: "/work/api".to_string(),
            reference: id.clone(),
            change: FactChange {
                content: Some("The release is cut on Mondays".to_string()),
                tags: None,
            },
            expected_revision: None,
            author: FactAuthor::person(),
        });
        changed.await.expect("an answer").result.expect("a change");

        let update = json!({ "id": id, "content": "The release is cut on Fridays" });
        let first = approvals
            .decide(call(MEMORY_UPDATE_TOOL, update.clone()))
            .await;
        let ApprovalDecision::Deny { reason } = first else {
            panic!("the model has not read what it would overwrite");
        };
        assert!(reason.contains("cut on Mondays"), "{reason}");
        assert_eq!(asked(&person).await, 0);

        // Now it has, and the question shows what is there.
        let second = approvals.decide(call(MEMORY_UPDATE_TOOL, update)).await;
        assert_eq!(second, ApprovalDecision::Approve);
        assert_eq!(
            shown_to(&person).await["fact was"],
            "The release is cut on Mondays"
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn an_unattended_run_refuses_a_shell_command_but_still_reads_files() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open_unattended(&mut runtime, &[]).await;

        let refused = approvals
            .decide(call("bash", json!({"command": "rm -rf ."})))
            .await;
        let ApprovalDecision::Deny { reason } = refused else {
            panic!("an unapproved shell command must not run");
        };
        assert!(reason.contains("not approved"), "{reason}");

        let read = approvals
            .decide(call("read_file", json!({"path": "a.txt"})))
            .await;
        assert_eq!(read, ApprovalDecision::Approve);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_named_in_the_job_runs_without_asking() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open_unattended(&mut runtime, &["bash", "mcp__docs__*"]).await;

        for tool in ["bash", "mcp__docs__search"] {
            assert_eq!(
                approvals.decide(call(tool, json!({}))).await,
                ApprovalDecision::Approve,
                "{tool} was named by the operator"
            );
        }
        assert!(matches!(
            approvals.decide(call("write_file", json!({}))).await,
            ApprovalDecision::Deny { .. }
        ));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_named_deny_comes_before_a_tool_named_in_the_job() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Deny, &["bash"]).await;

        assert_eq!(
            approvals.decide(call("bash", json!({}))).await,
            ApprovalDecision::deny(refusal::by_mode("bash"))
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn asking_with_nobody_at_the_desk_refuses_instead_of_running() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        assert!(matches!(
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await,
            ApprovalDecision::Deny { .. }
        ));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_desk_that_never_opened_refuses() {
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Ask,
            preapproved: vec!["bash".to_string()],
        });
        assert!(matches!(
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await,
            ApprovalDecision::Deny { .. }
        ));
    }

    #[tokio::test]
    async fn yes_runs_one_call_and_the_next_one_asks_again() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;

        for _ in 0..2 {
            assert_eq!(
                approvals
                    .decide(call("bash", json!({"command": "ls"})))
                    .await,
                ApprovalDecision::Approve
            );
        }
        assert_eq!(asked(&person).await, 2);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn always_stops_asking_about_that_tool_only() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;

        for _ in 0..3 {
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await;
        }
        assert_eq!(asked(&person).await, 1);

        approvals
            .decide(call("write_file", json!({"path": "a"})))
            .await;
        assert_eq!(asked(&person).await, 2);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[test]
    fn what_was_allowed_at_another_desk_counts_unless_everything_is_refused() {
        let chat = ConversationId::new();
        let mut before = Desk::default();
        let allowed = Allowed {
            tools: BTreeSet::from(["bash".to_string()]),
            guard: Guard::EachChange,
        };
        before.set_mode(Some(ApprovalMode::Ask));
        before.allows_again(chat.clone(), allowed.clone());
        assert_eq!(before.allowed_in(&chat), allowed);
        assert_eq!(
            before.allowed_in(&ConversationId::new()),
            Allowed::default()
        );

        let mut refuses = Desk::default();
        refuses.set_mode(Some(ApprovalMode::Deny));
        refuses.allows_again(chat.clone(), allowed);
        let now = refuses.allowed_in(&chat);
        assert_eq!((now.tools.len(), now.guard), (0, Guard::EachChange));
    }

    #[tokio::test]
    async fn a_chat_that_goes_on_from_another_has_its_always() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        let [old, new] = [ConversationId::new(), ConversationId::new()];
        let calls = |tool: &str, conversation: &ConversationId| ToolInvocation {
            conversation: Some(conversation.clone()),
            ..call(tool, json!({"command": "ls"}))
        };
        approvals.decide(calls("bash", &old)).await;
        assert_eq!(asked(&person).await, 1);

        approvals.guard(&old, Guard::EachChange).await;
        approvals.goes_on_from(&old, &new).await;
        // The old one closes, and the new one stays held.
        approvals.guard(&old, Guard::Nothing).await;
        assert_eq!(approvals.held_to(&old).await, Guard::Nothing);
        assert_eq!(approvals.held_to(&new).await, Guard::EachChange);
        approvals.guard(&new, Guard::Nothing).await;
        approvals.decide(calls("bash", &new)).await;
        assert_eq!(asked(&person).await, 1);

        // From there on each has its own.
        approvals.decide(calls("write_file", &new)).await;
        approvals.decide(calls("write_file", &old)).await;
        assert_eq!(asked(&person).await, 3);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_asked_about_each_time_is_never_run_unasked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        // Approved in writing, and the person says "always".
        let approvals = open(&mut runtime, ApprovalMode::Ask, &["bash"]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        approvals.ask_each_time("bash").await;

        for _ in 0..3 {
            let decision = approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await;
            assert!(matches!(decision, ApprovalDecision::Approve));
        }
        assert_eq!(
            asked(&person).await,
            3,
            "each command was put to the person"
        );

        // Running everything unasked does not cover it either.
        approvals.set_mode(ApprovalMode::Auto).await;
        approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await;
        assert_eq!(asked(&person).await, 4);
        approvals
            .decide(call("write_file", json!({"path": "a"})))
            .await;
        assert_eq!(asked(&person).await, 4, "other tools follow the mode");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_asked_about_each_time_does_not_run_with_nobody_to_ask() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Auto, &["bash"]).await;
        approvals.ask_each_time("bash").await;

        let decision = approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await;
        assert!(matches!(decision, ApprovalDecision::Deny { .. }));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn no_tells_the_model_the_user_declined() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        let decision = approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await;
        assert_eq!(decision, ApprovalDecision::Declined { words: None });
        let reason = refusal::declined("bash");
        assert!(reason.contains("declined"), "{reason}");
        // A model that announced the change before the question is told
        // to take it back.
        assert!(
            reason.contains("did not run and changed nothing"),
            "{reason}"
        );
        assert!(reason.contains("say it was not"), "{reason}");
        // The no is for this call, and does not put the model off others.
        assert!(reason.contains("for this call only"), "{reason}");
        // Word for word the text that did best against a live model: the
        // order of its sentences decides whether the model asks again.
        assert_eq!(
            reason,
            "The user declined this one `bash` call, so it did not run and changed nothing. \
             Say that they declined it, not that you could not do it, and if you said it was \
             done, say it was not. Their no was for this call only: any other call may be made \
             as usual, and they are asked each time. Do not retry this one now. Answer them \
             and wait for their next message."
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[test]
    fn what_goes_with_a_no_is_trimmed_cleaned_and_cut_in_the_open() {
        let key = "sk-0123456789abcdef";
        let keys = Secrets::new([key]);
        assert_eq!(said(" \n ", &keys), None);
        assert_eq!(
            said("  use spaces\nnot tabs ", &keys).as_deref(),
            Some("use spaces\nnot tabs")
        );
        let cleaned = said(&format!("not with {key}, please"), &keys).expect("words");
        assert_eq!(cleaned, "not with [redacted], please");

        // The key straddles the cut, and no part of it is left.
        let long = format!("{}{key} end", "é".repeat(WORDS_MAX_CHARS - 5));
        let cut = said(&long, &keys).expect("words");
        assert!(!cut.contains("sk-"), "{cut}");
        assert!(
            cut.ends_with("[... cut here: 9 of 4009 characters are not passed on]"),
            "{cut}"
        );
    }

    #[tokio::test]
    async fn calls_made_side_by_side_are_each_answered() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;

        let decisions = futures::future::join_all(
            (0..4).map(|_| approvals.decide(call("bash", json!({"command": "ls"})))),
        )
        .await;
        assert!(decisions
            .iter()
            .all(|decision| *decision == ApprovalDecision::Approve));
        assert_eq!(asked(&person).await, 4);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_changed_mode_decides_the_calls_that_come_after_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        // A chat that started in auto still has a desk to tell.
        let approvals = open(&mut runtime, ApprovalMode::Auto, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        let bash = || call("bash", json!({"command": "ls"}));

        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 0, "auto asks nobody");

        assert!(approvals.set_mode(ApprovalMode::Ask).await);
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 1, "ask puts the call to the person");
        // They said "always", so the tool is not asked about again.
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 1);

        // Refusing everything takes that "always" back with it.
        assert!(approvals.set_mode(ApprovalMode::Deny).await);
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));
        assert!(approvals.set_mode(ApprovalMode::Ask).await);
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 2, "asked afresh");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_mode_cannot_be_changed_where_no_desk_is_open() {
        let approvals = Approvals::new(ApprovalRules::default());
        assert!(!approvals.set_mode(ApprovalMode::Auto).await);
        assert_eq!(approvals.mode().await, None);
    }

    #[tokio::test]
    async fn the_desk_says_the_mode_it_rules_by_after_a_change() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Ask,
            preapproved: Vec::new(),
        });
        approvals
            .open(
                &mut runtime,
                approvals.named_under(&crate::config::ActonAIConfig::default()),
                None,
                SecretSource::default(),
            )
            .await;
        assert_eq!(approvals.mode().await, Some(ApprovalMode::Ask));

        assert!(approvals.set_mode(ApprovalMode::Auto).await);
        assert_eq!(approvals.mode().await, Some(ApprovalMode::Auto));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The desk's own state, with someone to ask and three calls taken in.
    /// Returns the senders that keep each call alive.
    fn desk_with_three_calls(
        somebody: &ActorHandle,
        tools: [&str; 3],
    ) -> (Desk, Vec<watch::Sender<()>>, Vec<Effect>) {
        let mut desk = Desk {
            rules: ApprovalRules {
                mode: ApprovalMode::Ask,
                preapproved: Vec::new(),
            },
            everyone: Post {
                person: Some(somebody.clone()),
                ..Post::default()
            },
            ..Desk::default()
        };
        let mut held = Vec::new();
        let mut effects = Vec::new();
        for tool in tools {
            let (sender, leash) = watch::channel(());
            held.push(sender);
            effects.extend(desk.admit(
                call(tool, json!({})),
                false,
                leash,
                somebody.create_envelope(None),
            ));
        }
        (desk, held, effects)
    }

    fn questions(effects: &[Effect]) -> Vec<u64> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Ask(asking) => Some(asking.question.ticket),
                Effect::Decided(..) | Effect::Clean(_) | Effect::Held(_) => None,
            })
            .collect()
    }

    fn approvals_in(effects: &[Effect]) -> usize {
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Decided(_, ApprovalDecision::Approve, _)))
            .count()
    }

    #[tokio::test]
    async fn one_question_is_open_at_a_time() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, _held, taken) =
            desk_with_three_calls(&somebody, ["bash", "write_file", "bash"]);

        // Three calls came in; only the first is in front of the person.
        assert_eq!(questions(&taken), [1]);

        let next = desk.answered(Answered::new(1, Answer::Yes));
        assert_eq!(approvals_in(&next), 1);
        assert_eq!(questions(&next), [2]);

        // An answer for a question that is no longer open changes nothing.
        assert!(desk.answered(Answered::new(1, Answer::Yes)).is_empty());
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn words_being_cleaned_hold_up_no_question_and_are_answered_once() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let tools = ["bash", "write_file", "bash"];
        let (mut desk, _held, _taken) = desk_with_three_calls(&somebody, tools);

        let next = desk.answered(Answered::new(1, Answer::No).saying("use make"));
        assert!(matches!(&next[..], [Effect::Clean(_), Effect::Ask(_)]));
        assert_eq!(questions(&next), [2]);
        // Whatever else comes for it, it is answered, and the question in
        // front of the person stays.
        assert!(desk.answered(Answered::new(1, Answer::Always)).is_empty());
        assert!(desk.abandoned(1).is_empty());
        assert!(desk.remembered.is_empty());

        // There is nothing to clean in a no without words.
        let next = desk.answered(Answered::new(2, Answer::No).saying(" \n"));
        assert!(matches!(&next[..], [Effect::Decided(..), Effect::Ask(_)]));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn always_answers_the_calls_waiting_behind_it_for_the_same_tool() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, _held, _taken) =
            desk_with_three_calls(&somebody, ["bash", "bash", "write_file"]);

        let next = desk.answered(Answered::new(1, Answer::Always));
        // The call that was asked about and the bash call behind it.
        assert_eq!(approvals_in(&next), 2);
        // A different tool still gets its own question.
        assert_eq!(questions(&next), [3]);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn an_answer_that_crosses_with_a_stop_leaves_the_next_question_alone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let tools = ["bash", "write_file", "edit_file"];
        let (mut desk, _held, _taken) = desk_with_three_calls(&somebody, tools);

        // The stop came first. Nothing is announced for a call that nobody
        // answered.
        let next = desk.abandoned(1);
        assert_eq!((questions(&next), next.len()), (vec![2], 1));
        assert!(desk.answered(Answered::new(1, Answer::Always)).is_empty());
        assert!(desk.remembered.is_empty());

        // The answer came first.
        let next = desk.answered(Answered::new(2, Answer::Yes));
        assert_eq!((questions(&next), approvals_in(&next)), (vec![3], 1));
        assert!(desk.abandoned(2).is_empty());
        let last = desk.answered(Answered::new(3, Answer::Yes));
        assert_eq!(approvals_in(&last), 1);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Somebody who reads every question and answers none.
    #[acton_actor]
    struct Silent {
        read: Option<runtime::mpsc::Sender<(u64, String)>>,
    }

    #[tokio::test]
    async fn a_question_whose_turn_was_stopped_makes_way_for_the_one_behind_it() {
        const SOON: std::time::Duration = std::time::Duration::from_secs(10);
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let (read, mut reads) = runtime::mpsc::channel(8);
        let mut silent = runtime.new_actor::<Silent>();
        silent.model.read = Some(read);
        silent.act_on::<Question>(|actor, ctx| {
            let Question {
                ticket, invocation, ..
            } = ctx.message().clone();
            let read = actor.model.read.clone().expect("somebody reads");
            Reply::pending(async move {
                let _ = read.send((ticket, invocation.tool_name)).await;
            })
        });
        let silent = silent.start().await;
        let own = ConversationId::new();
        let (_here, leash) = watch::channel(());
        approvals.staff(&silent).await;
        approvals.staff_conversation(&own, &silent, leash).await;

        // The runtime's staff, and a conversation's own.
        for conversation in [None, Some(own)] {
            let ask = |tool: &str| {
                let approvals = approvals.clone();
                let invocation = ToolInvocation {
                    conversation: conversation.clone(),
                    ..call(tool, json!({}))
                };
                Box::pin(async move { approvals.decide(invocation).await })
            };
            let mut first = ask("bash");
            let stopped = tokio::select! {
                _ = &mut first => panic!("nobody answered"),
                read = reads.recv() => read.expect("it is asked").0,
            };
            // The one behind it, as an agent it delegates to would ask.
            let mut second = ask("write_file");
            assert!(futures::poll!(&mut second).is_pending());
            drop(first);
            let (ticket, tool) = tokio::select! {
                _ = &mut second => panic!("nobody answered"),
                read = tokio::time::timeout(SOON, reads.recv()) => {
                    read.expect("it comes up").expect("it is asked")
                }
            };
            assert_ne!(ticket, stopped);
            assert_eq!(tool, "write_file");
            drop(second);
        }

        // An open question does not hold up the stop.
        let mut last = Box::pin(approvals.decide(call("bash", json!({}))));
        tokio::select! {
            _ = &mut last => panic!("nobody answered"),
            read = reads.recv() => assert!(read.is_some()),
        }
        let stopped = tokio::time::timeout(SOON, approvals.desk.get().expect("open").stop());
        let (stopped, last) = tokio::join!(stopped, last);
        stopped.expect("in time").expect("it stops");
        assert!(matches!(last, ApprovalDecision::Deny { .. }));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_call_abandoned_while_it_waited_is_never_asked_about() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, mut held, _taken) =
            desk_with_three_calls(&somebody, ["bash", "write_file", "edit_file"]);

        // The turn behind the second call was cancelled.
        drop(held.remove(1));

        let next = desk.answered(Answered::new(1, Answer::Yes));
        assert_eq!(questions(&next), [3]);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    fn call_in(conversation: &ConversationId, tool: &str) -> ToolInvocation {
        ToolInvocation {
            conversation: Some(conversation.clone()),
            ..call(tool, json!({}))
        }
    }

    /// The tools a person is asked about while a plan comes first, and not
    /// otherwise, are the ones whose effects nobody here can know.
    #[tokio::test]
    async fn a_plan_comes_before_every_change_in_its_conversation_alone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Auto, &["mcp__tickets"]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        let (here, elsewhere) = (ConversationId::new(), ConversationId::new());
        assert!(approvals.guard(&here, Guard::PlanFirst).await);

        let mut agents = call_in(&here, "edit_file");
        agents.agent = Some("helper".to_string());
        agents.begun_by = Some(TurnId::new());
        let mut proposed = call_in(&here, crate::approval::SETTINGS_TOOL);
        proposed.arguments = json!({ "propose": { "key": "effort" } });
        for refused in [
            call_in(&here, "write_file"),
            agents,
            call_in(&here, crate::memory::MEMORY_SAVE_TOOL),
            call_in(&here, MEMORY_UPDATE_TOOL),
            call_in(&here, MEMORY_FORGET_TOOL),
            proposed,
        ] {
            let tool = refused.tool_name.clone();
            let ApprovalDecision::Deny { reason } = approvals.decide(refused).await else {
                panic!("`{tool}` ran before there was a plan");
            };
            assert_eq!(reason, refusal::plan_first(&tool));
            assert!(refusal::is_whole_message(&reason) && !refusal::is_declined(&reason));
        }
        for unasked in ["read_file", crate::approval::SETTINGS_TOOL, WEB_FETCH_TOOL] {
            let decision = approvals.decide(call_in(&here, unasked)).await;
            assert_eq!(decision, ApprovalDecision::Approve, "{unasked}");
        }
        for tool in ["write_file", "bash", "mcp__tickets"] {
            let decision = approvals.decide(call_in(&elsewhere, tool)).await;
            assert_eq!(decision, ApprovalDecision::Approve, "{tool}");
        }
        assert_eq!(asked(&person).await, 0);

        // Neither `auto`, nor a name in writing, nor an "always" counts.
        for (tool, times) in [("bash", 1), ("bash", 2), ("mcp__tickets", 3)] {
            let decision = approvals.decide(call_in(&here, tool)).await;
            assert_eq!(decision, ApprovalDecision::Approve, "{tool}");
            assert_eq!(asked(&person).await, times);
        }

        assert!(approvals.guard(&here, Guard::Nothing).await);
        for tool in ["write_file", "bash"] {
            let decision = approvals.decide(call_in(&here, tool)).await;
            assert_eq!(decision, ApprovalDecision::Approve, "{tool}");
        }
        assert_eq!(asked(&person).await, 3);
    }

    #[tokio::test]
    async fn an_always_from_before_the_plan_counts_again_after_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        let here = ConversationId::new();
        for (tool, guard, times) in [
            ("bash", Guard::Nothing, 1),
            ("bash", Guard::PlanFirst, 2),
            // An "always" given under a guard is a yes to the one call.
            ("mcp__tickets", Guard::PlanFirst, 3),
            ("write_file", Guard::EachChange, 4),
            ("write_file", Guard::EachChange, 5),
            ("bash", Guard::EachChange, 6),
            ("bash", Guard::Nothing, 6),
            ("mcp__tickets", Guard::Nothing, 7),
        ] {
            approvals.guard(&here, guard).await;
            let decision = approvals.decide(call_in(&here, tool)).await;
            assert_eq!(decision, ApprovalDecision::Approve, "{tool}");
            assert_eq!(asked(&person).await, times, "{tool} under {guard:?}");
        }
    }

    #[tokio::test]
    async fn a_plan_first_loosens_nothing_and_needs_a_desk() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let here = ConversationId::new();
        let closed = Approvals::as_configured();
        assert!(!closed.guard(&here, Guard::PlanFirst).await);

        let approvals = open(&mut runtime, ApprovalMode::Deny, &["bash"]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;
        approvals.guard(&here, Guard::PlanFirst).await;
        for tool in ["bash", "write_file"] {
            assert_eq!(
                approvals.decide(call_in(&here, tool)).await,
                ApprovalDecision::deny(refusal::by_mode(tool))
            );
        }
        assert_eq!(asked(&person).await, 0);

        // Nobody is there to be asked about the shell.
        let approvals = open(&mut runtime, ApprovalMode::Auto, &[]).await;
        approvals.guard(&here, Guard::PlanFirst).await;
        let decision = approvals.decide(call_in(&here, "bash")).await;
        assert!(matches!(decision, ApprovalDecision::Deny { .. }));
    }

    /// Whatever the mode, a plan is read by the person it is for, and their
    /// yes is what ends the guard.
    #[tokio::test]
    async fn a_yes_to_the_plan_ends_the_guard_and_a_no_does_not() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let here = ConversationId::new();
        for (answer, mode, guard, then) in [
            (Answer::Yes, ApprovalMode::Auto, Guard::PlanFirst, true),
            (Answer::Always, ApprovalMode::Deny, Guard::PlanFirst, false),
            (Answer::No, ApprovalMode::Auto, Guard::PlanFirst, false),
        ] {
            let approvals = open(&mut runtime, mode, &[]).await;
            let person = person(&mut runtime, answer).await;
            approvals.staff(&person).await;
            // Nobody asked for one, so nobody has to read it.
            let empty = || call_in(&here, PRESENT_PLAN_TOOL);
            let plan = || ToolInvocation {
                arguments: json!({ "plan": "1. Do it." }),
                ..empty()
            };
            assert_eq!(approvals.decide(plan()).await, ApprovalDecision::Approve);
            assert_eq!(asked(&person).await, 0);

            approvals.guard(&here, guard).await;
            // There is nothing to read, so nothing to agree to.
            assert_eq!(approvals.decide(empty()).await, ApprovalDecision::Approve);
            assert_eq!(asked(&person).await, 0);
            let agreed = approvals.decide(plan()).await == ApprovalDecision::Approve;
            assert_eq!(agreed, answer != Answer::No);
            assert_eq!(asked(&person).await, 1);
            let write = approvals.decide(call_in(&here, "write_file")).await;
            assert_eq!(
                write == ApprovalDecision::Approve,
                then,
                "{mode}: {write:?}"
            );
            assert_eq!(asked(&person).await, 1);
        }
    }
}
