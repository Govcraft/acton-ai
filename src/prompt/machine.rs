//! The state machine behind one turn.
//!
//! [`TurnMachine`] decides; it never acts. [`TurnMachine::step`] takes what
//! just happened and returns what to do next: [`Notice`]s to publish and one
//! [`Command`] whose outcome comes back as the next [`Event`]. No method here
//! awaits, reads a clock, or talks to an actor, so every path through a turn
//! can be tested as a list of events and the steps they produce.
//!
//! ```text
//! Ready ─┬─> Compacting ──> Admitting ──> AwaitingModel <──> BackingOff
//!        │        ^             ^               │
//!        │        │             └─ next provider┤
//!        │        │                             v
//!        └────────┴──────────── RunningTools <──┴──> Finished
//! ```
//!
//! Several calls can be running in `RunningTools`: see [`ToolRound`].
//!
//! A turn that can be added to also passes through `Asking` between closing
//! a round and starting the next: see [`TurnMachine::pause`].
//!
//! `Saving` sits between any two of these when the turn is checkpointed: the
//! next transition waits until the record of this one is stored.
//!
//! Two things end a turn that the model did not end itself. `max_rounds`
//! bounds how long it may work. [`Progress`] stops it sooner when the rounds
//! have stopped changing anything: see [`TurnMachine::close_round`].

use super::images::{self, ImagesLeftOut, RefusedImages, RequestRefused, Served};
use super::kept::Kept;
use super::progress::{repeat_note, Progress, Verdict};
use super::{
    is_cut_off_call, tool_call_correction, RoundResult, ToolOutcome, EMPTY_ANSWER_NUDGE,
    MAX_CORRECTION_ROUNDS, MAX_CUT_OFF_ROUNDS, MAX_EMPTY_ANSWERS, MAX_STREAM_RETRIES,
    STREAM_RETRY_BACKOFF, STRUCTURED_OUTPUT_NUDGE,
};
use crate::checkpoint::{
    resolve_pending_call, FinalAnswer, PendingCallAction, PendingCallState, PendingRound,
    PendingToolCall, RoundProgress,
};
use crate::conversation::{AddedMessage, Addition};
use crate::error::{ActonAIError, ProviderAttempt, ProviderFault};
use crate::extract::{repairs_exhausted_error, AnswerSpec, Capture, MAX_VALIDATION_REPAIRS};
use crate::llm::StoodIn;
use crate::memory::{is_request, CompactionRecord, ContextWindow};
use crate::messages::{
    ContentPart, Image, Message, MessageRole, StopReason, ToolCall, ToolChoice, Usage,
};
use crate::record::AnsweredBy;
use crate::remedy::Remedy;
use crate::stream::{CollectedResponse, ExecutedToolCall};
use crate::tools::builtins::{
    inject_context_state, mark_unchanged_plan, sent_before, EDIT_FILE_TOOL,
    GET_CONTEXT_REMAINING_TOOL, WRITE_FILE_TOOL,
};
use crate::tools::plan::{plan_from_tool_result, Plan, UPDATE_PLAN_TOOL};
use crate::types::CorrelationId;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Duration;

/// How many tool calls of one round may run at the same time.
///
/// A model can ask for dozens at once, and each may hold a file, a socket or
/// a subprocess.
const MAX_PARALLEL_CALLS: usize = 8;

/// What stays fixed for the whole turn.
#[derive(Debug)]
pub(super) struct TurnConfig {
    /// The providers to try each round, in order. The first is the one the
    /// caller chose; the rest are its failover chain.
    pub(super) providers: Vec<String>,
    /// How many rounds the turn may take.
    pub(super) max_rounds: usize,
    /// How many rounds in a row may repeat earlier ones, calls and results
    /// alike, before the turn is stopped. Zero never stops it.
    pub(super) max_repeated_rounds: usize,
    /// The answer to extract, when the caller asked for one.
    pub(super) structured: Option<AnswerSpec>,
    /// Whether the model has tools besides the one that records an answer.
    pub(super) has_caller_tools: bool,
    /// The tools that are safe to run again after an interrupted attempt.
    pub(super) idempotent_tools: HashSet<String>,
    /// The tools whose calls may overlap with each other.
    pub(super) parallel_tools: HashSet<String>,
    /// The bound every request has to fit: the window of the provider the
    /// caller chose.
    pub(super) window: Option<ContextWindow>,
    /// The windows of the failover chain, in the order of `providers` after
    /// the first. `None` for a provider with no window of its own.
    pub(super) failover_windows: Vec<Option<ContextWindow>>,
    /// Whether to offer the history for compaction before each round.
    pub(super) compacts: bool,
    /// Whether to store progress as the turn advances.
    pub(super) checkpointed: bool,
    /// Whether to say what the turn's tool work leaves for a history, as
    /// [`Notice::Kept`].
    pub(super) keeps_rounds: bool,
    /// Whether there is anyone to ask, between two rounds, what the person
    /// has said meanwhile.
    pub(super) can_be_added_to: bool,
    /// The model each provider is configured with, in the order of
    /// `providers`.
    pub(super) models: Vec<String>,
    /// The images known to be refused, for a turn that goes on without
    /// such. `None` for one that fails instead.
    pub(super) refused_images: Option<RefusedImages>,
}

/// A request that was refused and is sent once more without its images.
#[derive(Debug)]
struct WithoutImages {
    /// The images it was refused with.
    images: Vec<Image>,
    /// Whether the refusal said that the model takes none.
    takes_none: bool,
    /// Why it was refused, for the caller, should this be refused too.
    failure_reason: Option<String>,
    /// What a person can do about that.
    remedy: Option<Remedy>,
}

/// Where the turn starts: a fresh prompt, or an earlier attempt's progress.
#[derive(Debug, Default)]
pub(super) struct TurnSeed {
    pub(super) messages: Vec<Message>,
    pub(super) rounds_completed: usize,
    pub(super) tool_calls: Vec<ExecutedToolCall>,
    pub(super) token_count: usize,
    pub(super) usage: Usage,
    /// Failed attempts already recorded against the checkpoint.
    pub(super) resume_attempts: u32,
    /// The round the earlier attempt died in, to settle before dispatching.
    pub(super) interrupted: Option<ToolRound>,
}

/// One round of tool calls and how far it has got.
///
/// Calls start in the order the model made them. Neighbouring calls overlap
/// when their tools all allow it; any other call has the round to itself, so
/// it sees the effects of everything before it and none of what comes after.
///
/// A call starts only once the one before it is past its gate. The caps of the
/// tool policy count the calls let through so far, and a person approving
/// calls is asked about one at a time.
#[derive(Debug)]
pub(super) struct ToolRound {
    /// The provider round that asked for these calls.
    correlation_id: CorrelationId,
    /// The calls, each with its own progress.
    ledger: PendingRound,
    /// The first call not yet started or settled.
    next: usize,
    /// The calls being run, by position.
    running: Vec<usize>,
    /// The running call that is still at its gate.
    deciding: Option<usize>,
    /// What this attempt learned about each call. Kept by position, so the
    /// caller reads them in the order the model asked and not the order in
    /// which they happened to finish.
    executed: BTreeMap<usize, ExecutedToolCall>,
    /// Reasoning the provider returned with the calls, to go back with
    /// them on the next request. It lives as long as this attempt: a turn
    /// resumed after a crash sends the calls without it. What a provider
    /// wants for the whole chat also goes with the round into the history.
    reasoning: Option<acton_llm::ReasoningState>,
}

impl ToolRound {
    fn requested(
        correlation_id: CorrelationId,
        text: String,
        calls: Vec<ToolCall>,
        reasoning: Option<acton_llm::ReasoningState>,
    ) -> Self {
        let ledger = PendingRound {
            assistant_text: text,
            calls: calls
                .into_iter()
                .map(|call| PendingToolCall {
                    call,
                    state: PendingCallState::Pending,
                })
                .collect(),
        };
        Self {
            reasoning,
            ..Self::interrupted(correlation_id, ledger)
        }
    }

    /// A round an earlier attempt left unfinished.
    pub(super) fn interrupted(correlation_id: CorrelationId, ledger: PendingRound) -> Self {
        Self {
            correlation_id,
            ledger,
            next: 0,
            running: Vec::new(),
            deciding: None,
            executed: BTreeMap::new(),
            reasoning: None,
        }
    }

    /// Whether the next call may start beside those already running.
    fn has_room_for_next(&self, parallel_tools: &HashSet<String>) -> bool {
        if self.running.is_empty() {
            return true;
        }
        self.deciding.is_none()
            && self.running.len() < MAX_PARALLEL_CALLS
            && self
                .running
                .iter()
                .chain([&self.next])
                .filter_map(|position| self.ledger.calls.get(*position))
                .all(|entry| parallel_tools.contains(&entry.call.name))
    }

    fn start_next(&mut self) -> usize {
        let position = self.next;
        if let Some(entry) = self.ledger.calls.get_mut(position) {
            entry.state = PendingCallState::Started;
        }
        self.running.push(position);
        self.deciding = Some(position);
        self.next += 1;
        position
    }

    /// The call at `position` was let through, or is over.
    fn decided(&mut self, position: usize) {
        self.deciding.take_if(|deciding| *deciding == position);
    }

    fn settle(&mut self, position: usize, result: String, executed: ExecutedToolCall) {
        self.decided(position);
        self.running.retain(|running| *running != position);
        if let Some(entry) = self.ledger.calls.get_mut(position) {
            entry.state = PendingCallState::Completed { result };
        }
        self.executed.insert(position, executed);
    }
}

/// What just happened.
#[derive(Debug)]
pub(super) enum Event {
    /// The turn may begin.
    Started,
    /// [`Command::Compact`] finished, whether or not it changed anything.
    Compacted(CompactionPass),
    /// The provider may take the round.
    Admitted,
    /// The provider did not take the round, or the request never reached it.
    Unserved(Unserved),
    /// The provider's stream ended, successfully or not.
    RoundEnded {
        correlation_id: CorrelationId,
        result: Box<RoundResult>,
    },
    /// The delay before a retry has passed.
    BackoffElapsed,
    /// A tool call got past its gate and is about to run.
    ToolAdmitted { position: usize },
    /// A tool call was run or refused.
    ToolFinished {
        position: usize,
        outcome: ToolOutcome,
        executed: ExecutedToolCall,
    },
    /// What the person has said meanwhile, often nothing.
    Heard(Vec<Addition>),
    /// Progress is stored.
    Saved,
    /// Progress could not be stored.
    SaveFailed(ActonAIError),
}

/// Why a provider did not serve a round.
#[derive(Debug)]
pub(super) enum Unserved {
    /// It cannot be used now: its circuit is open, or its rounds keep failing.
    Unavailable {
        reason: String,
        /// What a person can do about it, where that is known.
        remedy: Option<Remedy>,
        /// What its failure was, where that decides what to do next.
        fault: Option<ProviderFault>,
    },
    /// The budget refused, or the request could not be sent.
    Rejected(ActonAIError),
}

/// What an attempt at compaction cost and produced.
#[derive(Debug, Default)]
pub(super) struct CompactionPass {
    /// Whether a summary was requested. It is a paid round like any other.
    pub(super) dispatched: bool,
    pub(super) usage: Usage,
    /// Whether the summary may have used more than that.
    pub(super) unreported: bool,
    pub(super) token_count: usize,
    /// The shorter history, when the summary was usable.
    pub(super) compacted: Option<(Vec<Message>, CompactionRecord)>,
}

/// Something to announce. Nothing waits on the outcome.
#[derive(Debug)]
pub(super) enum Notice {
    /// The history was replaced by a shorter one.
    Compacted(crate::memory::CompactionOutcome),
    /// The size of the history as a round begins, and the room it has.
    Measured {
        history_tokens: usize,
        history_room: usize,
    },
    /// The history did not fit the window and its oldest messages were
    /// left out.
    Trimmed {
        tokens_before: usize,
        tokens_available: usize,
        messages_before: usize,
        messages_after: usize,
        /// The tool work that went: nothing in the request stands for a
        /// round dropped whole, so only the fit can say.
        given_up: crate::memory::ToolWorkGivenUp,
    },
    /// One provider did not serve; the next is being tried.
    FailedOver { from: String, to: String },
    /// The model published a plan.
    PlanUpdated {
        correlation_id: CorrelationId,
        tool_call_id: String,
        plan: Plan,
    },
    /// A call was deliberately not run again, because an earlier attempt may
    /// already have completed it.
    LeftUncertain {
        correlation_id: CorrelationId,
        call: ToolCall,
        feedback: String,
    },
    /// Something the turn's tool work leaves for a history. Only from a
    /// turn that was asked to keep its rounds.
    Kept(Kept),
    /// What the person said is in the turn now.
    TookIn(Vec<AddedMessage>),
    /// The turn is repeating itself, and the model was told so.
    Repeating {
        /// Rounds in a row that repeated an earlier one.
        repeats: usize,
        /// How many more may repeat before the turn is stopped.
        left: usize,
    },
}

/// Work whose outcome the machine waits for.
#[derive(Debug)]
pub(super) enum Command {
    /// Shorten this history if the policy calls for it, keeping `request`
    /// word for word.
    Compact {
        messages: Vec<Message>,
        request: Option<Message>,
    },
    /// Ask whether a provider may take the round.
    Admit { candidate: usize },
    /// Send the round to a provider.
    Dispatch {
        candidate: usize,
        /// Which request of the turn this is, counting from one.
        dispatch: usize,
        messages: Vec<Message>,
        tool_choice: Option<ToolChoice>,
        /// The most the reply may take beside this prompt, where the
        /// provider's window is known.
        reply_limit: Option<usize>,
        /// How many images the request goes without.
        images_left_out: usize,
    },
    /// Let this much time pass.
    BackOff(Duration),
    /// Gate a tool call and run it if admitted.
    ///
    /// Reported on twice when the call is admitted: [`Event::ToolAdmitted`]
    /// may call for another command while the tool is still running.
    RunTool {
        /// Where the call stands in its round, to report it by.
        position: usize,
        correlation_id: CorrelationId,
        call: ToolCall,
        /// How often the turn has made this very call before, for the two
        /// built-in tools that answer a repeat differently. It is handed to
        /// the tool as it runs and to nothing else.
        sent_before: Option<usize>,
    },
    /// Ask what the person has said since the turn began.
    AskForMessages,
    /// Store progress, so an interrupted turn resumes from here.
    SaveProgress(Box<RoundProgress>),
    /// Store the finished turn.
    SaveAnswer(Box<RoundProgress>, Box<FinalAnswer>),
}

/// How a turn ended.
#[derive(Debug)]
pub(super) struct Completion {
    pub(super) response: CollectedResponse,
    /// The validated answer or proposal, when one was being extracted.
    pub(super) structured_output: Option<serde_json::Value>,
}

/// What to do after an event: publish the notices in order, then act.
#[derive(Debug)]
pub(super) struct Step {
    pub(super) notices: Vec<Notice>,
    pub(super) next: Next,
}

/// The action that follows a step's notices.
#[derive(Debug)]
pub(super) enum Next {
    /// Do this and report back.
    Perform(Command),
    /// Nothing until one of the running tool calls reports.
    Wait,
    /// The turn is over.
    Finish(Result<Box<Completion>, ActonAIError>),
}

impl Step {
    fn perform(command: Command) -> Self {
        Self {
            notices: Vec::new(),
            next: Next::Perform(command),
        }
    }

    fn fail(error: ActonAIError) -> Self {
        Self {
            notices: Vec::new(),
            next: Next::Finish(Err(error)),
        }
    }

    /// Publishes `earlier` before anything this step already announces.
    fn after(mut self, mut earlier: Vec<Notice>) -> Self {
        earlier.append(&mut self.notices);
        self.notices = earlier;
        self
    }
}

/// One round's walk along the provider chain.
#[derive(Debug, Default)]
struct Walk {
    /// The provider being tried.
    candidate: usize,
    /// Why each earlier provider did not serve.
    failures: Vec<ProviderAttempt>,
    /// Retries spent on this provider after transient failures.
    retries: u32,
    /// Retries spent on this provider correcting the model's tool calls.
    corrections: u32,
    /// Replies of this provider that ended in the middle of a tool call.
    cut_off: u32,
    /// What this provider's round failed with before it was dispatched again,
    /// and what a person can do about it.
    failed: Option<(String, Option<Remedy>)>,
    /// What to say of each earlier provider once another one has answered.
    /// Who that is stays open until then.
    passed_over: Vec<StoodIn>,
}

/// What to do once progress is stored.
#[derive(Debug)]
enum AfterSave {
    /// Start the round's next call, wait for those running, or close the round.
    NextCall(ToolRound),
    /// Run the call at this position, just marked as started.
    RunCall(ToolRound, usize),
    /// A round is over: hear what the person has said, then go on.
    Pause,
    /// The person's words are stored: say so, then go on.
    TookIn(Vec<AddedMessage>),
    Finish(Box<Completion>),
}

/// Where the turn is.
#[derive(Debug)]
enum Phase {
    Ready(Option<ToolRound>),
    Compacting,
    Admitting(Walk),
    AwaitingModel(Walk),
    BackingOff(Walk),
    RunningTools(ToolRound),
    Asking,
    Saving(AfterSave),
    Finished,
}

impl Phase {
    const fn name(&self) -> &'static str {
        match self {
            Self::Ready(_) => "ready",
            Self::Compacting => "compacting",
            Self::Admitting(_) => "admitting",
            Self::AwaitingModel(_) => "awaiting_model",
            Self::BackingOff(_) => "backing_off",
            Self::RunningTools(_) => "running_tools",
            Self::Asking => "asking",
            Self::Saving(_) => "saving",
            Self::Finished => "finished",
        }
    }
}

/// The one owner of a running turn's state.
#[derive(Debug)]
pub(super) struct TurnMachine {
    config: TurnConfig,
    phase: Phase,
    messages: Vec<Message>,
    /// What the user asked, which trimming the history must not lose. The
    /// loop adds user messages of its own, so the newest is not always it.
    request: Option<Message>,
    /// What the user said while the turn ran, which trimming must not lose
    /// either.
    added: Vec<Message>,
    /// Rounds begun, which is what `max_rounds` bounds.
    rounds: usize,
    /// Requests sent, retries and summaries included.
    dispatches: usize,
    /// Whether any of them reached a provider. One that is left alone after
    /// too many failures refuses a request itself.
    sent: bool,
    executed: Vec<ExecutedToolCall>,
    token_count: usize,
    usage: Usage,
    /// How many requests used more than that, as far as anybody can tell.
    unreported: usize,
    resume_attempts: u32,
    plan: Option<Plan>,
    compactions: Vec<CompactionRecord>,
    /// Whether the next round must record an answer rather than keep working.
    force_structured: bool,
    /// Whether the model was already asked once to record its answer.
    nudged: bool,
    /// Answers rejected by validation so far.
    repairs: usize,
    /// The providers, by their place in the chain, whose model refused a
    /// message from the user right after tool results.
    wants_roles_in_turn: BTreeSet<usize>,
    /// The providers that are being sent a refused request without its
    /// images, until one is answered.
    without_images: BTreeMap<usize, WithoutImages>,
    /// The providers that refused it without them as well. They are not
    /// asked that way again in this turn.
    refused_anyway: BTreeSet<usize>,
    /// What this turn learned: the models that refused images during it.
    refused_now: BTreeSet<Served>,
    /// The images the last answer was given without.
    images_left_out: Option<ImagesLeftOut>,
    /// Who answered so far.
    answered_by: Vec<AnsweredBy>,
    /// Who did in the place of another one.
    stood_in: Vec<StoodIn>,
    /// Whether the rounds are still changing anything.
    progress: Progress,
    /// Replies in a row that said nothing and asked for nothing.
    empty_answers: u32,
}

impl TurnMachine {
    pub(super) fn new(config: TurnConfig, seed: TurnSeed) -> Self {
        // With no tools to work through there is nothing to do but answer.
        let force_structured = config.structured.is_some() && !config.has_caller_tools;
        Self {
            progress: Progress::new(config.max_repeated_rounds),
            empty_answers: 0,
            config,
            phase: Phase::Ready(seed.interrupted),
            request: seed
                .messages
                .iter()
                .rfind(|message| message.role == MessageRole::User)
                .cloned(),
            messages: seed.messages,
            added: Vec::new(),
            rounds: seed.rounds_completed,
            dispatches: 0,
            sent: seed.rounds_completed > 0,
            executed: seed.tool_calls,
            token_count: seed.token_count,
            usage: seed.usage,
            unreported: 0,
            resume_attempts: seed.resume_attempts,
            plan: None,
            compactions: Vec::new(),
            force_structured,
            nudged: false,
            repairs: 0,
            wants_roles_in_turn: BTreeSet::new(),
            without_images: BTreeMap::new(),
            refused_anyway: BTreeSet::new(),
            refused_now: BTreeSet::new(),
            images_left_out: None,
            answered_by: Vec::new(),
            stood_in: Vec::new(),
        }
    }

    /// Requests sent so far.
    pub(super) const fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Everything spent so far, including on failed rounds.
    pub(super) const fn usage(&self) -> Usage {
        self.usage
    }

    /// Advances the turn past `event`.
    pub(super) fn step(&mut self, event: Event) -> Step {
        match (std::mem::replace(&mut self.phase, Phase::Finished), event) {
            (Phase::Ready(None), Event::Started) => self.begin_round(),
            (Phase::Ready(Some(round)), Event::Started) => {
                // The attempt that asked for this round is gone, and with
                // it what it had said of the round.
                let asked = self.kept_asking(&round);
                self.next_call(round).after(asked)
            }
            (Phase::Compacting, Event::Compacted(pass)) => self.compacted(pass),
            (Phase::Admitting(walk), Event::Admitted) => self.dispatch(walk),
            (Phase::Admitting(walk) | Phase::AwaitingModel(walk), Event::Unserved(why)) => {
                self.unserved(walk, why)
            }
            (
                Phase::AwaitingModel(walk),
                Event::RoundEnded {
                    correlation_id,
                    result,
                },
            ) => self.round_ended(walk, correlation_id, *result),
            (Phase::BackingOff(walk), Event::BackoffElapsed) => self.dispatch(walk),
            (Phase::RunningTools(mut round), Event::ToolAdmitted { position }) => {
                round.decided(position);
                self.next_call(round)
            }
            (
                Phase::RunningTools(round),
                Event::ToolFinished {
                    position,
                    outcome,
                    executed,
                },
            ) => self.tool_finished(round, position, &outcome, executed),
            (Phase::Asking, Event::Heard(additions)) => self.take_in(additions),
            (Phase::Saving(next), Event::Saved) => self.resume(next),
            (Phase::Saving(_), Event::SaveFailed(error)) => Step::fail(error),
            (phase, _) => Step::fail(ActonAIError::prompt_failed(format!(
                "the turn received an event it cannot accept while {}",
                phase.name(),
            ))),
        }
    }

    fn begin_round(&mut self) -> Step {
        let Some(round) = acton_ai_core::next_round(self.rounds, self.config.max_rounds) else {
            return Step::fail(ActonAIError::tool_rounds_exceeded(self.config.max_rounds));
        };
        self.rounds = round;
        // Before a provider is chosen: every provider in the chain gets the
        // same history, and failing over must not decide whether it shrank.
        if self.config.compacts {
            self.phase = Phase::Compacting;
            return Step::perform(Command::Compact {
                messages: self.messages.clone(),
                request: self.request.clone(),
            });
        }
        self.walk_providers()
    }

    fn compacted(&mut self, pass: CompactionPass) -> Step {
        self.dispatches += usize::from(pass.dispatched);
        self.sent |= pass.compacted.is_some() || pass.usage != Usage::default();
        self.token_count += pass.token_count;
        self.usage += pass.usage;
        self.unreported += usize::from(pass.unreported);

        let mut notices = Vec::new();
        if let Some((messages, record)) = pass.compacted {
            self.messages = messages;
            self.put_back_what_was_added();
            notices.push(Notice::Compacted(record.outcome));
            notices.extend(self.kept(|| Kept::Summarized));
            self.compactions.push(record);
        }
        self.walk_providers().after(notices)
    }

    fn walk_providers(&mut self) -> Step {
        let measured = self.measure();
        let trimmed = self.fit_history();
        self.admit(Walk::default())
            .after(measured.into_iter().chain(trimmed).collect())
    }

    /// The history's size and its room, with the system messages taken out
    /// of both: they are sent whatever the conversation holds.
    fn measure(&self) -> Option<Notice> {
        let window = self.config.window.as_ref()?;
        let instructions: usize = self
            .messages
            .iter()
            .filter(|message| message.role == MessageRole::System)
            .map(|message| window.estimate_tokens(message))
            .sum();
        Some(Notice::Measured {
            history_tokens: window
                .estimate_total_tokens(&self.messages)
                .saturating_sub(instructions),
            history_room: window.available_tokens().saturating_sub(instructions),
        })
    }

    /// Truncates a history that would not fit the request.
    ///
    /// Compaction is best effort and often not configured. Without this hard
    /// bound, one oversized tool result costs the whole turn when the
    /// provider rejects the prompt.
    fn fit_history(&mut self) -> Option<Notice> {
        let window = self.config.window.as_ref()?;
        let estimated = window.estimate_total_tokens(&self.messages);
        if estimated <= window.available_tokens() {
            return None;
        }
        let (fitted, given_up) = window
            .less(self.added_tokens(window))
            .fit_turn_reporting(&self.messages, self.request.as_ref());
        let notice = Notice::Trimmed {
            tokens_before: estimated,
            tokens_available: window.available_tokens(),
            messages_before: self.messages.len(),
            messages_after: fitted.len(),
            given_up,
        };
        tracing::warn!(
            estimated_tokens = estimated,
            available_tokens = window.available_tokens(),
            messages_before = self.messages.len(),
            messages_after = fitted.len(),
            "history exceeded the context window; truncated to fit"
        );
        self.messages = fitted;
        self.put_back_what_was_added();
        Some(notice)
    }

    /// The history as the provider at `candidate` can take it.
    ///
    /// A failover target with a smaller window than the caller's provider
    /// gets a fitted copy. The turn's own history is left as it is: failing
    /// over must not decide what the turn remembers.
    fn messages_for(&self, candidate: usize) -> Vec<Message> {
        match self.window_of(candidate) {
            Some(window)
                if candidate > 0
                    && window.estimate_total_tokens(&self.messages) > window.available_tokens() =>
            {
                let mut fitted = window
                    .less(self.added_tokens(window))
                    .fit_turn(&self.messages, self.request.as_ref());
                put_back(&mut fitted, self.request.as_ref(), &self.added);
                fitted
            }
            _ => self.messages.clone(),
        }
    }

    /// What the user said while the turn ran, in tokens of `window`.
    fn added_tokens(&self, window: &ContextWindow) -> usize {
        window.estimate_total_tokens(&self.added)
    }

    /// Puts what the user said while the turn ran back into a history that
    /// was made shorter and lost it.
    fn put_back_what_was_added(&mut self) {
        if let Some(at) = put_back(&mut self.messages, self.request.as_ref(), &self.added) {
            // They are one message now, which is what must not be lost.
            self.request = self.messages.get(at).cloned();
        }
    }

    /// The window of the provider at `candidate`: the caller's own first,
    /// then the failover chain's.
    fn window_of(&self, candidate: usize) -> Option<&ContextWindow> {
        match candidate.checked_sub(1) {
            None => self.config.window.as_ref(),
            Some(index) => self
                .config
                .failover_windows
                .get(index)
                .and_then(Option::as_ref),
        }
    }

    fn admit(&mut self, walk: Walk) -> Step {
        let candidate = walk.candidate;
        self.phase = Phase::Admitting(walk);
        Step::perform(Command::Admit { candidate })
    }

    /// The provider at `candidate` and its model.
    fn served_by(&self, candidate: usize) -> Served {
        let model = self.config.models.get(candidate);
        (self.provider(candidate), model.cloned().unwrap_or_default())
    }

    /// The images the provider at `candidate` is not sent, of those in
    /// `messages`, each with the place of its message.
    fn withheld(&self, candidate: usize, messages: &[Message]) -> Vec<(usize, Image)> {
        let Some(known) = &self.config.refused_images else {
            return Vec::new();
        };
        let served = self.served_by(candidate);
        let all = self.without_images.contains_key(&candidate);
        let placed = messages.iter().enumerate();
        placed
            .flat_map(|(at, message)| message.content.images().map(move |image| (at, image)))
            .filter(|(_, image)| all || known.covers(&served, image))
            .map(|(at, image)| (at, image.clone()))
            .collect()
    }

    /// Sends a refused request once more without its images, when it held
    /// any and the turn is to go on without them.
    fn try_without_images(&mut self, walk: &Walk, result: &RoundResult) -> bool {
        let candidate = walk.candidate;
        let Some(refused) = result.request_refused else {
            return false;
        };
        if self.config.refused_images.is_none()
            || self.refused_anyway.contains(&candidate)
            || self.without_images.contains_key(&candidate)
        {
            return false;
        }
        let (messages, _) = self.messages_to_send(candidate);
        let images: Vec<Image> = images::in_messages(&messages).cloned().collect();
        if images.is_empty() {
            return false;
        }
        tracing::warn!(
            provider = %self.provider(candidate),
            images = images.len(),
            "the request was refused; sending it once more without its images"
        );
        self.without_images.insert(
            candidate,
            WithoutImages {
                images,
                takes_none: refused == RequestRefused::TakesNoImages,
                failure_reason: result.failure_reason.clone(),
                remedy: result.remedy.clone(),
            },
        );
        true
    }

    /// Notes which images the provider at `candidate` answered without.
    /// If that was tried in this turn, the answer shows that they were why
    /// the request was refused, and that is remembered.
    fn answered_without_images(&mut self, candidate: usize) -> Vec<Notice> {
        let messages = self.messages_for(candidate);
        let withheld = self.withheld(candidate, &messages);
        let served = self.served_by(candidate);
        let Some(known) = &mut self.config.refused_images else {
            return Vec::new();
        };
        let mut notices = Vec::new();
        if let Some(proven) = self.without_images.remove(&candidate) {
            known.learn(served.clone(), proven.takes_none, proven.images);
            self.refused_now.insert(served.clone());
            notices.push(Notice::Kept(Kept::Refused(known.clone())));
        }
        if withheld.is_empty() {
            self.images_left_out = None;
            return notices;
        }
        let began = self
            .request
            .as_ref()
            .and_then(|request| messages.iter().rposition(|message| message == request))
            .unwrap_or_default();
        let (earlier, own): (Vec<_>, Vec<_>) =
            withheld.into_iter().partition(|(at, _)| *at < began);
        self.images_left_out = Some(ImagesLeftOut {
            provider: served.0.clone(),
            takes_none: known.takes_none(&served),
            known_before: !self.refused_now.contains(&served),
            images: own.into_iter().map(|(_, image)| image).collect(),
            earlier: earlier.len(),
        });
        notices
    }

    /// The messages to send the provider at `candidate`, in an order of
    /// roles it takes and without images it refused, and how many those are.
    fn messages_to_send(&self, candidate: usize) -> (Vec<Message>, usize) {
        let messages = self.messages_for(candidate);
        let withheld = self.withheld(candidate, &messages);
        let messages = if withheld.is_empty() {
            messages
        } else {
            images::without(messages, |image| {
                withheld.iter().any(|(_, withheld)| withheld == image)
            })
        };
        let messages = if self.wants_roles_in_turn.contains(&candidate) {
            answering_tools_first(messages)
        } else {
            messages
        };
        (messages, withheld.len())
    }

    fn dispatch(&mut self, walk: Walk) -> Step {
        // Counted here so a turn refused by its budget reports only the
        // requests that went out.
        self.dispatches += 1;
        let (messages, images_left_out) = self.messages_to_send(walk.candidate);
        // The reply gets what this prompt leaves of the window. Early in a
        // session that is the provider's whole limit; beside a full history
        // it is the share the window keeps for it.
        let reply_limit = self
            .window_of(walk.candidate)
            .map(|window| window.reply_room(&messages));
        let command = Command::Dispatch {
            candidate: walk.candidate,
            dispatch: self.dispatches,
            messages,
            reply_limit,
            images_left_out,
            // Constrained only while extracting: a plain prompt sends no
            // `tool_choice` at all.
            tool_choice: self
                .config
                .structured
                .as_ref()
                .map(|spec| spec.tool_choice(self.force_structured)),
        };
        self.phase = Phase::AwaitingModel(walk);
        Step::perform(command)
    }

    /// Moves on to the next provider, or fails when there is none.
    ///
    /// Without a chain the caller gets the provider's own error rather than a
    /// one-entry list of providers that failed.
    fn unserved(&mut self, mut walk: Walk, why: Unserved) -> Step {
        let chained = self.config.providers.len() > 1;
        let (reason, remedy, fault) = match why {
            Unserved::Rejected(error) if !chained => return Step::fail(error),
            Unserved::Rejected(error) => (error.to_string(), error.remedy(), None),
            Unserved::Unavailable {
                reason,
                remedy,
                fault,
            } => (reason, remedy, fault),
        };

        let provider = self.provider(walk.candidate);
        tracing::warn!(
            target: crate::llm::REQUEST_LOG,
            %provider,
            %reason,
            "provider did not serve the round"
        );
        walk.passed_over.push(StoodIn {
            instead_of: provider.clone(),
            reason: crate::llm::failover::cause_of(&reason).to_string(),
            fault,
            remedy: remedy.clone(),
            by: AnsweredBy::default(),
        });
        let mut attempt = ProviderAttempt::new(provider.clone(), reason);
        attempt.remedy = remedy;
        attempt.fault = self.for_the_turn(fault);
        walk.failures.push(attempt);
        walk.candidate += 1;

        let Some(next) = self.config.providers.get(walk.candidate) else {
            return Step::fail(ActonAIError::all_providers_failed(walk.failures));
        };
        let notice = Notice::FailedOver {
            from: provider,
            to: next.clone(),
        };
        walk.retries = 0;
        walk.corrections = 0;
        walk.cut_off = 0;
        walk.failed = None;
        self.admit(walk).after(vec![notice])
    }

    fn provider(&self, candidate: usize) -> String {
        self.config
            .providers
            .get(candidate)
            .cloned()
            .unwrap_or_default()
    }

    fn round_ended(
        &mut self,
        walk: Walk,
        correlation_id: CorrelationId,
        mut result: RoundResult,
    ) -> Step {
        // Spent whether or not the answer is usable.
        self.token_count += result.token_count;
        self.usage += result.usage;
        self.unreported += usize::from(result.is_unreported());
        self.sent |= !result.fault.is_some_and(ProviderFault::sent_nothing);

        if result.stop_reason == StopReason::Error {
            // Sent once more with the roles in turn, and so for the rest of
            // the turn. The history itself stays as it was said.
            if result.user_after_tools_refused
                && speaks_right_after_tools(&self.messages)
                && self.wants_roles_in_turn.insert(walk.candidate)
            {
                tracing::info!(
                    provider = %self.provider(walk.candidate),
                    "the model takes no message right after tool results; \
                     sending an answer to them in between"
                );
                return self.dispatch(walk);
            }
            // A tool call the provider rejected is not about images.
            let about_a_call = result
                .transient_error
                .as_deref()
                .is_some_and(crate::llm::describes_model_tool_fault);
            if !about_a_call && result.request_refused.is_some() {
                if self.try_without_images(&walk, &result) {
                    return self.dispatch(walk);
                }
                // Refused without them as well, so they were not the
                // reason. The first refusal was of what the user sent.
                if let Some(first) = self.without_images.remove(&walk.candidate) {
                    self.refused_anyway.insert(walk.candidate);
                    result.failure_reason = first.failure_reason;
                    result.remedy = first.remedy;
                }
            }
            return self.round_failed(walk, result);
        }
        if walk.candidate > 0 {
            tracing::info!(
                primary = %self.provider(0),
                served_by = %self.provider(walk.candidate),
                "round served by a failover provider",
            );
        }
        let learned = self.answered_without_images(walk.candidate);
        self.notes_who_answered(walk, &result.model);
        self.round_served(correlation_id, result).after(learned)
    }

    /// Notes who answered the round that `walk` was for, with this `model`,
    /// and in whose place.
    fn notes_who_answered(&mut self, walk: Walk, model: &str) {
        let (provider, configured) = self.served_by(walk.candidate);
        let model = if model.is_empty() {
            configured
        } else {
            model.to_string()
        };
        let by = AnsweredBy { model, provider };
        for passed in walk.passed_over {
            let stood_in = StoodIn {
                by: by.clone(),
                ..passed
            };
            if !self.stood_in.iter().any(|it| stood_in.is_known_from(it)) {
                self.stood_in.push(stood_in);
            }
        }
        if !self.answered_by.contains(&by) {
            self.answered_by.push(by);
        }
    }

    /// What a round's `fault` says of the turn. That nothing was sent it says
    /// only when no round before had sent anything.
    fn for_the_turn(&self, fault: Option<ProviderFault>) -> Option<ProviderFault> {
        fault.filter(|it| !(self.sent && it.sent_nothing()))
    }

    /// Retries a failed round when another request could succeed.
    fn round_failed(&mut self, mut walk: Walk, result: RoundResult) -> Step {
        let RoundResult {
            transient_error,
            mut failure_reason,
            mut remedy,
            fault,
            sign_in_required,
            ..
        } = result;
        // The provider is left alone for the failure the round is dispatched
        // again for, and that failure is what went wrong.
        if let Some((reason, step)) = walk
            .failed
            .take_if(|_| fault.is_some_and(ProviderFault::sent_nothing))
        {
            failure_reason = Some(reason);
            remedy = step;
        }
        let fault = self.for_the_turn(fault);
        let provider = self.provider(walk.candidate);

        if let Some(reason) = transient_error {
            let is_cut_off = is_cut_off_call(&reason);
            if is_cut_off && walk.cut_off >= MAX_CUT_OFF_ROUNDS {
                let error = ActonAIError::tool_call_cut_off(
                    walk.cut_off + 1,
                    crate::llm::names_the_token_limit(&reason),
                );
                return self.unserved(walk, Unserved::Rejected(error));
            }
            // A tool call the provider rejected is the model's mistake. The
            // corrected request carries new feedback, so it has its own
            // allowance and needs no delay.
            if let Some(correction) = tool_call_correction(&reason, walk.cut_off) {
                if walk.corrections < MAX_CORRECTION_ROUNDS {
                    walk.corrections += 1;
                    walk.cut_off += u32::from(is_cut_off);
                    if self.messages.last().map(Message::text).as_deref()
                        != Some(correction.as_str())
                    {
                        self.messages.push(Message::user(correction));
                    }
                    tracing::warn!(
                        target: crate::llm::REQUEST_LOG,
                        %provider,
                        attempt = walk.corrections,
                        max_attempts = MAX_CORRECTION_ROUNDS,
                        reason,
                        "provider rejected the model's tool call; retrying with feedback"
                    );
                    return self.dispatch(walk);
                }
            } else if walk.retries < MAX_STREAM_RETRIES {
                walk.retries += 1;
                tracing::warn!(
                    target: crate::llm::REQUEST_LOG,
                    %provider,
                    attempt = walk.retries,
                    max_attempts = MAX_STREAM_RETRIES + 1,
                    %reason,
                    "round failed transiently; dispatching it again"
                );
                if let Some(reason) = failure_reason {
                    walk.failed.get_or_insert((reason, remedy));
                }
                let delay = STREAM_RETRY_BACKOFF * walk.retries;
                self.phase = Phase::BackingOff(walk);
                return Step::perform(Command::BackOff(delay));
            }
        }

        let why = match (self.config.providers.len() > 1, failure_reason) {
            // Alone, a sign-in that has ended is told apart from a provider
            // that is failing: the person signs in again and nothing else
            // helps. In a chain the next provider may still answer.
            (false, Some(reason)) if sign_in_required => {
                // A further model of a provider signs in as that provider.
                let entry = match remedy {
                    Some(Remedy::SignIn { provider }) => provider,
                    _ => provider,
                };
                Unserved::Rejected(ActonAIError::sign_in_required(entry, reason))
            }
            // In a chain the reason is listed beside the provider's name.
            (true, Some(reason)) => Unserved::Unavailable {
                reason,
                remedy,
                fault,
            },
            (true, None) => Unserved::Unavailable {
                reason: "the round failed; see provider logs for details".to_string(),
                remedy,
                fault,
            },
            // A provider's failure, named as one: a caller deciding whether
            // to run again has to tell it from a failure of the turn itself.
            // Alone, the provider is named with what it reported, since a
            // key that was refused is fixed in that provider's settings.
            (false, Some(reason)) => Unserved::Rejected(
                ActonAIError::provider_error(format!("provider '{provider}': {reason}"))
                    .with_remedy(remedy)
                    .with_fault(fault),
            ),
            (false, None) => Unserved::Rejected(ActonAIError::provider_error(
                "the request failed; see provider logs for details",
            )),
        };
        self.unserved(walk, why)
    }

    fn round_served(&mut self, correlation_id: CorrelationId, result: RoundResult) -> Step {
        let RoundResult {
            text,
            stop_reason,
            tool_calls,
            reasoning_state,
            ..
        } = result;

        // A recorded answer ends the turn whatever the stop reason says:
        // providers are not consistent about reporting `ToolUse` when the
        // only call is the one that records the answer.
        if let Some(spec) = &self.config.structured {
            match spec.capture(&tool_calls) {
                Err(error) => return Step::fail(error),
                Ok(Capture::Continue) => {}
                Ok(Capture::Complete(answer)) => {
                    if tool_calls.len() > 1 {
                        tracing::debug!(
                            skipped = tool_calls.len() - 1,
                            "structured_output captured, skipping sibling tools"
                        );
                    }
                    return self.finish(text, stop_reason, Some(answer));
                }
                Ok(Capture::Repair { call, error }) => {
                    self.repairs += 1;
                    if self.repairs > MAX_VALIDATION_REPAIRS {
                        return Step::fail(repairs_exhausted_error(&error, &call.arguments));
                    }
                    // Echo one call with one result. Its siblings did not run
                    // and cannot be given a result.
                    let mut echo = Message::assistant_with_tools(text, vec![call.clone()]);
                    echo.reasoning_state = reasoning_state.filter(kept_for_the_chat);
                    self.messages.push(echo);
                    self.messages
                        .push(Message::tool(&call.id, spec.feedback(&error)));
                    self.force_structured = true;
                    return self.begin_round();
                }
            }
        }

        if stop_reason == StopReason::ToolUse && !tool_calls.is_empty() {
            let round = ToolRound::requested(correlation_id, text, tool_calls, reasoning_state);
            let asked = self.kept_asking(&round);
            return self.save_then(AfterSave::NextCall(round)).after(asked);
        }
        if self.config.structured.is_none() {
            if text.trim().is_empty() {
                return self.empty_answer(stop_reason);
            }
            let reasoned = reasoning_state
                .filter(kept_for_the_chat)
                .and_then(|state| self.kept(|| Kept::Reasoned(state)));
            return self
                .finish(text, stop_reason, None)
                .after(reasoned.into_iter().collect());
        }

        // The turn ended in prose with no answer recorded. Ask once.
        if self.nudged {
            return Step::fail(ActonAIError::extraction(
                "the model ended its turn without calling structured_output, \
                 even after being asked to record its answer",
            ));
        }
        self.nudged = true;
        self.force_structured = true;
        if !text.is_empty() {
            let mut said = Message::assistant(text);
            said.reasoning_state = reasoning_state.filter(kept_for_the_chat);
            self.messages.push(said);
        }
        self.messages.push(Message::user(STRUCTURED_OUTPUT_NUDGE));
        self.begin_round()
    }

    /// The model ended its turn without saying anything.
    ///
    /// That is not an answer: whoever asked gets nothing, and a script that
    /// reads the exit status would take the run for one that worked. The
    /// model is told and given another round, more than once because a small
    /// model can come back empty twice. After that the turn fails as a turn
    /// with no answer.
    fn empty_answer(&mut self, stop_reason: StopReason) -> Step {
        self.empty_answers += 1;
        let asked = self.empty_answers - 1;
        // Out of rounds as well: the empty reply is the failure to report,
        // not the limit the nudge would have run into.
        let out_of_rounds =
            acton_ai_core::next_round(self.rounds, self.config.max_rounds).is_none();
        if asked >= MAX_EMPTY_ANSWERS || out_of_rounds {
            return Step::fail(ActonAIError::empty_answer(stop_reason, asked));
        }
        tracing::warn!(
            ?stop_reason,
            attempt = self.empty_answers,
            max_attempts = MAX_EMPTY_ANSWERS + 1,
            "the model ended its turn with an empty reply; asking it to answer"
        );
        self.messages.push(Message::user(EMPTY_ANSWER_NUDGE));
        self.begin_round()
    }

    /// Starts the next call if it may start now, waits if it may not, and
    /// closes a round with none left.
    ///
    /// Only a round left by an earlier attempt can hold calls that are
    /// already resolved: a finished one is reused, and a started one runs
    /// again only if its tool is idempotent.
    fn next_call(&mut self, mut round: ToolRound) -> Step {
        let mut notices = Vec::new();
        while let Some(entry) = round.ledger.calls.get(round.next) {
            let idempotent = self.config.idempotent_tools.contains(&entry.call.name);
            match resolve_pending_call(&entry.state, &entry.call.name, idempotent) {
                PendingCallAction::UseStored { .. } => round.next += 1,
                PendingCallAction::Uncertain { feedback } => {
                    // Not settled while calls are running: the step that waits
                    // for them stores nothing, and a crash would then have
                    // this call reported twice.
                    if !round.running.is_empty() {
                        return self.wait(round).after(notices);
                    }
                    let call = entry.call.clone();
                    let executed = ExecutedToolCall::error(
                        &call.id,
                        &call.name,
                        call.arguments.clone(),
                        feedback.clone(),
                    );
                    // Settled: another resume reads this answer back instead
                    // of reporting the call again.
                    notices.extend(self.kept(|| Kept::Answered {
                        position: round.next,
                        result: crate::tools::output::tool_message(&call.id, &feedback),
                    }));
                    round.settle(round.next, feedback.clone(), executed);
                    round.next += 1;
                    notices.push(Notice::LeftUncertain {
                        correlation_id: round.correlation_id.clone(),
                        call,
                        feedback,
                    });
                }
                PendingCallAction::Execute => {
                    if !round.has_room_for_next(&self.config.parallel_tools) {
                        return self.wait(round).after(notices);
                    }
                    // Stored as started before it runs, so a crash during the
                    // call can be told apart from one before it.
                    let position = round.start_next();
                    notices.extend(self.kept(|| Kept::Started { position }));
                    return self
                        .save_then(AfterSave::RunCall(round, position))
                        .after(notices);
                }
            }
        }
        if round.running.is_empty() {
            self.close_round(round).after(notices)
        } else {
            self.wait(round).after(notices)
        }
    }

    fn wait(&mut self, round: ToolRound) -> Step {
        self.phase = Phase::RunningTools(round);
        Step {
            notices: Vec::new(),
            next: Next::Wait,
        }
    }

    fn run_call(&mut self, round: ToolRound, position: usize) -> Step {
        let Some(entry) = round.ledger.calls.get(position) else {
            return self.next_call(round);
        };
        let mut call = entry.call.clone();
        // This tool reports on the turn's own history, which only the machine
        // holds. The call the model made, not this one, goes into the history.
        if call.name == GET_CONTEXT_REMAINING_TOOL {
            call.arguments =
                inject_context_state(&call.arguments, self.config.window.as_ref(), &self.messages);
        }
        // The plan on record is the machine's too. A plan sent again
        // unchanged is marked, so the tool can say that nothing changed and
        // name the step to do instead of answering "recorded" once more.
        if call.name == UPDATE_PLAN_TOOL {
            call.arguments =
                mark_unchanged_plan(std::mem::take(&mut call.arguments), self.plan.as_ref());
        }
        // So is what the turn has already tried: an edit sent again as it
        // was is counted, so the tool can answer the repeat differently. The
        // count travels beside the call, not in it: whoever is asked about
        // the call sees what the model sent.
        let again = matches!(call.name.as_str(), EDIT_FILE_TOOL | WRITE_FILE_TOOL)
            .then(|| sent_before(&call.name, &call.arguments, &self.messages));
        let correlation_id = round.correlation_id.clone();
        self.phase = Phase::RunningTools(round);
        Step::perform(Command::RunTool {
            position,
            correlation_id,
            call,
            sent_before: again,
        })
    }

    fn tool_finished(
        &mut self,
        mut round: ToolRound,
        position: usize,
        outcome: &ToolOutcome,
        executed: ExecutedToolCall,
    ) -> Step {
        let mut notices = Vec::new();
        if let ToolOutcome::Ran(Ok(value)) = outcome {
            if let Some(plan) = plan_from_tool_result(&executed.name, value) {
                notices.push(Notice::PlanUpdated {
                    correlation_id: round.correlation_id.clone(),
                    tool_call_id: executed.id.clone(),
                    plan: plan.clone(),
                });
                self.plan = Some(plan);
            }
        }
        let result = outcome.as_tool_result();
        notices.extend(self.kept(|| Kept::Answered {
            position,
            result: crate::tools::output::tool_message(&executed.id, &result),
        }));
        round.settle(position, result, executed);
        self.save_then(AfterSave::NextCall(round)).after(notices)
    }

    /// Adds a finished round to the history, ready for the next request.
    ///
    /// This is also where the turn is checked for going nowhere. A round
    /// that only repeats earlier ones, with the same calls and the same
    /// results, changed nothing. After a few in a row the model is told, in
    /// the result of the call it just repeated, and after
    /// `max_repeated_rounds` the turn is stopped instead of spending the rest
    /// of its rounds on the same call.
    fn close_round(&mut self, round: ToolRound) -> Step {
        self.executed.extend(round.executed.into_values());
        // Tool work was done since any empty reply, so the next one is the
        // first of its own run.
        self.empty_answers = 0;

        let verdict = self
            .progress
            .observe(round.ledger.calls.iter().map(|entry| {
                let result = match &entry.state {
                    PendingCallState::Completed { result } => result.as_str(),
                    _ => "",
                };
                (&entry.call, result)
            }));

        let mut calls = Vec::new();
        let mut answers = Vec::new();
        for PendingToolCall { call, state } in round.ledger.calls {
            if let PendingCallState::Completed { result } = state {
                answers.push(crate::tools::output::tool_message(&call.id, &result));
            }
            calls.push(call);
        }

        let mut notices = Vec::new();
        match verdict {
            Verdict::Moving => {}
            Verdict::Stuck { repeats } => {
                tracing::warn!(
                    repeats,
                    tools = ?calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(),
                    "the turn kept repeating the same calls with the same results; stopping it"
                );
                return Step::fail(ActonAIError::no_progress(repeats));
            }
            Verdict::Repeating {
                what,
                repeats,
                left,
            } => {
                tracing::warn!(
                    repeats,
                    left,
                    tools = ?calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(),
                    "the turn is repeating the same calls with the same results; telling the model"
                );
                // In the result itself: it is read with the call it answers,
                // and it adds no message of a role some chat templates would
                // refuse after a tool result.
                let note = repeat_note(what, repeats, left);
                match answers.last_mut() {
                    Some(answer) => answer.content.push_text(note),
                    None => answers.push(Message::user(note.trim_start())),
                }
                notices.push(Notice::Repeating { repeats, left });
            }
        }

        let mut asked = Message::assistant_with_tools(round.ledger.assistant_text, calls);
        let (for_the_chat, for_the_turn) = match round.reasoning {
            Some(state) if kept_for_the_chat(&state) => (Some(state), None),
            state => (None, state),
        };
        asked.reasoning_state = for_the_chat;
        notices.extend(self.kept(|| {
            Kept::Closed {
                messages: std::iter::once(asked.clone())
                    .chain(answers.iter().cloned())
                    .collect(),
            }
        }));
        // Reasoning goes back with the calls for the rest of this turn. What
        // is kept of the turn, above, is without it unless the provider
        // wants it for the whole chat.
        let asked = match for_the_turn {
            Some(reasoning) => asked.with_reasoning_state(reasoning),
            None => asked,
        };
        self.messages.push(asked);
        self.messages.extend(answers);
        self.save_then(AfterSave::Pause).after(notices)
    }

    /// Between two rounds: asks what the person has said meanwhile, when
    /// there is anyone to ask and a request will follow to carry it.
    fn pause(&mut self) -> Step {
        let goes_on = acton_ai_core::next_round(self.rounds, self.config.max_rounds).is_some();
        if !(self.config.can_be_added_to && goes_on) {
            return self.begin_round();
        }
        self.phase = Phase::Asking;
        Step::perform(Command::AskForMessages)
    }

    /// Adds what the person said to the turn, after the results of the
    /// round that just closed.
    ///
    /// The person has spoken, so the count of rounds that repeat starts
    /// again: they may well have asked for the same call. The limit on
    /// rounds does not, since it is there to end a run.
    fn take_in(&mut self, additions: Vec<Addition>) -> Step {
        if additions.is_empty() {
            return self.begin_round();
        }
        let added: Vec<AddedMessage> = additions
            .into_iter()
            .map(|addition| AddedMessage::new(addition.id, addition.content))
            .collect();
        for message in &added {
            let said = Message::user(message.content.clone());
            self.messages.push(said.clone());
            self.added.push(said);
        }
        self.progress = Progress::new(self.config.max_repeated_rounds);
        self.save_then(AfterSave::TookIn(added))
    }

    /// What to say of the turn's tool work, when it is being kept.
    fn kept(&self, what: impl FnOnce() -> Kept) -> Option<Notice> {
        self.config.keeps_rounds.then(|| Notice::Kept(what()))
    }

    /// That the model asked for `round`.
    fn kept_asking(&self, round: &ToolRound) -> Vec<Notice> {
        self.kept(|| Kept::Asked {
            text: round.ledger.assistant_text.clone(),
            calls: round
                .ledger
                .calls
                .iter()
                .map(|entry| entry.call.clone())
                .collect(),
        })
        .into_iter()
        .collect()
    }

    fn finish(
        &mut self,
        text: String,
        stop_reason: StopReason,
        structured_output: Option<serde_json::Value>,
    ) -> Step {
        let answer = FinalAnswer {
            text: text.clone(),
            stop_reason,
            structured_output: structured_output.clone(),
        };
        let response = CollectedResponse::with_tool_calls(
            text,
            stop_reason,
            self.token_count,
            self.executed.clone(),
        )
        .with_usage(self.usage)
        .with_unreported(self.unreported)
        .with_plan(self.plan.take())
        .with_compactions(std::mem::take(&mut self.compactions))
        .with_images_left_out(self.images_left_out.take())
        .with_answered_by(
            std::mem::take(&mut self.answered_by),
            std::mem::take(&mut self.stood_in),
        );
        let completion = Box::new(Completion {
            response,
            structured_output,
        });

        if !self.config.checkpointed {
            return self.resume(AfterSave::Finish(completion));
        }
        self.phase = Phase::Saving(AfterSave::Finish(completion));
        Step::perform(Command::SaveAnswer(
            Box::new(self.progress(None)),
            Box::new(answer),
        ))
    }

    /// Stores progress and then continues, or just continues when the turn is
    /// not checkpointed.
    fn save_then(&mut self, next: AfterSave) -> Step {
        if !self.config.checkpointed {
            return self.resume(next);
        }
        let round = match &next {
            AfterSave::NextCall(round) | AfterSave::RunCall(round, _) => Some(round),
            AfterSave::Pause | AfterSave::TookIn(_) | AfterSave::Finish(_) => None,
        };
        let progress = Box::new(self.progress(round));
        self.phase = Phase::Saving(next);
        Step::perform(Command::SaveProgress(progress))
    }

    fn resume(&mut self, next: AfterSave) -> Step {
        match next {
            AfterSave::NextCall(round) => self.next_call(round),
            AfterSave::RunCall(round, position) => self.run_call(round, position),
            AfterSave::Pause => self.pause(),
            AfterSave::TookIn(added) => self.begin_round().after(vec![Notice::TookIn(added)]),
            AfterSave::Finish(completion) => Step {
                notices: Vec::new(),
                next: Next::Finish(Ok(completion)),
            },
        }
    }

    fn progress(&self, round: Option<&ToolRound>) -> RoundProgress {
        let mut tool_calls = self.executed.clone();
        if let Some(round) = round {
            tool_calls.extend(round.executed.values().cloned());
        }
        RoundProgress {
            rounds_completed: self.rounds,
            // What is saved to resume from is without the reasoning a
            // provider wants back: that is written nowhere, and a resumed
            // turn goes on without it.
            messages: self
                .messages
                .iter()
                .cloned()
                .map(|mut message| {
                    message.reasoning_state = None;
                    message
                })
                .collect(),
            tool_calls,
            token_count: self.token_count,
            usage: self.usage,
            resume_attempts: self.resume_attempts,
            pending_round: round.map(|round| round.ledger.clone()),
        }
    }
}

/// What the assistant is given to say between tool results and a message
/// from the user, for a model whose template wants the roles in turn.
const HEARD_THE_TOOLS: &str = "I have the results.";

/// Whether the user speaks right after a tool's result anywhere in
/// `messages`.
fn speaks_right_after_tools(messages: &[Message]) -> bool {
    messages
        .windows(2)
        .any(|pair| pair[0].role == MessageRole::Tool && pair[1].role == MessageRole::User)
}

/// The same messages, with the assistant answering tool results before the
/// user speaks.
///
/// The user's words are never put into a tool's result instead: a model is
/// told not to take instructions from there.
fn answering_tools_first(messages: Vec<Message>) -> Vec<Message> {
    let mut in_turn: Vec<Message> = Vec::with_capacity(messages.len() + 1);
    for message in messages {
        let after_tools = in_turn
            .last()
            .is_some_and(|last| last.role == MessageRole::Tool);
        if after_tools && message.role == MessageRole::User {
            in_turn.push(Message::assistant(HEARD_THE_TOOLS));
        }
        in_turn.push(message);
    }
    in_turn
}

/// Puts each of `added` that `messages` no longer holds back into it, at the
/// end of the message that holds `request`. Returns where that is, when
/// there was anything to put back.
///
/// A history is shortened from the middle: what goes is what lies between
/// the request and the newest rounds. So the end of the request is where a
/// message from in between still stands in order. It joins that message,
/// because two user messages in a row are one to most providers.
fn put_back(
    messages: &mut [Message],
    request: Option<&Message>,
    added: &[Message],
) -> Option<usize> {
    let held = |said: &Message| {
        messages.iter().any(|message| {
            message == said || (message.role == MessageRole::User && joined(message, said))
        })
    };
    let lost: Vec<&Message> = added.iter().filter(|said| !held(said)).collect();
    if lost.is_empty() {
        return None;
    }
    let at = request
        .and_then(|request| {
            messages
                .iter()
                .rposition(|message| is_request(message, request))
        })
        .or_else(|| {
            messages
                .iter()
                .position(|message| message.role == MessageRole::User)
        })?;
    let content = &mut messages[at].content;
    for said in lost {
        let mut apart = APART;
        for part in said.content.parts() {
            match part {
                ContentPart::Text(text) => {
                    content.push_text(format!("{apart}{text}"));
                    apart = "";
                }
                ContentPart::Image(image) => content.push_image(image.clone()),
                _ => {}
            }
        }
    }
    Some(at)
}

/// What stands between a message and one that was joined to it.
const APART: &str = "\n\n";

/// Whether `said` was joined to `message` by [`put_back`] before: all its
/// words are there as paragraphs of their own, and its pictures too.
///
/// Its words inside a sentence don't count. A person who says "stop" has not
/// said it already because the request is about a stopped clock.
fn joined(message: &Message, said: &Message) -> bool {
    let words = said.text();
    let pictures = |of: &Message| -> Vec<_> { of.content.images().cloned().collect() };
    let held = pictures(message);
    if !pictures(said).iter().all(|picture| held.contains(picture)) {
        return false;
    }
    let text = message.text();
    words.trim().is_empty()
        || text.match_indices(words.as_ref()).any(|(at, _)| {
            let (before, after) = (&text[..at], &text[at + words.len()..]);
            (before.is_empty() || before.ends_with(APART))
                && (after.is_empty() || after.starts_with(APART))
        })
}

/// Whether a provider wants this reasoning back after the turn as well.
fn kept_for_the_chat(state: &acton_llm::ReasoningState) -> bool {
    state.kept == acton_llm::ReasoningKept::Chat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolError;
    use serde_json::json;

    fn config() -> TurnConfig {
        TurnConfig {
            providers: vec!["primary".to_string()],
            max_rounds: 5,
            max_repeated_rounds: 0,
            structured: None,
            has_caller_tools: true,
            idempotent_tools: HashSet::new(),
            parallel_tools: HashSet::new(),
            window: None,
            failover_windows: Vec::new(),
            compacts: false,
            checkpointed: false,
            keeps_rounds: false,
            can_be_added_to: false,
            models: vec!["model".to_string()],
            refused_images: None,
        }
    }

    fn seed() -> TurnSeed {
        TurnSeed {
            messages: vec![Message::user("question")],
            ..TurnSeed::default()
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: json!({}),
        }
    }

    fn round(text: &str, stop_reason: StopReason, tool_calls: Vec<ToolCall>) -> Event {
        Event::RoundEnded {
            correlation_id: CorrelationId::new(),
            result: Box::new(RoundResult {
                text: text.to_string(),
                stop_reason,
                token_count: 2,
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 2,
                    ..Usage::default()
                },
                usage_incomplete: false,
                tool_calls,
                model: "model".to_string(),
                transient_error: None,
                failure_reason: None,
                remedy: None,
                fault: None,
                sign_in_required: false,
                user_after_tools_refused: false,
                request_refused: None,
                reasoning_state: None,
                broken_call: None,
            }),
        }
    }

    fn answer(text: &str) -> Event {
        round(text, StopReason::EndTurn, Vec::new())
    }

    fn failed(transient_error: Option<&str>) -> Event {
        let mut event = round("", StopReason::Error, Vec::new());
        if let Event::RoundEnded { result, .. } = &mut event {
            result.transient_error = transient_error.map(str::to_string);
        }
        event
    }

    /// A round the provider failed for a reason it can tell the caller.
    fn failed_because(reason: &str) -> Event {
        let mut event = failed(None);
        if let Event::RoundEnded { result, .. } = &mut event {
            result.failure_reason = Some(reason.to_string());
        }
        event
    }

    #[test]
    fn a_failure_the_provider_can_name_reaches_the_caller_with_the_providers_name() {
        let mut machine = start(config());
        admit(&mut machine);

        let error = failure(machine.step(failed_because("the API key was refused")));

        assert_eq!(
            error,
            format!(
                "LLM provider error: provider '{}': the API key was refused",
                machine.provider(0)
            )
        );
        // A refused key is refused again: the request is not sent twice.
        assert_eq!(machine.dispatches(), 1);
    }

    #[test]
    fn a_failure_with_no_reason_still_points_at_the_logs() {
        let mut machine = start(config());
        admit(&mut machine);

        let error = failure(machine.step(failed(None)));

        assert_eq!(
            error,
            "LLM provider error: the request failed; see provider logs for details"
        );
    }

    /// The call at `position` returned `result`.
    fn ran(position: usize, call: &ToolCall, result: serde_json::Value) -> Event {
        Event::ToolFinished {
            position,
            outcome: ToolOutcome::Ran(Ok(result.clone())),
            executed: ExecutedToolCall::success(
                &call.id,
                &call.name,
                call.arguments.clone(),
                result,
            ),
        }
    }

    #[track_caller]
    fn command(step: Step) -> Command {
        match step.next {
            Next::Perform(command) => command,
            Next::Wait => panic!("the turn has nothing to do"),
            Next::Finish(result) => panic!("the turn ended early: {result:?}"),
        }
    }

    #[track_caller]
    fn completed(step: Step) -> Completion {
        match step.next {
            Next::Finish(Ok(completion)) => *completion,
            other => panic!("the turn did not complete: {other:?}"),
        }
    }

    #[track_caller]
    fn failure(step: Step) -> String {
        match step.next {
            Next::Finish(Err(error)) => error.to_string(),
            other => panic!("the turn did not fail: {other:?}"),
        }
    }

    /// Admits the round and returns the messages it would send.
    #[track_caller]
    fn admit(machine: &mut TurnMachine) -> Vec<Message> {
        match command(machine.step(Event::Admitted)) {
            Command::Dispatch { messages, .. } => messages,
            other => panic!("expected a dispatch, got {other:?}"),
        }
    }

    #[track_caller]
    fn start(config: TurnConfig) -> TurnMachine {
        let mut machine = TurnMachine::new(config, seed());
        let first = command(machine.step(Event::Started));
        assert!(matches!(first, Command::Admit { candidate: 0 }));
        machine
    }

    #[test]
    fn a_round_asks_for_no_longer_a_reply_than_its_prompt_leaves() {
        use crate::memory::ContextWindowConfig;
        let window = |max_tokens: usize| {
            ContextWindow::new(ContextWindowConfig {
                max_tokens,
                reserved_for_response: max_tokens / 4,
                ..ContextWindowConfig::default()
            })
        };
        let mut config = config();
        config.providers.push("backup".to_string());
        config.window = Some(window(8_000));
        config.failover_windows = vec![Some(window(4_000))];
        let question = seed().messages;
        let mut machine = start(config);

        // The caller's provider: the window less the question.
        let step = machine.step(Event::Admitted);
        let Command::Dispatch { reply_limit, .. } = command(step) else {
            panic!("expected a dispatch");
        };
        assert_eq!(
            reply_limit,
            Some(8_000 - window(8_000).estimate_total_tokens(&question))
        );

        // A failover target is measured against its own, smaller window.
        let step = machine.step(Event::Unserved(unavailable("down")));
        assert!(matches!(command(step), Command::Admit { candidate: 1 }));
        let step = machine.step(Event::Admitted);
        let Command::Dispatch {
            candidate,
            reply_limit,
            ..
        } = command(step)
        else {
            panic!("expected a dispatch");
        };
        assert_eq!(candidate, 1);
        assert_eq!(
            reply_limit,
            Some(4_000 - window(4_000).estimate_total_tokens(&question))
        );
    }

    #[test]
    fn a_turn_with_no_window_leaves_the_reply_limit_to_the_provider() {
        let mut machine = start(config());
        let step = machine.step(Event::Admitted);
        assert!(matches!(
            command(step),
            Command::Dispatch {
                reply_limit: None,
                ..
            }
        ));
    }

    #[test]
    fn a_plain_answer_ends_the_turn() {
        let mut machine = start(config());
        assert_eq!(admit(&mut machine), seed().messages);

        let completion = completed(machine.step(answer("hello")));

        assert_eq!(completion.response.text, "hello");
        assert_eq!(completion.response.token_count, 2);
        assert_eq!(completion.response.usage.input_tokens, 10);
        assert_eq!(machine.dispatches(), 1);
    }

    /// Runs one round that calls `look`, and returns the step after it.
    fn look_once(machine: &mut TurnMachine, id: &str) -> Step {
        let look = call(id, "look");
        machine.step(round("", StopReason::ToolUse, vec![look.clone()]));
        machine.step(ran(0, &look, json!("x".repeat(400))))
    }

    fn saying(text: &str) -> Addition {
        Addition::new(crate::types::MessageId::new(), text)
    }

    #[test]
    fn what_was_added_is_stored_before_anyone_is_told_and_told_before_it_is_sent() {
        let mut machine = start(TurnConfig {
            can_be_added_to: true,
            checkpointed: true,
            ..config()
        });
        admit(&mut machine);
        let look = call("1", "look");
        machine.step(round("", StopReason::ToolUse, vec![look.clone()]));
        machine.step(Event::Saved);
        machine.step(Event::Saved);
        machine.step(ran(0, &look, json!("a")));
        // The result is stored, then the round.
        machine.step(Event::Saved);
        let step = machine.step(Event::Saved);
        assert!(matches!(command(step), Command::AskForMessages));

        let step = machine.step(Event::Heard(vec![saying("use tabs")]));
        assert!(step.notices.is_empty(), "{:?}", step.notices);
        let Command::SaveProgress(progress) = command(step) else {
            panic!("it is stored first");
        };
        assert_eq!(progress.messages.last(), Some(&Message::user("use tabs")));

        let step = machine.step(Event::Saved);
        assert!(matches!(&step.notices[..], [Notice::TookIn(added)] if added.len() == 1));
        assert!(matches!(command(step), Command::Admit { .. }));
        assert_eq!(admit(&mut machine).last(), Some(&Message::user("use tabs")));
    }

    #[test]
    fn what_was_added_outlives_the_rounds_around_it_when_the_history_is_cut() {
        use crate::memory::ContextWindowConfig;
        let mut config = TurnConfig {
            can_be_added_to: true,
            max_rounds: 50,
            ..config()
        };
        config.window = Some(ContextWindow::new(ContextWindowConfig {
            max_tokens: 700,
            reserved_for_response: 100,
            ..ContextWindowConfig::default()
        }));
        let mut machine = start(config);
        let mut sent = admit(&mut machine);
        for id in 0..12 {
            let step = look_once(&mut machine, &id.to_string());
            assert!(matches!(command(step), Command::AskForMessages));
            let said = match id {
                1 => vec![saying("use tabs")],
                3 => vec![saying("and no emoji")],
                _ => Vec::new(),
            };
            machine.step(Event::Heard(said));
            sent = admit(&mut machine);
        }
        assert!(sent.len() < 12, "the history was cut: {}", sent.len());
        let from_the_user: Vec<String> = sent
            .iter()
            .filter(|message| message.role == MessageRole::User)
            .map(|message| message.text().into_owned())
            .collect();
        assert_eq!(from_the_user, ["question\n\nuse tabs\n\nand no emoji"]);
    }

    #[test]
    fn a_model_that_wants_the_roles_in_turn_is_asked_again_once() {
        let refused = || {
            let mut event = failed(Some("roles must alternate"));
            if let Event::RoundEnded { result, .. } = &mut event {
                result.user_after_tools_refused = true;
            }
            event
        };
        let mut machine = start(TurnConfig {
            can_be_added_to: true,
            ..config()
        });
        admit(&mut machine);
        look_once(&mut machine, "1");
        machine.step(Event::Heard(vec![saying("use tabs")]));
        let as_said = admit(&mut machine);

        let Command::Dispatch { messages, .. } = command(machine.step(refused())) else {
            panic!("it is sent again at once");
        };
        assert_eq!(messages.len(), as_said.len() + 1);
        let last_three: Vec<MessageRole> = messages[messages.len() - 3..]
            .iter()
            .map(|m| m.role)
            .collect();
        assert_eq!(
            last_three,
            [MessageRole::Tool, MessageRole::Assistant, MessageRole::User]
        );
        assert_eq!(machine.messages, as_said, "the history is as it was said");

        // Refused again, it is a failure like any other.
        let step = machine.step(refused());
        assert!(matches!(command(step), Command::BackOff(_)));
    }

    #[test]
    fn a_person_who_speaks_starts_the_count_of_repeated_rounds_again() {
        let mut machine = start(TurnConfig {
            can_be_added_to: true,
            max_rounds: 50,
            max_repeated_rounds: 2,
            ..config()
        });
        admit(&mut machine);
        for round in 0..6 {
            let step = look_once(&mut machine, "same");
            assert!(matches!(command(step), Command::AskForMessages), "{round}");
            machine.step(Event::Heard(vec![saying("once more")]));
            admit(&mut machine);
        }
        // Left alone, the same call is stopped as before.
        look_once(&mut machine, "same");
        machine.step(Event::Heard(Vec::new()));
        admit(&mut machine);
        look_once(&mut machine, "same");
        machine.step(Event::Heard(Vec::new()));
        admit(&mut machine);
        assert!(failure(look_once(&mut machine, "same")).contains("no progress"));
    }

    /// What a step says of the turn's tool work.
    fn kept(step: &Step) -> Vec<&Kept> {
        step.notices
            .iter()
            .filter_map(|notice| match notice {
                Notice::Kept(kept) => Some(kept),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_turn_asked_to_says_what_its_tool_work_leaves_as_it_happens() {
        let (first, second) = (call("1", "read"), call("2", "read"));
        let mut machine = start(TurnConfig {
            keeps_rounds: true,
            ..config()
        });
        admit(&mut machine);

        // The round is asked for, and its first call is started.
        let step = machine.step(round(
            "looking",
            StopReason::ToolUse,
            vec![first.clone(), second.clone()],
        ));
        assert_eq!(
            kept(&step),
            [
                &Kept::Asked {
                    text: "looking".to_string(),
                    calls: vec![first.clone(), second.clone()],
                },
                &Kept::Started { position: 0 },
            ]
        );

        // Its result is said before the next call starts.
        let step = machine.step(ran(0, &first, json!("a")));
        assert_eq!(
            kept(&step),
            [
                &Kept::Answered {
                    position: 0,
                    result: Message::tool("1", "\"a\""),
                },
                &Kept::Started { position: 1 },
            ]
        );

        // The last result closes the round, with the messages the next
        // request carries.
        let step = machine.step(ran(1, &second, json!("b")));
        let closed = vec![
            Message::assistant_with_tools("looking", vec![first, second]),
            Message::tool("1", "\"a\""),
            Message::tool("2", "\"b\""),
        ];
        assert_eq!(
            kept(&step),
            [
                &Kept::Answered {
                    position: 1,
                    result: Message::tool("2", "\"b\""),
                },
                &Kept::Closed {
                    messages: closed.clone(),
                },
            ]
        );
        assert_eq!(admit(&mut machine)[1..], closed);

        // The answer is no tool work.
        assert!(kept(&machine.step(answer("done"))).is_empty());
    }

    #[test]
    fn a_turn_not_asked_to_says_nothing_of_its_tool_work() {
        let read = call("1", "read");
        let mut machine = start(config());
        admit(&mut machine);

        let step = machine.step(round("", StopReason::ToolUse, vec![read.clone()]));
        assert!(kept(&step).is_empty());
        let step = machine.step(ran(0, &read, json!("a")));
        assert!(kept(&step).is_empty());
    }

    #[test]
    fn tool_calls_run_in_order_and_their_results_reach_the_next_round() {
        let (first, second) = (call("1", "read"), call("2", "read"));
        let mut machine = start(config());
        admit(&mut machine);

        let step = machine.step(round(
            "looking",
            StopReason::ToolUse,
            vec![first.clone(), second.clone()],
        ));
        assert!(matches!(command(step), Command::RunTool { call, .. } if call == first));

        let step = machine.step(ran(0, &first, json!("a")));
        assert!(matches!(command(step), Command::RunTool { call, .. } if call == second));

        let step = machine.step(Event::ToolFinished {
            position: 1,
            outcome: ToolOutcome::Ran(Err(ToolError::not_found("read"))),
            executed: ExecutedToolCall::error("2", "read", json!({}), "missing"),
        });
        assert!(matches!(command(step), Command::Admit { candidate: 0 }));

        let messages = admit(&mut machine);
        assert_eq!(messages.len(), 4);
        assert_eq!(
            messages[1],
            Message::assistant_with_tools("looking", vec![first, second])
        );
        assert_eq!(messages[2], Message::tool("1", "\"a\""));
        assert!(messages[3].text().starts_with("Error: "));

        let response = completed(machine.step(answer("done"))).response;
        assert_eq!(response.tool_calls.len(), 2);
        assert_eq!(response.usage.input_tokens, 20);
    }

    #[test]
    fn a_plan_sent_again_unchanged_reaches_the_tool_marked_as_such() {
        let plan = |status: &str| {
            json!({"steps": [
                {"title": "write the fix", "status": status},
                {"title": "run the tests", "status": "pending"},
            ]})
        };
        let update = |id: &str, status: &str| ToolCall {
            id: id.to_string(),
            name: UPDATE_PLAN_TOOL.to_string(),
            arguments: plan(status),
        };
        // What the tool answers: the machine reads the plan back out of it.
        let recorded = |status: &str| json!({"status": "recorded", "plan": plan(status)});
        /// The arguments the tool is run with for the round `sent` asks for.
        #[track_caller]
        fn run_with(machine: &mut TurnMachine, sent: &ToolCall) -> serde_json::Value {
            let step = machine.step(round("", StopReason::ToolUse, vec![sent.clone()]));
            match command(step) {
                Command::RunTool { call, .. } => call.arguments,
                other => panic!("expected the tool to run, got {other:?}"),
            }
        }
        let mut machine = start(config());
        admit(&mut machine);

        // The first plan of the turn is new.
        let first = update("1", "in_progress");
        assert_eq!(run_with(&mut machine, &first), first.arguments);
        machine.step(ran(0, &first, recorded("in_progress")));
        admit(&mut machine);

        // The same plan again changes nothing, and the tool is told so.
        let second = update("2", "in_progress");
        let arguments = run_with(&mut machine, &second);
        assert_eq!(arguments["_unchanged"], true);
        assert_eq!(arguments["steps"], second.arguments["steps"]);
        machine.step(ran(0, &second, recorded("in_progress")));
        let messages = admit(&mut machine);
        assert_eq!(
            messages[3],
            Message::assistant_with_tools("", vec![second]),
            "the history keeps the call the model made, without the mark"
        );

        // A plan that moved is new again.
        let third = update("3", "completed");
        assert_eq!(run_with(&mut machine, &third), third.arguments);
    }

    #[test]
    fn an_edit_sent_again_as_it_was_reaches_the_tool_with_its_count() {
        let edit = |id: &str, new: &str| ToolCall {
            id: id.to_string(),
            name: EDIT_FILE_TOOL.to_string(),
            arguments: json!({"path": "/tmp/a", "old_string": "same", "new_string": new}),
        };
        /// The count the tool is handed. The call itself must be the
        /// model's, whatever the count.
        #[track_caller]
        fn run_with(machine: &mut TurnMachine, sent: &ToolCall) -> Option<usize> {
            let step = machine.step(round("", StopReason::ToolUse, vec![sent.clone()]));
            match command(step) {
                Command::RunTool {
                    call, sent_before, ..
                } => {
                    assert_eq!(&call, sent, "the call is passed on as the model made it");
                    sent_before
                }
                other => panic!("expected the tool to run, got {other:?}"),
            }
        }
        let refused = json!({"error": "old_string and new_string are the same text"});
        let mut machine = start(config());
        admit(&mut machine);

        let first = edit("1", "same");
        assert_eq!(run_with(&mut machine, &first), Some(0));
        machine.step(ran(0, &first, refused.clone()));
        admit(&mut machine);

        let second = edit("2", "same");
        assert_eq!(run_with(&mut machine, &second), Some(1));
        machine.step(ran(0, &second, refused.clone()));
        let messages = admit(&mut machine);
        assert_eq!(
            messages[3],
            Message::assistant_with_tools("", vec![second]),
            "the history keeps the call the model made, without the count"
        );

        let third = edit("3", "same");
        assert_eq!(run_with(&mut machine, &third), Some(2));
        machine.step(ran(0, &third, refused));
        admit(&mut machine);

        // An edit that differs is new.
        let other = edit("4", "different");
        assert_eq!(run_with(&mut machine, &other), Some(0));
    }

    #[test]
    fn a_turn_stops_at_its_round_limit() {
        let read = call("1", "read");
        let mut machine = start(TurnConfig {
            max_rounds: 1,
            ..config()
        });
        admit(&mut machine);
        machine.step(round("", StopReason::ToolUse, vec![read.clone()]));

        let error = failure(machine.step(ran(0, &read, json!(1))));

        assert!(
            error.contains("stopped after 1 rounds of tool calls"),
            "{error}"
        );
    }

    /// One round in which the model makes `call` and gets `result`. Returns
    /// the step that follows the round.
    #[track_caller]
    fn tool_round(machine: &mut TurnMachine, call: &ToolCall, result: &str) -> Step {
        admit(machine);
        let step = machine.step(round("", StopReason::ToolUse, vec![call.clone()]));
        assert!(matches!(command(step), Command::RunTool { .. }));
        machine.step(ran(0, call, json!(result)))
    }

    /// A turn that stops after `max_repeated_rounds` repeats in a row.
    fn watched(max_repeated_rounds: usize) -> TurnMachine {
        start(TurnConfig {
            max_rounds: 50,
            max_repeated_rounds,
            ..config()
        })
    }

    #[test]
    fn a_turn_that_repeats_itself_is_told_and_then_stopped() {
        let edit = call("1", "edit_file");
        let mut machine = watched(4);

        // The first time, and one repeat: nothing is said.
        for _ in 0..2 {
            let step = tool_round(&mut machine, &edit, "refused");
            assert!(step.notices.is_empty(), "{:?}", step.notices);
        }

        // The second and third repeats: the model reads about it in the
        // result of the call, and whoever is listening is told.
        for (repeats, left) in [(2, 2), (3, 1)] {
            let step = tool_round(&mut machine, &edit, "refused");
            assert!(matches!(
                step.notices.as_slice(),
                [Notice::Repeating { repeats: r, left: l }] if (*r, *l) == (repeats, left)
            ));
            assert!(matches!(command(step), Command::Admit { .. }));
        }
        let messages = admit(&mut machine);
        let last = messages.last().expect("a history").text().into_owned();
        assert!(last.starts_with("\"refused\""), "{last}");
        assert!(last.contains("Do not make the same call again"), "{last}");
        assert!(last.contains("after 1 more repeated round."), "{last}");
        let noted = messages
            .iter()
            .filter(|message| message.text().contains("Note from the harness"))
            .count();
        assert_eq!(noted, 2, "one note per repeat, each in its own result");

        // The fourth repeat ends the turn, with rounds to spare.
        let step = machine.step(round("", StopReason::ToolUse, vec![edit.clone()]));
        assert!(matches!(command(step), Command::RunTool { .. }));
        let step = machine.step(ran(0, &edit, json!("refused")));
        let Next::Finish(Err(error)) = step.next else {
            panic!("the turn should have been stopped");
        };
        assert!(error.is_no_progress(), "{error}");
        assert!(error.to_string().contains("4 rounds in a row"), "{error}");
        assert_eq!(machine.dispatches(), 5);
    }

    #[test]
    fn a_round_with_something_new_in_it_is_never_a_repeat() {
        let (poll, edit, test) = (call("1", "bash"), call("2", "edit_file"), call("3", "bash"));
        let mut machine = watched(2);

        // The same call, and the output moves each time.
        for line in ["1/4", "2/4", "3/4", "4/4"] {
            let step = tool_round(&mut machine, &poll, line);
            assert!(step.notices.is_empty(), "{:?}", step.notices);
            assert!(matches!(command(step), Command::Admit { .. }));
        }

        // The same failing test after every edit, and each edit is new.
        for attempt in 0..4 {
            let mut edit = edit.clone();
            edit.arguments = json!({ "new": attempt });
            let step = tool_round(&mut machine, &edit, "edited");
            assert!(matches!(command(step), Command::Admit { .. }));
            let mut test = test.clone();
            test.arguments = json!({ "command": "cargo test" });
            let step = tool_round(&mut machine, &test, "1 failed");
            assert!(step.notices.is_empty(), "{:?}", step.notices);
            assert!(matches!(command(step), Command::Admit { .. }));
        }

        admit(&mut machine);
        assert_eq!(
            completed(machine.step(answer("done"))).response.text,
            "done"
        );
    }

    #[test]
    fn a_turn_with_the_check_off_repeats_until_its_rounds_run_out() {
        let edit = call("1", "edit_file");
        let mut machine = start(TurnConfig {
            max_rounds: 8,
            max_repeated_rounds: 0,
            ..config()
        });
        for _ in 0..7 {
            let step = tool_round(&mut machine, &edit, "refused");
            assert!(step.notices.is_empty());
            assert!(matches!(command(step), Command::Admit { .. }));
        }
        let error = failure(tool_round(&mut machine, &edit, "refused"));
        assert!(
            error.contains("stopped after 8 rounds of tool calls"),
            "{error}"
        );
    }

    #[test]
    fn an_empty_reply_is_not_an_answer() {
        let mut machine = start(config());
        admit(&mut machine);

        // Asked twice, in the model's own history.
        for asked in 1..=MAX_EMPTY_ANSWERS as usize {
            let step = machine.step(answer("  \n"));
            assert!(matches!(command(step), Command::Admit { .. }));
            let messages = admit(&mut machine);
            assert_eq!(messages.len(), 1 + asked);
            assert_eq!(messages.last().unwrap().content, EMPTY_ANSWER_NUDGE);
        }

        let Next::Finish(Err(error)) = machine.step(answer("")).next else {
            panic!("an empty reply must not complete the turn");
        };
        assert!(error.is_empty_answer(), "{error}");
        assert!(error.to_string().contains("each of the 2 times"), "{error}");
    }

    #[test]
    fn an_answer_after_an_empty_reply_completes_the_turn() {
        let mut machine = start(config());
        admit(&mut machine);
        machine.step(answer(""));
        admit(&mut machine);
        let completion = completed(machine.step(answer("the file is written")));
        assert_eq!(completion.response.text, "the file is written");
        assert_eq!(machine.dispatches(), 2);
    }

    #[test]
    fn an_empty_reply_in_the_last_round_fails_as_an_empty_answer() {
        let mut machine = start(TurnConfig {
            max_rounds: 1,
            ..config()
        });
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(answer("")).next else {
            panic!("an empty reply must not complete the turn");
        };
        assert!(error.is_empty_answer(), "not the round limit: {error}");
    }

    #[test]
    fn tool_work_between_empty_replies_starts_their_count_again() {
        let read = call("1", "read");
        let mut machine = start(TurnConfig {
            max_rounds: 50,
            ..config()
        });
        admit(&mut machine);
        for _ in 0..MAX_EMPTY_ANSWERS + 1 {
            assert!(matches!(
                command(machine.step(answer(""))),
                Command::Admit { .. }
            ));
            let step = tool_round(&mut machine, &read, "text");
            assert!(matches!(command(step), Command::Admit { .. }));
            admit(&mut machine);
        }
    }

    #[test]
    fn a_dropped_stream_is_retried_with_growing_delays_and_then_fails() {
        let mut machine = start(config());
        admit(&mut machine);

        for attempt in 1..=MAX_STREAM_RETRIES {
            let step = machine.step(failed(Some("connection reset")));
            assert!(
                matches!(command(step), Command::BackOff(delay) if delay == STREAM_RETRY_BACKOFF * attempt)
            );
            let step = machine.step(Event::BackoffElapsed);
            assert!(matches!(command(step), Command::Dispatch { .. }));
        }

        let error = failure(machine.step(failed(Some("connection reset"))));
        assert!(
            error.contains("LLM provider error: the request failed"),
            "{error}"
        );
        assert_eq!(machine.dispatches(), 3);
        assert_eq!(
            machine.usage().input_tokens,
            30,
            "failed rounds are paid for"
        );
    }

    #[test]
    fn a_permanent_failure_is_not_retried() {
        let mut machine = start(config());
        admit(&mut machine);
        failure(machine.step(failed(None)));
        assert_eq!(machine.dispatches(), 1);
    }

    #[test]
    fn a_rejected_tool_call_is_retried_at_once_with_feedback() {
        let reason = "stream interrupted mid-stream: attempted to call tool 'nope' \
                      which was not in request.tools";
        let mut machine = start(config());
        admit(&mut machine);

        for _ in 0..2 {
            let Command::Dispatch { messages, .. } = command(machine.step(failed(Some(reason))))
            else {
                panic!("a correction needs no delay");
            };
            assert_eq!(messages.len(), 2, "the same feedback is not repeated");
            assert!(messages[1].text().contains("'nope'"));
        }
    }

    /// A provider that cannot be used now, for `reason`.
    fn unavailable(reason: &str) -> Unserved {
        Unserved::Unavailable {
            reason: reason.to_string(),
            remedy: None,
            fault: None,
        }
    }

    /// A round that failed for want of a sign-in.
    fn failed_for_a_sign_in() -> Event {
        let mut event = failed_because("the sign-in has ended; sign in again");
        if let Event::RoundEnded { result, .. } = &mut event {
            result.sign_in_required = true;
        }
        event
    }

    #[test]
    fn a_sign_in_that_ended_is_its_own_error_and_is_not_retried() {
        let mut machine = start(config());
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(failed_for_a_sign_in()).next else {
            panic!("the turn did not fail");
        };
        assert!(error.is_sign_in_required(), "{error}");
        assert!(error.to_string().contains("sign in again"), "{error}");
        assert_eq!(machine.dispatches(), 1);
    }

    /// A round that a provider which is left alone refused.
    fn refused_for(time: Duration) -> Event {
        let mut event = failed_because("it is left alone for now");
        if let Event::RoundEnded { result, .. } = &mut event {
            result.fault = Some(ProviderFault::LeftAlone(time));
        }
        event
    }

    #[test]
    fn a_turn_that_sent_nothing_says_when_a_provider_is_back() {
        let half_a_minute = Duration::from_secs(30);
        let mut machine = start(config());
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(refused_for(half_a_minute)).next else {
            panic!("the turn did not fail");
        };
        assert_eq!(error.left_alone_for(), Some(half_a_minute));

        // Once a request went out, a tool may have run or tokens been paid.
        let mut machine = start(config());
        machine.sent = true;
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(refused_for(half_a_minute)).next else {
            panic!("the turn did not fail");
        };
        assert_eq!(error.left_alone_for(), None);
    }

    /// A round for which no connection to the provider could be made.
    fn not_connected() -> Event {
        let mut event = failed_because("the provider could not be reached");
        if let Event::RoundEnded { result, .. } = &mut event {
            result.fault = Some(ProviderFault::NoConnection);
        }
        event
    }

    #[test]
    fn a_turn_that_reached_nobody_says_so_and_only_with_its_first_request() {
        let mut machine = start(config());
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(not_connected()).next else {
            panic!("the turn did not fail");
        };
        assert!(error.had_no_connection(), "{error:?}");
        assert_eq!(error.left_alone_for(), None);

        let mut machine = start(config());
        machine.sent = true;
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(not_connected()).next else {
            panic!("the turn did not fail");
        };
        assert!(!error.had_no_connection(), "{error:?}");
    }

    #[test]
    fn a_round_that_is_refused_when_it_goes_out_again_failed_for_the_first_reason() {
        let mut machine = start(config());
        admit(&mut machine);
        let mut lost = failed_because("the connection was lost");
        if let Event::RoundEnded { result, .. } = &mut lost {
            result.transient_error = Some("stream read error".to_string());
            result.remedy = Some(Remedy::TryAgain { after: None });
        }
        machine.step(lost);
        machine.step(Event::BackoffElapsed);

        let refused = refused_for(Duration::from_secs(29));
        let Next::Finish(Err(error)) = machine.step(refused).next else {
            panic!("the turn did not fail");
        };

        let said = error.to_string();
        assert!(said.contains("the connection was lost"), "{said}");
        assert_eq!(error.remedies(), [Remedy::TryAgain { after: None }]);
        assert_eq!(error.left_alone_for(), None);
    }

    /// A round that failed because the key of `provider` was refused.
    fn failed_for_its_key(provider: &str) -> Event {
        let mut event = failed_because("the API key was refused");
        if let Event::RoundEnded { result, .. } = &mut event {
            result.remedy = Some(key_for(provider));
        }
        event
    }

    fn key_for(provider: &str) -> Remedy {
        Remedy::AddKey {
            provider: provider.to_string(),
        }
    }

    #[test]
    fn what_to_do_about_a_failed_round_reaches_the_caller() {
        let mut machine = start(config());
        admit(&mut machine);
        let Next::Finish(Err(error)) = machine.step(failed_for_its_key("main")).next else {
            panic!("the turn did not fail");
        };
        assert_eq!(error.remedies(), [key_for("main")]);
    }

    #[test]
    fn a_chain_that_failed_says_what_to_do_about_each_provider() {
        let mut machine = start(TurnConfig {
            providers: vec!["primary".to_string(), "backup".to_string()],
            ..config()
        });
        admit(&mut machine);
        machine.step(failed_for_its_key("primary"));

        let refusal = ActonAIError::sign_in_required("backup", "nobody is signed in");
        let step = machine.step(Event::Unserved(Unserved::Rejected(refusal)));
        let Next::Finish(Err(error)) = step.next else {
            panic!("the turn did not fail");
        };
        let sign_in = Remedy::SignIn {
            provider: "backup".to_string(),
        };
        assert_eq!(error.remedies(), [key_for("primary"), sign_in]);
    }

    #[test]
    fn in_a_chain_a_sign_in_that_ended_passes_the_round_on() {
        let mut machine = start(TurnConfig {
            providers: vec!["plan".to_string(), "backup".to_string()],
            ..config()
        });
        admit(&mut machine);
        // The next provider is asked: its own budget check comes first.
        let step = machine.step(failed_for_a_sign_in());
        assert!(
            !matches!(step.next, Next::Finish(_)),
            "another provider may still answer"
        );
    }

    #[test]
    fn an_unchained_refusal_is_the_callers_own_error() {
        let mut machine = start(config());
        let refusal = ActonAIError::provider_error("over budget");
        let expected = refusal.to_string();
        let step = machine.step(Event::Unserved(Unserved::Rejected(refusal)));
        assert_eq!(failure(step), expected);
        assert_eq!(machine.dispatches(), 0);
    }

    #[test]
    fn a_chain_is_walked_to_its_end() {
        let mut machine = start(TurnConfig {
            providers: vec!["primary".to_string(), "backup".to_string()],
            ..config()
        });

        let step = machine.step(Event::Unserved(unavailable("circuit open")));
        assert!(matches!(
            step.notices.as_slice(),
            [Notice::FailedOver { from, to }] if from == "primary" && to == "backup"
        ));
        assert!(matches!(command(step), Command::Admit { candidate: 1 }));
        admit(&mut machine);

        let error = failure(machine.step(failed(None)));
        assert!(error.contains("`primary`: circuit open"), "{error}");
        assert!(error.contains("`backup`: the round failed"), "{error}");
    }

    #[test]
    fn a_turn_says_who_answered_and_in_whose_place() {
        let mut machine = start(TurnConfig {
            providers: vec!["primary".to_string(), "backup".to_string()],
            ..config()
        });
        // The first one is passed over in each round, for three reasons.
        // How long it is left alone still is not another one.
        let left_alone = |secs| Unserved::Unavailable {
            reason: format!("circuit open for another {secs}s"),
            remedy: None,
            fault: Some(ProviderFault::LeftAlone(Duration::from_secs(secs))),
        };
        for unserved in [None, Some(left_alone(9)), Some(left_alone(5))] {
            if let Some(unserved) = unserved {
                machine.step(Event::Unserved(unserved));
            } else {
                admit(&mut machine);
                machine.step(failed_for_its_key("primary"));
            }
            admit(&mut machine);
            look_once(&mut machine, "1");
        }
        machine.step(Event::Unserved(unavailable("it was gone")));
        admit(&mut machine);
        let response = completed(machine.step(answer("Done."))).response;

        let by = AnsweredBy {
            provider: "backup".to_string(),
            model: "model".to_string(),
        };
        assert_eq!(response.answered_by, std::slice::from_ref(&by));
        let reasons: Vec<&str> = response
            .stood_in
            .iter()
            .map(|it| it.reason.as_str())
            .collect();
        assert_eq!(reasons, ["the API key was refused", "it was gone"]);
        assert!(response
            .stood_in
            .iter()
            .all(|it| it.instead_of == "primary" && it.by == by));
        assert_eq!(response.stood_in[0].remedy, Some(key_for("primary")));
    }

    #[test]
    fn a_chain_lists_what_each_provider_reported() {
        let mut machine = start(TurnConfig {
            providers: vec!["primary".to_string(), "backup".to_string()],
            ..config()
        });
        admit(&mut machine);

        let step = machine.step(failed_because("the API key was refused"));
        assert!(matches!(command(step), Command::Admit { candidate: 1 }));
        admit(&mut machine);

        let error = failure(machine.step(failed(None)));
        assert!(
            error.contains("`primary`: the API key was refused"),
            "{error}"
        );
        assert!(error.contains("`backup`: the round failed"), "{error}");
    }

    #[test]
    fn each_round_starts_from_the_first_provider() {
        let read = call("1", "read");
        let mut machine = start(TurnConfig {
            providers: vec!["primary".to_string(), "backup".to_string()],
            ..config()
        });
        machine.step(Event::Unserved(unavailable("open")));
        admit(&mut machine);
        machine.step(round("", StopReason::ToolUse, vec![read.clone()]));
        let step = machine.step(ran(0, &read, json!(1)));
        assert!(matches!(command(step), Command::Admit { candidate: 0 }));
    }

    /// The states a checkpoint shows for a round's calls.
    #[track_caller]
    fn ledger(step: Step) -> Option<Vec<PendingCallState>> {
        match command(step) {
            Command::SaveProgress(progress) => progress
                .pending_round
                .map(|round| round.calls.into_iter().map(|entry| entry.state).collect()),
            other => panic!("expected progress to be saved, got {other:?}"),
        }
    }

    #[test]
    fn a_checkpointed_call_is_stored_before_and_after_it_runs() {
        use PendingCallState::{Completed, Pending, Started};
        let read = call("1", "read");
        let mut machine = start(TurnConfig {
            checkpointed: true,
            ..config()
        });
        admit(&mut machine);

        let step = machine.step(round("", StopReason::ToolUse, vec![read.clone()]));
        assert_eq!(ledger(step), Some(vec![Pending]));
        assert_eq!(ledger(machine.step(Event::Saved)), Some(vec![Started]));

        let step = machine.step(Event::Saved);
        assert!(matches!(command(step), Command::RunTool { .. }));

        let done = Completed {
            result: "1".to_string(),
        };
        let step = machine.step(ran(0, &read, json!(1)));
        assert_eq!(ledger(step), Some(vec![done]));
        assert_eq!(ledger(machine.step(Event::Saved)), None, "the round closed");

        assert!(matches!(
            command(machine.step(Event::Saved)),
            Command::Admit { .. }
        ));
        admit(&mut machine);
        let step = machine.step(answer("done"));
        assert!(matches!(command(step), Command::SaveAnswer(..)));
        assert_eq!(completed(machine.step(Event::Saved)).response.text, "done");
    }

    #[test]
    fn a_failed_save_stops_the_turn_before_the_tool_runs() {
        let mut machine = start(TurnConfig {
            checkpointed: true,
            ..config()
        });
        admit(&mut machine);
        machine.step(round("", StopReason::ToolUse, vec![call("1", "read")]));
        let error = failure(machine.step(Event::SaveFailed(ActonAIError::prompt_failed("full"))));
        assert!(error.contains("full"), "{error}");
    }

    #[test]
    fn an_interrupted_round_is_settled_before_anything_is_dispatched() {
        let entry = |id: &str, name: &str, state| PendingToolCall {
            call: call(id, name),
            state,
        };
        let interrupted = ToolRound::interrupted(
            CorrelationId::new(),
            PendingRound {
                assistant_text: "before the crash".to_string(),
                calls: vec![
                    entry(
                        "1",
                        "write",
                        PendingCallState::Completed {
                            result: "kept".to_string(),
                        },
                    ),
                    entry("2", "write", PendingCallState::Started),
                    entry("3", "read", PendingCallState::Started),
                    entry("4", "write", PendingCallState::Pending),
                ],
            },
        );
        let mut machine = TurnMachine::new(
            TurnConfig {
                idempotent_tools: HashSet::from(["read".to_string()]),
                ..config()
            },
            TurnSeed {
                rounds_completed: 1,
                interrupted: Some(interrupted),
                ..seed()
            },
        );

        let step = machine.step(Event::Started);
        assert!(matches!(
            step.notices.as_slice(),
            [Notice::LeftUncertain { call, .. }] if call.id == "2"
        ));
        assert!(matches!(command(step), Command::RunTool { call, .. } if call.id == "3"));
        let step = machine.step(ran(2, &call("3", "read"), json!(3)));
        assert!(matches!(command(step), Command::RunTool { call, .. } if call.id == "4"));
        machine.step(ran(3, &call("4", "write"), json!(4)));

        let messages = admit(&mut machine);
        let results: Vec<String> = messages[2..]
            .iter()
            .map(|m| m.text().into_owned())
            .collect();
        assert_eq!(results[0], "kept");
        assert!(results[1].contains("NOT re-run"), "{}", results[1]);
        assert_eq!(results[2..], ["3", "4"]);
    }

    #[test]
    fn settling_a_round_stores_each_call_so_a_second_crash_cannot_repeat_it() {
        use PendingCallState::{Completed, Pending, Started};
        let entry = |id: &str, state| PendingToolCall {
            call: call(id, "write"),
            state,
        };
        let interrupted = ToolRound::interrupted(
            CorrelationId::new(),
            PendingRound {
                assistant_text: String::new(),
                calls: vec![entry("1", Started), entry("2", Pending)],
            },
        );
        let mut machine = TurnMachine::new(
            TurnConfig {
                checkpointed: true,
                ..config()
            },
            TurnSeed {
                rounds_completed: 1,
                interrupted: Some(interrupted),
                ..seed()
            },
        );

        // The first call is reported as uncertain, and that is settled too:
        // another resume must not report it a second time.
        let states = ledger(machine.step(Event::Started)).expect("the round is still open");
        assert!(
            matches!(&states[0], Completed { result } if result.contains("NOT re-run")),
            "{states:?}"
        );
        assert_eq!(states[1], Started, "stored before it runs");

        let step = machine.step(Event::Saved);
        assert!(matches!(command(step), Command::RunTool { call, .. } if call.id == "2"));
        let states = ledger(machine.step(ran(1, &call("2", "write"), json!(2))));
        assert!(
            matches!(&states.expect("the round is still open")[1], Completed { result } if result == "2")
        );
    }

    /// A turn taken up again sends the model the text it was given, not the
    /// JSON of the result behind it.
    #[test]
    fn a_result_told_in_words_is_stored_in_those_words() {
        let pending = |id: &str| PendingToolCall {
            call: call(id, "write"),
            state: PendingCallState::Pending,
        };
        let interrupted = ToolRound::interrupted(
            CorrelationId::new(),
            PendingRound {
                assistant_text: String::new(),
                calls: vec![pending("1"), pending("2")],
            },
        );
        let mut machine = TurnMachine::new(
            TurnConfig {
                checkpointed: true,
                ..config()
            },
            TurnSeed {
                rounds_completed: 1,
                interrupted: Some(interrupted),
                ..seed()
            },
        );
        machine.step(Event::Started);
        machine.step(Event::Saved);

        let states = ledger(machine.step(Event::ToolFinished {
            position: 0,
            outcome: ToolOutcome::InWords("They said no.".to_string()),
            executed: ExecutedToolCall::success("1", "write", json!({}), json!({"changed": false})),
        }));
        assert_eq!(
            states.expect("the round is still open")[0],
            PendingCallState::Completed {
                result: "They said no.".to_string()
            }
        );
    }

    /// A turn whose `read` calls may overlap, with one round of `calls` asked
    /// for. Returns the first step of that round.
    #[track_caller]
    fn overlapping(checkpointed: bool, calls: &[ToolCall]) -> (TurnMachine, Step) {
        let mut machine = start(TurnConfig {
            parallel_tools: HashSet::from(["read".to_string()]),
            checkpointed,
            ..config()
        });
        admit(&mut machine);
        let step = machine.step(round("", StopReason::ToolUse, calls.to_vec()));
        (machine, step)
    }

    /// The call a step starts, or `None` when it waits for those running.
    #[track_caller]
    fn started(step: Step) -> Option<String> {
        match step.next {
            Next::Perform(Command::RunTool { call, .. }) => Some(call.id),
            Next::Wait => None,
            other => panic!("the round should still be open, got {other:?}"),
        }
    }

    fn admitted(position: usize) -> Event {
        Event::ToolAdmitted { position }
    }

    fn reads(count: usize) -> Vec<ToolCall> {
        (1..=count)
            .map(|id| call(&id.to_string(), "read"))
            .collect()
    }

    #[test]
    fn neighbouring_parallel_calls_overlap_and_are_reported_in_the_order_asked() {
        let calls = reads(2);
        let (mut machine, step) = overlapping(false, &calls);
        assert_eq!(started(step).as_deref(), Some("1"));
        assert_eq!(started(machine.step(admitted(0))).as_deref(), Some("2"));
        assert_eq!(started(machine.step(admitted(1))), None);

        // The second finishes first.
        assert_eq!(started(machine.step(ran(1, &calls[1], json!("b")))), None);
        machine.step(ran(0, &calls[0], json!("a")));

        let messages = admit(&mut machine);
        assert_eq!(messages[2], Message::tool("1", "\"a\""));
        assert_eq!(messages[3], Message::tool("2", "\"b\""));
        let response = completed(machine.step(answer("done"))).response;
        let ids: Vec<&str> = response.tool_calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, ["1", "2"]);
    }

    #[test]
    fn a_call_waits_until_the_one_before_it_is_past_its_gate() {
        let calls = reads(2);
        let (mut machine, step) = overlapping(false, &calls);
        assert_eq!(started(step).as_deref(), Some("1"));

        // Refused: over without ever having been let through.
        let step = machine.step(Event::ToolFinished {
            position: 0,
            outcome: ToolOutcome::Refused("no".to_string()),
            executed: ExecutedToolCall::error("1", "read", json!({}), "no"),
        });
        assert_eq!(started(step).as_deref(), Some("2"));
    }

    #[test]
    fn any_other_call_has_the_round_to_itself() {
        let calls = [
            call("1", "read"),
            call("2", "write"),
            call("3", "read"),
            call("4", "read"),
        ];
        let (mut machine, step) = overlapping(false, &calls);
        assert_eq!(started(step).as_deref(), Some("1"));
        assert_eq!(
            started(machine.step(admitted(0))),
            None,
            "a read is running"
        );
        let step = machine.step(ran(0, &calls[0], json!(1)));
        assert_eq!(started(step).as_deref(), Some("2"));
        assert_eq!(
            started(machine.step(admitted(1))),
            None,
            "a write is running"
        );
        let step = machine.step(ran(1, &calls[1], json!(2)));
        assert_eq!(started(step).as_deref(), Some("3"));
        assert_eq!(started(machine.step(admitted(2))).as_deref(), Some("4"));
    }

    #[test]
    fn a_finished_call_makes_room_for_one_more() {
        let calls = reads(MAX_PARALLEL_CALLS + 1);
        let (mut machine, _) = overlapping(false, &calls);
        for position in 0..MAX_PARALLEL_CALLS - 1 {
            assert!(started(machine.step(admitted(position))).is_some());
        }
        assert_eq!(
            started(machine.step(admitted(MAX_PARALLEL_CALLS - 1))),
            None
        );

        let step = machine.step(ran(3, &calls[3], json!(1)));
        let last = calls.last().map(|call| call.id.clone());
        assert_eq!(started(step), last);
    }

    #[test]
    fn a_checkpoint_tells_overlapping_calls_apart() {
        use PendingCallState::{Completed, Pending, Started};
        let calls = reads(3);
        let (mut machine, _) = overlapping(true, &calls);
        assert_eq!(
            ledger(machine.step(Event::Saved)),
            Some(vec![Started, Pending, Pending])
        );
        machine.step(Event::Saved);
        assert_eq!(
            ledger(machine.step(admitted(0))),
            Some(vec![Started, Started, Pending])
        );
        assert_eq!(started(machine.step(Event::Saved)).as_deref(), Some("2"));

        let Command::SaveProgress(progress) = command(machine.step(ran(0, &calls[0], json!(1))))
        else {
            panic!("a finished call is stored at once");
        };
        assert_eq!(
            progress.tool_calls.len(),
            1,
            "with what the caller will read"
        );
        let states: Vec<_> = progress
            .pending_round
            .expect("the round is still open")
            .calls
            .into_iter()
            .map(|entry| entry.state)
            .collect();
        let done = Completed {
            result: "1".to_string(),
        };
        assert_eq!(states, [done, Started, Pending]);
        assert_eq!(
            started(machine.step(Event::Saved)),
            None,
            "2 is at its gate"
        );
    }

    #[test]
    fn an_uncertain_call_is_not_settled_while_others_run() {
        use PendingCallState::{Pending, Started};
        let entry = |id: &str, name: &str, state| PendingToolCall {
            call: call(id, name),
            state,
        };
        let interrupted = ToolRound::interrupted(
            CorrelationId::new(),
            PendingRound {
                assistant_text: String::new(),
                calls: vec![entry("1", "read", Pending), entry("2", "write", Started)],
            },
        );
        let mut machine = TurnMachine::new(
            TurnConfig {
                parallel_tools: HashSet::from(["read".to_string()]),
                ..config()
            },
            TurnSeed {
                rounds_completed: 1,
                interrupted: Some(interrupted),
                ..seed()
            },
        );
        machine.step(Event::Started);

        let step = machine.step(admitted(0));
        assert!(step.notices.is_empty(), "{:?}", step.notices);
        assert_eq!(started(step), None);

        let step = machine.step(ran(0, &call("1", "read"), json!(1)));
        assert!(matches!(
            step.notices.as_slice(),
            [Notice::LeftUncertain { call, .. }] if call.id == "2"
        ));
    }

    fn extracting() -> TurnConfig {
        let schema = json!({
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
        });
        TurnConfig {
            structured: Some(AnswerSpec::Value(
                crate::extract::StructuredSpec::for_schema(schema).unwrap(),
            )),
            ..config()
        }
    }

    fn record(arguments: serde_json::Value) -> Event {
        let mut answer = call("a", crate::extract::STRUCTURED_OUTPUT_TOOL);
        answer.arguments = arguments;
        round("", StopReason::ToolUse, vec![answer])
    }

    #[test]
    fn an_extraction_asks_once_for_a_missing_answer() {
        let mut machine = start(extracting());
        admit(&mut machine);
        machine.step(answer("it is 4"));

        let Command::Dispatch {
            messages,
            tool_choice,
            ..
        } = command(machine.step(Event::Admitted))
        else {
            panic!("the model should be asked again");
        };
        assert_eq!(messages.last().unwrap().content, STRUCTURED_OUTPUT_NUDGE);
        assert!(matches!(tool_choice, Some(ToolChoice::Tool(_))));

        let error = failure(machine.step(answer("still 4")));
        assert!(
            error.contains("without calling structured_output"),
            "{error}"
        );
    }

    #[test]
    fn an_invalid_answer_is_repaired_until_the_allowance_runs_out() {
        let mut machine = start(extracting());
        for _ in 0..MAX_VALIDATION_REPAIRS {
            admit(&mut machine);
            command(machine.step(record(json!({"n": "four"}))));
        }
        admit(&mut machine);
        let error = failure(machine.step(record(json!({"n": "four"}))));
        assert!(error.contains("validation exhausted"), "{error}");
    }

    #[test]
    fn a_valid_answer_ends_the_turn_even_with_tools_still_offered() {
        let mut machine = start(extracting());
        admit(&mut machine);
        let completion = completed(machine.step(record(json!({"n": 4}))));
        assert_eq!(completion.structured_output, Some(json!({"n": 4})));
    }

    #[test]
    fn a_summary_is_paid_for_whether_or_not_it_helps() {
        let mut machine = TurnMachine::new(
            TurnConfig {
                compacts: true,
                ..config()
            },
            seed(),
        );
        let step = machine.step(Event::Started);
        assert!(matches!(command(step), Command::Compact { .. }));

        let step = machine.step(Event::Compacted(CompactionPass {
            dispatched: true,
            token_count: 7,
            ..CompactionPass::default()
        }));
        assert!(step.notices.is_empty());
        assert_eq!(machine.dispatches(), 1);
        assert_eq!(admit(&mut machine), seed().messages);
        assert_eq!(completed(machine.step(answer("x"))).response.token_count, 9);
    }

    #[test]
    fn a_history_too_large_for_the_window_says_what_it_left_out() {
        use crate::memory::ContextWindowConfig;

        let old = "an old message, long enough to count for something ".repeat(8);
        let messages = vec![
            Message::user(old.clone()),
            Message::assistant(old.clone()),
            Message::user(old),
            Message::user("question"),
        ];
        let window = ContextWindow::new(
            ContextWindowConfig::with_max_tokens(120).with_reserved_for_response(20),
        );
        let fits = window.fit_turn(&messages, None).len();
        assert!(fits < messages.len(), "the history has to be too large");

        let mut machine = TurnMachine::new(
            TurnConfig {
                window: Some(window),
                ..config()
            },
            TurnSeed {
                messages: messages.clone(),
                ..TurnSeed::default()
            },
        );
        let step = machine.step(Event::Started);
        match step.notices.as_slice() {
            [Notice::Measured {
                history_tokens,
                history_room,
            }, Notice::Trimmed {
                tokens_before,
                tokens_available,
                messages_before,
                messages_after,
                ..
            }] => {
                assert!(tokens_before > tokens_available);
                assert_eq!((*messages_before, *messages_after), (messages.len(), fits));
                // No system message here, so the two measures agree.
                assert_eq!(
                    (history_tokens, history_room),
                    (tokens_before, tokens_available)
                );
            }
            other => panic!("expected one notice of trimming, got {other:?}"),
        }

        // A history that fits says nothing.
        let step = TurnMachine::new(config(), seed()).step(Event::Started);
        assert!(step.notices.is_empty(), "{:?}", step.notices);
    }

    #[test]
    fn an_event_from_another_state_fails_the_turn() {
        let mut machine = start(config());
        let error = failure(machine.step(Event::BackoffElapsed));
        assert!(error.contains("while admitting"), "{error}");
        let error = failure(machine.step(Event::Started));
        assert!(error.contains("while finished"), "{error}");
    }

    #[test]
    fn a_short_correction_is_put_back_though_its_letters_are_in_the_request() {
        let request = Message::user("Why does the clock stop?\n\nLook at src/clock.rs.");
        let mut messages = vec![request.clone()];
        let added = [Message::user("stop"), Message::user("no tabs")];

        let at = put_back(&mut messages, Some(&request), &added);

        assert_eq!(at, Some(0));
        let whole = "Why does the clock stop?\n\nLook at src/clock.rs.\n\nstop\n\nno tabs";
        assert_eq!(messages[0].text(), whole);
        // Once there, they are not put back a second time.
        assert_eq!(put_back(&mut messages, Some(&request), &added), None);
    }

    #[test]
    fn a_picture_is_put_back_once() {
        let request = Message::user("Draw it");
        let picture = acton_llm::Image::from_base64("image/png", "iVBORw0KGgo=");
        let added = [Message::user(
            crate::messages::Content::new().image(picture),
        )];
        let mut messages = vec![request.clone()];

        assert_eq!(put_back(&mut messages, Some(&request), &added), Some(0));
        assert_eq!(messages[0].content.images().count(), 1);
        assert_eq!(put_back(&mut messages, Some(&request), &added), None);
    }
}
