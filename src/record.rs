//! A complete record of what a run did.
//!
//! A [`CollectedResponse`](crate::stream::CollectedResponse) says how a turn
//! ended. A [`RunRecord`] says how it got there: every request the loop sent
//! and what came back, every tool call with the decision that let it run or
//! stopped it, what each step cost, and how long each took. It is the thing
//! to keep when a run has to be explained, compared with another run, or
//! turned into a test.
//!
//! Recording is opt-in per prompt and costs nothing when it is off:
//!
//! ```rust,ignore
//! let recorder = ai.record_run().await;
//! let response = ai.prompt("Fix the failing test.")
//!     .record(&recorder)
//!     .collect()
//!     .await?;
//!
//! let record = recorder.finish().await?;
//! std::fs::write("run.json", serde_json::to_string_pretty(&record)?)?;
//! ```
//!
//! The recorder is an actor that owns the record. The prompt loop sends it
//! each request and each tool call as a message, so the record is written
//! in one place, in order, however many tool calls run at once.
//!
//! A run that is killed never reaches `finish`. To have its record anyway,
//! give the recorder an actor to tell with [`RunRecorder::watch`]: it is
//! sent the record as a [`RecordChanged`] after every request, reply and
//! tool call, and can keep the latest on disk.
//!
//! # What is in it, and what that means for where it goes
//!
//! The record holds the messages exactly as they were sent: the system
//! prompt, everything the user said, every tool result in full. Nothing is
//! summarized or redacted, because a record with holes in it cannot be
//! replayed. Treat the file as you would treat the conversation itself. The
//! [audit trail](crate::audit) is the redacted, tamper-evident counterpart.
//!
//! API keys are never part of a request the loop builds, so they are not in
//! the record.

pub mod atif;
mod context;
mod look;
pub(crate) mod meta;
mod places;
mod receipt;
pub(crate) mod remover;
pub(crate) mod setup;
pub(crate) mod shelf;
mod turns;
pub(crate) mod writer;

pub use context::{ContextCarried, ContextFigures, ContextLost, HistoryRoom, PartSize};
pub use look::{ContextAt, ContextRead, ContextSent, ReadContext, WhichTurn};
pub use meta::MemoryUse;
pub use places::ChatFiles;
pub use receipt::{AnsweredBy, DecidedAlike, DecidedCall, TurnReceipt, Verdict};
pub use remover::RecordsRemover;
pub use setup::{ChangedPart, Setup, SetupChange, SetupNews, SetupPart};
pub use turns::{
    ConversationKept, KeepConversation, LetGo, LetGone, ListRecords, ReadRecord, RecordFile,
    RecordKept, RecordRead, Recorded, RecordsConfig, RecordsError, RecordsErrorKind, RecordsListed,
    RecordsRemoved, StoredRecord, TurnBegan, TurnEnding, TurnOver, TurnRecorded, TurnRecorder,
    TurnRecords, WhenKept, DEFAULT_RECORDS_LIMIT_MB,
};

use crate::accounting::{CostBreakdown, PricingTable};
use crate::approval::desk::DecidedBy;
use crate::error::ActonAIError;
use crate::facade::ActonAI;
pub use crate::known_files::{KnownFile, LinesRead};
use crate::llm::{BrokenToolCall, OpenAiApi, SamplingParams};
use crate::memory::{ContextWindow, ContextWindowSource, TruncationStrategy};
use crate::messages::{
    LLMRequest, Message, StopReason, ToolCall, ToolChoice, ToolDefinition, Usage,
};
use crate::prompt::Origin;
use crate::providers::ProviderLocation;
use crate::tools::PersonSaid;
use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The version of the [`RunRecord`] layout. Raised when a field changes
/// meaning or goes away; a new optional field does not raise it.
pub const RUN_RECORD_SCHEMA_VERSION: u32 = 1;

/// Collects a [`RunRecord`] while prompts run.
///
/// A handle to an actor that owns the record. The prompt loop tells it about
/// each request and each tool call as they happen, in the order they happen,
/// so tool calls that run side by side never write to the same record at
/// once. Cheap to clone; every clone addresses the same record.
///
/// Start one with [`ActonAI::record_run`], hand it to each prompt whose work
/// belongs to the run with
/// [`PromptBuilder::record`](crate::prompt::PromptBuilder::record), and take
/// the result with [`finish`](Self::finish).
#[derive(Debug, Clone)]
pub struct RunRecorder {
    actor: ActorHandle,
}

impl ActonAI {
    /// Starts recording a run. The run's clock starts now.
    ///
    /// Requests are priced with what [`pricing`](ActonAI::pricing) says now,
    /// so a provider
    /// without a price yields no cost rather than a zero one.
    pub async fn record_run(&self) -> RunRecorder {
        let mut runtime = self.runtime().clone();
        let mut recording = runtime.new_actor::<Recording>();
        recording.model.pricing = self.pricing();

        // Each change is passed on to the watcher from inside its handler,
        // so the watcher receives the changes in the order they were made.
        recording.mutate_on::<RoundStarted>(|actor, ctx| {
            actor.model.round_started(ctx.message());
            let changed = actor.model.changed();
            Reply::pending(async move { tell(changed).await })
        });
        recording.mutate_on::<RoundSent>(|actor, ctx| {
            actor.model.round_sent(ctx.message());
            let changed = actor.model.changed();
            Reply::pending(async move { tell(changed).await })
        });
        recording.mutate_on::<RoundFinished>(|actor, ctx| {
            actor.model.round_finished(ctx.message());
            let changed = actor.model.changed();
            Reply::pending(async move { tell(changed).await })
        });
        recording.mutate_on::<BrokenOff>(|actor, ctx| {
            actor.model.broken_off(ctx.message());
            Reply::pending(tell(actor.model.changed()))
        });
        recording.mutate_on::<ToolCallFinished>(|actor, ctx| {
            actor.model.tool_call_finished(ctx.message());
            let changed = actor.model.changed();
            Reply::pending(async move { tell(changed).await })
        });
        // Kept for the request it is about, which follows it.
        recording.mutate_on_sync::<ContextNoted>(|actor, ctx| {
            actor.model.context_noted(ctx.message());
        });
        recording.mutate_on_sync::<FilesKnown>(|actor, ctx| {
            // It is the first turn that the record says it of.
            let files = || ctx.message().0.clone();
            actor.model.known_files.get_or_insert_with(files);
        });
        recording.mutate_on_sync::<SaidMeanwhile>(|actor, ctx| {
            let SaidMeanwhile { turn_id, said } = ctx.message().clone();
            actor.model.said.entry(turn_id).or_default().extend(said);
        });
        recording.mutate_on_sync::<Watch>(|actor, ctx| {
            actor.model.watcher = Some(ctx.message().watcher.clone());
        });
        // Asked through the same ordered path as the changes, so the answer
        // holds everything sent before the question.
        recording.mutate_on::<GetRunRecord>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let record = actor.model.snapshot();
            Reply::pending(async move { reply.send(record).await })
        });

        RunRecorder {
            actor: recording.start().await,
        }
    }
}

impl RunRecorder {
    /// The record so far. Callable at any time, including while a request is
    /// in flight and after a failure.
    ///
    /// # Errors
    ///
    /// When the recorder has already been finished or the runtime has shut
    /// down.
    pub async fn snapshot(&self) -> Result<RunRecord, ActonAIError> {
        self.actor.ask(GetRunRecord).await.map_err(|error| {
            ActonAIError::configuration(
                "record",
                format!("the run recorder is no longer running: {error}"),
            )
        })
    }

    /// Has `watcher` told each time the record changes.
    ///
    /// From here on the recorder sends `watcher` a [`RecordChanged`] after
    /// every request it is told of, every reply and every tool call, in the
    /// order they happened. That is how a run that may be killed leaves a
    /// record behind: the watcher keeps the latest one somewhere that
    /// outlives the process.
    ///
    /// Everything sent before [`finish`](Self::finish) returns has reached
    /// the watcher's mailbox by then, so a watcher that is then given the
    /// final record handles it last. One watcher at a time: a second call
    /// replaces the first.
    pub async fn watch(&self, watcher: &ActorHandle) {
        self.actor
            .send(Watch {
                watcher: watcher.clone(),
            })
            .await;
    }

    /// Takes the record and stops recording.
    ///
    /// Call it once the prompts it followed have returned. A recorder that
    /// is never finished keeps its record until the runtime shuts down.
    ///
    /// # Errors
    ///
    /// When the recorder has already been finished or the runtime has shut
    /// down.
    pub async fn finish(self) -> Result<RunRecord, ActonAIError> {
        let record = self.snapshot().await;
        if let Err(error) = self.actor.stop().await {
            tracing::debug!(%error, "the run recorder did not stop cleanly");
        }
        record
    }

    /// Notes what the model knew of its files when the turn began.
    pub(crate) async fn knew(&self, files: Vec<KnownFile>) {
        self.actor.send(FilesKnown(files)).await;
    }

    /// Notes a request the loop is about to send, with the `messages` that
    /// the provider's configured model is sent of it.
    pub(crate) async fn round_started(
        &self,
        turn_id: String,
        attempt: Attempt,
        request: &LLMRequest,
        messages: Vec<Message>,
        origin: &Origin,
        sampling: Option<SamplingParams>,
    ) {
        self.actor
            .send(RoundStarted {
                turn_id,
                agent: origin.agent.clone(),
                delegated_by: origin.delegated_by().map(ToString::to_string),
                api: attempt.api,
                location: attempt.location,
                provider: attempt.provider,
                dispatch: attempt.dispatch,
                images_left_out: attempt.images_left_out as u64,
                correlation_id: request.correlation_id.to_string(),
                messages: for_record(messages),
                tools: request.tools.clone().unwrap_or_default(),
                sampling,
                limits: attempt.limits,
                instead_of: attempt.instead_of,
                tool_choice: request.tool_choice.clone(),
            })
            .await;
    }

    /// Notes the model a request goes to, as the provider sends it, and what
    /// that model is sent when it is not what
    /// [`round_started`](Self::round_started) noted.
    pub(crate) async fn round_sent(
        &self,
        correlation_id: String,
        model: String,
        messages: Option<Vec<Message>>,
    ) {
        self.actor
            .send(RoundSent {
                correlation_id,
                model,
                messages: messages.map(for_record),
            })
            .await;
    }

    /// Notes what was done to a turn's history before its next request.
    pub(crate) async fn context_noted(&self, turn_id: String, note: ContextNote) {
        self.actor.send(ContextNoted { turn_id, note }).await;
    }

    /// Notes what the person said while the turn ran, which its next
    /// request carries.
    pub(crate) async fn added(&self, turn_id: String, said: Vec<String>) {
        self.actor.send(SaidMeanwhile { turn_id, said }).await;
    }

    /// Notes how a request ended.
    pub(crate) async fn round_finished(&self, finished: RoundFinished) {
        self.actor.send(finished).await;
    }

    /// Notes what a request had come to when its turn was stopped.
    pub(crate) async fn broken_off(&self, round: BrokenOff) {
        self.actor.send(round).await;
    }

    /// Notes a tool call, however it ended.
    pub(crate) async fn tool_call_finished(&self, finished: ToolCallFinished) {
        self.actor.send(finished).await;
    }
}

/// Where a request goes, and which try of its turn it is.
pub(crate) struct Attempt {
    /// The configured name of the provider.
    pub(crate) provider: String,
    /// The provider the turn is on, when this one stands in for it.
    pub(crate) instead_of: Option<String>,
    /// Which of OpenAI's APIs the request goes to, when it is one of them.
    pub(crate) api: Option<OpenAiApi>,
    /// Where the provider is, while the runtime has it.
    pub(crate) location: Option<ProviderLocation>,
    /// Its number within the turn, counting retries and failovers.
    pub(crate) dispatch: usize,
    /// How many images the request goes without.
    pub(crate) images_left_out: usize,
    /// What the turn holds the request to.
    pub(crate) limits: RoundLimits,
}

/// Messages as a record keeps them. Reasoning that goes back to a provider
/// is part of what it is sent. The items only that provider reads are
/// counted.
fn for_record(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        message.reasoning_state = message
            .reasoning_state
            .as_ref()
            .map(acton_llm::ReasoningState::for_record);
    }
    messages
}

/// A request goes out to a model.
#[acton_message]
struct RoundSent {
    correlation_id: String,
    model: String,
    /// What the model is sent, when it is not what was noted already.
    messages: Option<Vec<Message>>,
}

/// A request is about to be sent.
#[acton_message]
struct RoundStarted {
    turn_id: String,
    agent: Option<String>,
    delegated_by: Option<String>,
    provider: String,
    api: Option<OpenAiApi>,
    location: Option<ProviderLocation>,
    dispatch: usize,
    correlation_id: String,
    messages: Vec<Message>,
    tools: Vec<ToolDefinition>,
    sampling: Option<SamplingParams>,
    limits: RoundLimits,
    instead_of: Option<String>,
    tool_choice: Option<ToolChoice>,
    images_left_out: u64,
}

/// Something was measured of, or done to, a turn's history before its
/// next request.
#[acton_message]
struct ContextNoted {
    turn_id: String,
    note: ContextNote,
}

/// The person said something while a turn ran, and the turn took it in.
#[acton_message]
struct SaidMeanwhile {
    turn_id: String,
    said: Vec<String>,
}

/// What the loop says of a turn's history before a request.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ContextNote {
    /// How large the history is and how much room it has.
    Measured {
        history_tokens: u64,
        history_room: u64,
    },
    /// A summary took the place of older messages.
    Summarized(Summarized),
    /// Older messages were left out for lack of room.
    LeftOut(LeftOut),
}

/// A request ended, as the loop saw it.
#[acton_message]
pub(crate) struct RoundFinished {
    pub(crate) correlation_id: String,
    pub(crate) elapsed: Duration,
    /// The model that answered, when the provider said which.
    pub(crate) served_by: Option<String>,
    /// The model the provider is configured with.
    pub(crate) configured_model: String,
    pub(crate) end: RoundEnd,
}

/// A request that is let go of while its answer still arrives.
#[acton_message]
pub(crate) struct BrokenOff {
    pub(crate) correlation_id: String,
    /// What the model had written.
    pub(crate) text: String,
    pub(crate) tool_calls: Vec<ToolCall>,
}

/// How a request ended.
#[derive(Debug, Clone)]
pub(crate) enum RoundEnd {
    /// The provider answered, possibly with an error stop.
    Answered {
        text: String,
        tool_calls: Vec<ToolCall>,
        broken_call: Option<BrokenToolCall>,
        stop_reason: StopReason,
        usage: Usage,
        usage_incomplete: bool,
        error: Option<String>,
    },
    /// The request never produced an answer.
    Failed { error: String },
}

/// A tool call finished, as the loop saw it.
#[acton_message]
pub(crate) struct ToolCallFinished {
    pub(crate) turn_id: String,
    /// The agent that ran the turn, when one did.
    pub(crate) agent: Option<String>,
    /// The turn that delegated this one, when one did.
    pub(crate) delegated_by: Option<String>,
    /// The request that asked for the call.
    pub(crate) correlation_id: String,
    pub(crate) call: ToolCall,
    /// The arguments the tool ran with, when the gate let it run.
    pub(crate) arguments_run: Option<serde_json::Value>,
    pub(crate) decision: ToolDecision,
    pub(crate) decided_by: String,
    pub(crate) elapsed: Duration,
    pub(crate) result: ToolResult,
    /// What the model read in place of the result.
    pub(crate) in_words: Option<String>,
    /// What the person said, when the tool itself asked them.
    pub(crate) said: Option<PersonSaid>,
}

/// The record as it stands after a change. Sent to the actor a recorder
/// was told to keep informed with [`RunRecorder::watch`].
///
/// The record is whole each time, not a difference: the one that arrived
/// last replaces the ones before it. Its `meta` is empty, as it is on a
/// [`snapshot`](RunRecorder::snapshot).
#[acton_message]
pub struct RecordChanged {
    /// The record so far.
    pub record: RunRecord,
}

/// Names the actor to tell of each change.
#[acton_message]
struct Watch {
    watcher: ActorHandle,
}

/// Sends a change to the watcher, when there is one.
async fn tell(changed: Option<(ActorHandle, RecordChanged)>) {
    if let Some((watcher, changed)) = changed {
        watcher.send(changed).await;
    }
}

/// Asks for the record so far.
#[acton_message]
struct GetRunRecord;

impl Request for GetRunRecord {
    type Response = RunRecord;
}

/// What the model knew of its files when its turn began.
#[acton_message]
struct FilesKnown(Vec<KnownFile>);

/// The record's owner. Everything that changes it arrives as a message.
#[acton_actor(no_default)]
struct Recording {
    started: Instant,
    started_at: String,
    pricing: PricingTable,
    /// The messages of each turn's last request, to tell what is new in its
    /// next one. A run has more than one turn when an agent was delegated
    /// part of it.
    contexts: HashMap<String, Vec<Message>>,
    /// What was noted of each turn's history since its last request.
    noted: HashMap<String, RoundContext>,
    /// What the person has said in each turn since its last request.
    said: HashMap<String, Vec<String>>,
    tools: Vec<ToolDefinition>,
    sampling: Option<SamplingParams>,
    known_files: Option<Vec<KnownFile>>,
    rounds: Vec<RoundRecord>,
    tool_calls: Vec<ToolCallRecord>,
    /// Who is told of each change, if anyone.
    watcher: Option<ActorHandle>,
}

impl Default for Recording {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            started_at: now(),
            pricing: PricingTable::new(),
            contexts: HashMap::new(),
            noted: HashMap::new(),
            said: HashMap::new(),
            tools: Vec::new(),
            sampling: None,
            known_files: None,
            rounds: Vec::new(),
            tool_calls: Vec::new(),
            watcher: None,
        }
    }
}

impl Recording {
    /// The watcher and what to tell it, when anyone is watching. Nothing
    /// is copied when nobody is.
    fn changed(&self) -> Option<(ActorHandle, RecordChanged)> {
        self.watcher.clone().map(|watcher| {
            (
                watcher,
                RecordChanged {
                    record: self.snapshot(),
                },
            )
        })
    }

    fn context_noted(&mut self, noted: &ContextNoted) {
        let context = self.noted.entry(noted.turn_id.clone()).or_default();
        match noted.note {
            ContextNote::Measured {
                history_tokens,
                history_room,
            } => {
                context.history_tokens = Some(history_tokens);
                context.history_room = Some(history_room);
            }
            ContextNote::Summarized(summarized) => context.summarized = Some(summarized),
            ContextNote::LeftOut(left_out) => context.left_out = Some(left_out),
        }
    }

    fn round_started(&mut self, started: &RoundStarted) {
        let context = self.contexts.remove(&started.turn_id).unwrap_or_default();
        let carried = carried_from(&context, &started.messages);
        let added = started.messages[carried..].to_vec();
        self.contexts
            .insert(started.turn_id.clone(), started.messages.clone());

        for tool in &started.tools {
            if !self.tools.iter().any(|known| known.name == tool.name) {
                self.tools.push(tool.clone());
            }
        }
        if self.sampling.is_none() {
            self.sampling.clone_from(&started.sampling);
        }

        self.rounds.push(RoundRecord {
            index: self.rounds.len(),
            turn_id: started.turn_id.clone(),
            agent: started.agent.clone(),
            delegated_by: started.delegated_by.clone(),
            correlation_id: started.correlation_id.clone(),
            provider: started.provider.clone(),
            api: started.api,
            location: started.location.clone(),
            model: String::new(),
            dispatch: started.dispatch,
            started_at: now(),
            duration_ms: 0,
            messages_carried: carried,
            messages_added: added,
            said_meanwhile: self.said.remove(&started.turn_id).unwrap_or_default(),
            images_left_out: started.images_left_out,
            tools: started.tools.iter().map(|tool| tool.name.clone()).collect(),
            tool_choice: started.tool_choice.clone(),
            sampling: started.sampling.clone(),
            limits: Some(started.limits),
            instead_of: started.instead_of.clone(),
            context: self.noted.remove(&started.turn_id),
            text: String::new(),
            tool_calls: Vec::new(),
            broken_call: None,
            stop_reason: None,
            usage: Usage::default(),
            usage_incomplete: false,
            cost: None,
            error: None,
        });
    }

    fn round_sent(&mut self, sent: &RoundSent) {
        let Some(index) = self
            .rounds
            .iter()
            .rposition(|round| round.correlation_id == sent.correlation_id)
        else {
            return;
        };
        self.rounds[index].model.clone_from(&sent.model);
        let Some(messages) = &sent.messages else {
            return;
        };
        let turn_id = self.rounds[index].turn_id.clone();
        let before = messages_carried_by(&self.rounds[..index], &turn_id);
        let carried = carried_from(&before, messages);
        let round = &mut self.rounds[index];
        round.messages_carried = carried;
        round.messages_added = messages[carried..].to_vec();
        self.contexts.insert(turn_id, messages.clone());
    }

    fn round_finished(&mut self, finished: &RoundFinished) {
        let Some(round) = self
            .rounds
            .iter_mut()
            .rev()
            .find(|round| round.correlation_id == finished.correlation_id)
        else {
            return;
        };
        round.duration_ms = millis(finished.elapsed);
        if let Some(model) = &finished.served_by {
            round.model.clone_from(model);
        } else if round.model.is_empty() {
            round.model.clone_from(&finished.configured_model);
        }
        match &finished.end {
            RoundEnd::Answered {
                text,
                tool_calls,
                broken_call,
                stop_reason,
                usage,
                usage_incomplete,
                error,
            } => {
                round.text.clone_from(text);
                round.tool_calls.clone_from(tool_calls);
                round.broken_call.clone_from(broken_call);
                round.stop_reason = Some(*stop_reason);
                round.usage = *usage;
                round.usage_incomplete = *usage_incomplete;
                round.cost = if usage.is_empty() {
                    None
                } else {
                    self.pricing.cost_for(&round.provider, usage)
                };
                // A failure the provider gave up on arrives without its
                // cause, which went to the log. The round still has to say
                // that it failed.
                round.error = error.clone().or_else(|| {
                    (*stop_reason == StopReason::Error)
                        .then(|| "the request failed; the provider's log has the cause".to_string())
                });
            }
            RoundEnd::Failed { error } => {
                round.stop_reason = Some(StopReason::Error);
                round.error = Some(error.clone());
            }
        }
    }

    fn broken_off(&mut self, broken: &BrokenOff) {
        let mut open = self.rounds.iter_mut().rev();
        let round = open.find(|round| round.correlation_id == broken.correlation_id);
        // One that has ended meanwhile says more than this does.
        if let Some(round) = round.filter(|round| round.is_open()) {
            round.text.clone_from(&broken.text);
            round.tool_calls.clone_from(&broken.tool_calls);
        }
    }

    fn tool_call_finished(&mut self, finished: &ToolCallFinished) {
        let round = self
            .rounds
            .iter()
            .rposition(|round| round.correlation_id == finished.correlation_id);
        let started_at = chrono::Utc::now()
            - chrono::Duration::from_std(finished.elapsed)
                .unwrap_or_else(|_| chrono::Duration::zero());
        let (answered, words) = match finished.said.clone() {
            Some(PersonSaid::Yes) => (Some(DecidedBy::Person), None),
            Some(PersonSaid::No { words }) => (Some(DecidedBy::Declined), words),
            Some(PersonSaid::Nothing) => (Some(DecidedBy::Unanswered), None),
            Some(PersonSaid::NotAsked) => (Some(DecidedBy::Tool), None),
            None => (None, None),
        };
        self.tool_calls.push(ToolCallRecord {
            turn_id: finished.turn_id.clone(),
            agent: finished.agent.clone(),
            delegated_by: finished.delegated_by.clone(),
            round,
            id: finished.call.id.clone(),
            name: finished.call.name.clone(),
            arguments: finished.call.arguments.clone(),
            arguments_run: finished
                .arguments_run
                .clone()
                .filter(|run| *run != finished.call.arguments),
            decision: finished.decision,
            decided_by: finished.decided_by.clone(),
            answered,
            words,
            started_at: timestamp(started_at),
            duration_ms: millis(finished.elapsed),
            result: finished.result.clone(),
            in_words: finished.in_words.clone(),
        });
    }

    fn snapshot(&self) -> RunRecord {
        let mut usage = Usage::default();
        let mut cost: Option<CostBreakdown> = None;
        for round in &self.rounds {
            usage += round.usage;
            if let Some(round_cost) = round.cost {
                cost = Some(cost.map_or(round_cost, |total| total + round_cost));
            }
        }
        // A total that leaves out a request with no price, or one whose
        // tokens nobody knows, would understate the spend while looking
        // exact.
        let is_partial = self.rounds.iter().any(|round| {
            round.is_unreported() || (round.cost.is_none() && !round.usage.is_empty())
        });

        // The conversation is the caller's own. What an agent was delegated
        // is in the rounds, and reads there as its own conversation.
        let last = self
            .rounds
            .iter()
            .rfind(|round| round.delegated_by.is_none());
        let mut messages = last
            .and_then(|round| self.contexts.get(&round.turn_id))
            .cloned()
            .unwrap_or_default();
        if let Some(last) = last {
            if last.error.is_none() && (!last.text.is_empty() || !last.tool_calls.is_empty()) {
                let mut reply = Message::assistant(&last.text);
                if !last.tool_calls.is_empty() {
                    reply.tool_calls = Some(last.tool_calls.clone());
                }
                messages.push(reply);
            }
        }

        RunRecord {
            schema_version: RUN_RECORD_SCHEMA_VERSION,
            started_at: self.started_at.clone(),
            finished_at: now(),
            duration_ms: millis(self.started.elapsed()),
            meta: serde_json::Value::Null,
            usage,
            cost: if is_partial { None } else { cost },
            tools: self.tools.clone(),
            sampling: self.sampling.clone(),
            known_files: self.known_files.clone(),
            messages,
            rounds: self.rounds.clone(),
            tool_calls: self.tool_calls.clone(),
        }
    }
}

/// How many messages of `before` a request carries on with.
///
/// The request extends the last one, or it replaces it: a history that
/// compaction rewrote shares a prefix with the old one and nothing more, and
/// recording that prefix as "carried" would suggest the rest was still
/// there.
fn carried_from(before: &[Message], now: &[Message]) -> usize {
    if now.starts_with(before) {
        before.len()
    } else {
        0
    }
}

/// The messages the last request of a turn carried, rebuilt from all the
/// turn's requests. Empty when it has made none.
///
/// Each turn carries its own messages forward, and the requests of a
/// delegated turn sit between those of the turn that waits for it.
fn messages_carried_by(rounds: &[RoundRecord], turn_id: &str) -> Vec<Message> {
    let mut context: Vec<Message> = Vec::new();
    for round in rounds.iter().filter(|round| round.turn_id == turn_id) {
        context.truncate(round.messages_carried);
        context.extend(round.messages_added.iter().cloned());
    }
    context
}

/// Everything a run did, in the order it did it.
///
/// Serializes to plain JSON. See the [module documentation](self) for what
/// the contents imply about where the file may go.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RunRecord {
    /// The layout version, [`RUN_RECORD_SCHEMA_VERSION`].
    #[serde(rename = "schemaVersion")]
    pub schema_version: u32,
    /// When the recorder was created, RFC 3339 in UTC.
    pub started_at: String,
    /// When this snapshot was taken.
    pub finished_at: String,
    /// The time between the two.
    pub duration_ms: u64,
    /// Whatever the caller wants kept with the run. The recorder leaves it
    /// empty; set it on the snapshot before saving.
    ///
    /// The `acton-ai` CLI stores the command and job, how the run ended, and
    /// the provider, settings and configuration it ran under.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub meta: serde_json::Value,
    /// Tokens across every round.
    pub usage: Usage,
    /// What the run cost. Absent unless every round said what it used and
    /// could be priced; never a partial sum. A round that failed and reported
    /// no tokens is passed over.
    pub cost: Option<CostBreakdown>,
    /// Every tool the model was offered, with the schema it was shown.
    pub tools: Vec<ToolDefinition>,
    /// The sampling settings the first request was sent with, when it had
    /// any: the provider's configured defaults with the prompt's own laid
    /// over them. A later request can differ, for example after failing over
    /// to another provider, so each round carries its own.
    pub sampling: Option<SamplingParams>,
    /// What the model knew of the files when the turn began, where
    /// `write_file` has to have read what it replaces. `None` elsewhere, and
    /// in the records of earlier versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub known_files: Option<Vec<KnownFile>>,
    /// The conversation as the model last saw it, then its final reply.
    ///
    /// Each round's `messages_carried` and `messages_added` say exactly which
    /// messages its request held; this list is the convenient view for
    /// reading a run from top to bottom.
    pub messages: Vec<Message>,
    /// One entry per request sent to a provider, retries and failovers
    /// included. Requests an agent made for a task it was delegated are
    /// here too, each naming the turn that delegated it.
    pub rounds: Vec<RoundRecord>,
    /// One entry per tool call the model made, in the order they finished.
    pub tool_calls: Vec<ToolCallRecord>,
}

impl RunRecord {
    /// The reply the run ended on, or an empty string when the last request
    /// failed or the run never sent one.
    ///
    /// The run's own reply: what an agent answered to a task it was
    /// delegated is a tool result, not this.
    #[must_use]
    pub fn final_text(&self) -> &str {
        self.rounds
            .iter()
            .rfind(|round| round.delegated_by.is_none())
            .filter(|round| round.error.is_none())
            .map_or("", |round| round.text.as_str())
    }

    /// Whether what was said did not fit the model's window at some point,
    /// so that messages were left out or summarized.
    pub(crate) fn history_was_shortened(&self) -> bool {
        let contexts = self.rounds.iter().filter_map(|round| round.context);
        contexts
            .into_iter()
            .any(|context| context.left_out.is_some() || context.summarized.is_some())
    }

    /// The messages the request at `index` carried, rebuilt from the rounds
    /// before it. `None` when there is no such round.
    #[must_use]
    pub fn request_messages(&self, index: usize) -> Option<Vec<Message>> {
        let turn_id = &self.rounds.get(index)?.turn_id;
        Some(messages_carried_by(&self.rounds[..=index], turn_id))
    }
}

/// One request to a provider and its answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RoundRecord {
    /// Position in [`RunRecord::rounds`].
    pub index: usize,
    /// The turn the request belongs to.
    pub turn_id: String,
    /// The agent that ran the turn, by the name in its config. Absent when
    /// no agent did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The turn that delegated this one to the agent. Absent for the run's
    /// own turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegated_by: Option<String>,
    /// The request's own identity. Tool calls name it to say which round
    /// asked for them.
    pub correlation_id: String,
    /// The configured provider name the request went to.
    pub provider: String,
    /// The provider the turn is on, when the request went to one that stands
    /// in for it because it failed or could not be used. Absent when the
    /// request went to the turn's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instead_of: Option<String>,
    /// Which of OpenAI's two APIs the request went to. Absent for a provider
    /// that has only one, and in records written before this was kept, when
    /// it was always Chat Completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<OpenAiApi>,
    /// Where the request went. Absent in records written before this was
    /// kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<ProviderLocation>,
    /// The model the request went to, which a rate limit may have changed
    /// from the configured one to the provider's fallback. Empty while the
    /// request waits its turn.
    pub model: String,
    /// The request's number within its turn, counting retries and failovers.
    pub dispatch: usize,
    /// When the request was sent.
    pub started_at: String,
    /// How long until the answer was complete.
    pub duration_ms: u64,
    /// How many messages the request kept from the request before it. Zero
    /// on a first request and after compaction rewrote the history.
    pub messages_carried: usize,
    /// The messages the request added after those.
    pub messages_added: Vec<Message>,
    /// What the person said while the turn ran, when it went in before this
    /// request. The messages above hold it too, unless the history was
    /// shortened for the request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub said_meanwhile: Vec<String>,
    /// How many images the request went without because the provider had
    /// refused them. The messages above hold a text in the place of each.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub images_left_out: u64,
    /// The names of the tools offered with the request.
    pub tools: Vec<String>,
    /// The tool choice sent with the request, when one was.
    pub tool_choice: Option<ToolChoice>,
    /// The sampling settings sent with the request: the provider's
    /// configured defaults with the prompt's own laid over them. Absent when
    /// neither set anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingParams>,
    /// The limits the request's turn ran under. A turn takes them once, as
    /// it starts, so a setting changed while it runs is not in them. Absent
    /// in records written before this was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<RoundLimits>,
    /// What was measured of the turn's history before the request, and
    /// what was taken from it so that it fit. Absent when the provider's
    /// window is not known, and in records written before this was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<RoundContext>,
    /// The text the model wrote.
    pub text: String,
    /// The tool calls the model made.
    pub tool_calls: Vec<ToolCall>,
    /// A call whose arguments did not parse, with what arrived of them. It
    /// did not run. Most often the token limit cut it off, which
    /// [`error`](Self::error) says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broken_call: Option<BrokenToolCall>,
    /// Why the model stopped. Absent while the request is in flight, and when
    /// the run was stopped before the answer was complete.
    pub stop_reason: Option<StopReason>,
    /// Tokens the provider reported. All zeros means it reported nothing.
    pub usage: Usage,
    /// Whether the request used more tokens than [`usage`](Self::usage)
    /// says, as far as anybody can tell. It was sent and did not end as it
    /// should: the connection was lost, it took too long, or it was stopped.
    /// The provider may charge for it. A spending cap counts such a request
    /// by estimate, or at the most it can have cost.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub usage_incomplete: bool,
    /// What the request cost, when the provider is priced.
    pub cost: Option<CostBreakdown>,
    /// What went wrong, when the request failed. The provider's own words
    /// for a failure worth retrying; a plain statement otherwise.
    pub error: Option<String>,
}

impl RoundRecord {
    /// Whether the request has not ended, as far as the record knows.
    pub(crate) const fn is_open(&self) -> bool {
        self.stop_reason.is_none()
    }

    /// Whether the request used tokens, or may have, that nobody knows of.
    /// It broke off, or the provider reported none and the request did not
    /// fail. One that was stopped before its answer was complete is such a
    /// request, and so is one that failed only for a call that did not parse.
    pub(crate) fn is_unreported(&self) -> bool {
        let was_served = self.error.is_none() || self.broken_call.is_some();
        self.usage_incomplete || (was_served && self.usage.is_empty())
    }
}

/// The limits a turn holds one of its requests to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RoundLimits {
    /// The context window of the provider the request goes to, in tokens.
    /// Absent when the runtime holds its requests to none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_tokens: Option<u64>,
    /// Where that size came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window_from: Option<ContextWindowSource>,
    /// How many rounds the turn may take.
    pub max_tool_rounds: usize,
    /// How many rounds in a row it may repeat itself. 0 is no limit.
    pub max_repeated_rounds: usize,
    /// What the conversation's own window did to its history before the
    /// turn began. Absent when the conversation has none of its own: its
    /// history is then cut to the window above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<HistoryWindow>,
    /// Whether the conversation the turn is part of keeps the
    /// [tool work](crate::conversation::ConversationBuilder::keep_tool_rounds)
    /// of a turn for the turns after it. Absent when the prompt is part of
    /// no conversation, and in an older record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeps_tool_work: Option<bool>,
}

/// A window that a program gave one conversation, in place of the
/// runtime's.
///
/// It decides which of the earlier messages a turn is sent with. The turn
/// still holds its requests to the provider's window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum HistoryWindow {
    /// The history is cut to fit, by
    /// [`ConversationBuilder::context_window`](crate::conversation::ConversationBuilder::context_window).
    #[non_exhaustive]
    CutTo {
        /// The size of the window, in tokens.
        tokens: usize,
        /// How much of it is kept free for the reply.
        reserved_for_response: usize,
        /// What is dropped first.
        strategy: TruncationStrategy,
    },
    /// The whole history is sent, by
    /// [`ConversationBuilder::without_context_window`](crate::conversation::ConversationBuilder::without_context_window).
    Whole,
}

impl HistoryWindow {
    /// What a conversation with this window of its own does.
    #[must_use]
    pub fn of(own: Option<&ContextWindow>) -> Self {
        own.map_or(Self::Whole, |window| {
            let config = window.config();
            Self::CutTo {
                tokens: config.max_tokens,
                reserved_for_response: config.reserved_for_response,
                strategy: config.truncation_strategy,
            }
        })
    }
}

impl RoundLimits {
    /// These limits on rounds, and no context window.
    #[must_use]
    pub const fn new(max_tool_rounds: usize, max_repeated_rounds: usize) -> Self {
        Self {
            context_window_tokens: None,
            context_window_from: None,
            max_tool_rounds,
            max_repeated_rounds,
            history: None,
            keeps_tool_work: None,
        }
    }

    /// In a conversation that has a window of its own.
    #[must_use]
    pub const fn with_history(mut self, history: HistoryWindow) -> Self {
        self.history = Some(history);
        self
    }

    /// In a conversation that keeps a turn's tool work for the turns after
    /// it, or does not.
    #[must_use]
    pub const fn keeping_tool_work(mut self, keeps: bool) -> Self {
        self.keeps_tool_work = Some(keeps);
        self
    }

    /// Requests to a provider with this window.
    #[must_use]
    pub const fn in_window(mut self, tokens: u64, from: ContextWindowSource) -> Self {
        self.context_window_tokens = Some(tokens);
        self.context_window_from = Some(from);
        self
    }
}

/// A turn's history as a request found it: its size, its room, and what
/// was taken from it since the turn's request before.
///
/// All figures are estimates in tokens. They are the ones the loop acted
/// on, so they say why something was taken away even where a provider
/// would count differently.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RoundContext {
    /// Estimated tokens of the history, without its system messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_tokens: Option<u64>,
    /// Estimated tokens there is room for beside the system messages, the
    /// tools and the reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_room: Option<u64>,
    /// Set when a summary took the place of older messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summarized: Option<Summarized>,
    /// Set when older messages were left out with nothing in their place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_out: Option<LeftOut>,
}

/// Older messages a summary replaced. The model reads the summary and no
/// longer sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Summarized {
    /// Messages the summary replaced.
    pub messages: u64,
    /// Estimated tokens of the history before.
    pub tokens_before: u64,
    /// Estimated tokens of the history after.
    pub tokens_after: u64,
}

/// Messages left out of a request for lack of room. Nothing stands in for
/// them but a note that names the user's own earlier messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LeftOut {
    /// Messages in the history before it was shortened.
    pub messages_before: u64,
    /// Messages in the request that was sent.
    pub messages_after: u64,
    /// Estimated tokens of the history before it was shortened.
    pub tokens_before: u64,
    /// Estimated tokens the history had room for.
    pub tokens_available: u64,
    /// Tool results that were replaced by a line saying the output was
    /// dropped. Their calls are still in the request. Zero in records
    /// written before this was kept.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub results_replaced: u64,
    /// Rounds of tool work that were dropped whole: a request for calls
    /// together with its results. Nothing in the request stands for them.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub rounds_dropped: u64,
}

fn is_zero(number: &u64) -> bool {
    *number == 0
}

/// Whether a tool call was allowed to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDecision {
    /// The call ran.
    Approved,
    /// The call was stopped before it ran, or it was a question to the
    /// person, as a proposed setting is, and they did not say yes.
    Refused,
}

/// What came of a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResult {
    /// The tool returned this value.
    Ok(serde_json::Value),
    /// The tool ran and failed, or was refused, with this message.
    Error(String),
}

/// One tool call: what was asked, who decided, what happened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCallRecord {
    /// The turn the call belongs to.
    pub turn_id: String,
    /// The agent that ran the turn, by the name in its config. Absent when
    /// no agent did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The turn that delegated this one to the agent. Absent for the run's
    /// own turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegated_by: Option<String>,
    /// The index of the round that asked for the call.
    pub round: Option<usize>,
    /// The provider's id for the call.
    pub id: String,
    /// The tool the model named.
    pub name: String,
    /// The arguments the model proposed.
    pub arguments: serde_json::Value,
    /// The arguments the tool ran with, when an approval hook changed them.
    pub arguments_run: Option<serde_json::Value>,
    /// Whether the call ran.
    pub decision: ToolDecision,
    /// What made that decision: `no_policy`, `allowlist`, `callback` and so
    /// on, as the audit trail names them.
    pub decided_by: String,
    /// Who that was, where `decided_by` cannot say: a person, the approval
    /// mode or a tool approved in writing all are `callback` there. Kept by
    /// [`TurnRecords`], and absent from a record made without it, except for
    /// a call that was itself a question to the person: their answer to
    /// that is in every record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answered: Option<DecidedBy>,
    /// What the person said with their no, in their own words. Kept where
    /// [`answered`](Self::answered) is, and only with a no.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<String>,
    /// When the call was taken up, approval included.
    pub started_at: String,
    /// How long it took from then until its result was known.
    pub duration_ms: u64,
    /// The full result, as the model received it unless
    /// [`in_words`](Self::in_words) holds what it read instead.
    pub result: ToolResult,
    /// The text the model read in place of the result, for a tool that has
    /// one. See [`ToolExecutorTrait::in_words`](crate::tools::ToolExecutorTrait::in_words).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_words: Option<String>,
}

impl ToolCallRecord {
    /// Whether the call was refused because it needed a yes and there was
    /// nobody to give one.
    ///
    /// So are the calls that a job or an evaluation did not approve in
    /// writing. A person's no, an approval mode of `deny`, a rule of
    /// `[tool_policy]` and the no of a program's own approval hook are
    /// decisions, and not counted here.
    #[must_use]
    pub fn had_nobody_to_ask(&self) -> bool {
        self.decision == ToolDecision::Refused
            && match &self.result {
                ToolResult::Error(told) => crate::approval::refusal::is_for_want_of_a_yes(told),
                _ => self.answered == Some(DecidedBy::Unanswered),
            }
    }
}

fn now() -> String {
    timestamp(chrono::Utc::now())
}

fn timestamp(at: chrono::DateTime<chrono::Utc>) -> String {
    at.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn millis(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    //! The record's rules, on the model the actor owns. The actor itself is
    //! exercised by a real prompt in `tests/cli_record.rs`.

    use super::*;
    use crate::accounting::ModelPricing;

    impl Recording {
        /// Starts a round and returns the id its answer must carry.
        fn ask(&mut self, provider: &str, messages: &[Message]) -> String {
            let correlation_id = format!("request-{}", self.rounds.len());
            self.round_started(&RoundStarted {
                turn_id: "turn".to_string(),
                agent: None,
                delegated_by: None,
                api: None,
                location: None,
                provider: provider.to_string(),
                dispatch: self.rounds.len() + 1,
                correlation_id: correlation_id.clone(),
                messages: messages.to_vec(),
                tools: Vec::new(),
                sampling: None,
                limits: RoundLimits::new(10, 3),
                instead_of: None,
                tool_choice: None,
                images_left_out: 0,
            });
            correlation_id
        }

        fn answer(&mut self, correlation_id: &str, text: &str, usage: Usage) {
            self.round_finished(&RoundFinished {
                correlation_id: correlation_id.to_string(),
                elapsed: Duration::from_millis(5),
                served_by: Some("m".to_string()),
                configured_model: String::new(),
                end: RoundEnd::Answered {
                    text: text.to_string(),
                    tool_calls: Vec::new(),
                    broken_call: None,
                    stop_reason: StopReason::EndTurn,
                    usage,
                    usage_incomplete: false,
                    error: None,
                },
            });
        }
    }

    #[test]
    fn what_was_taken_from_a_history_is_kept_with_the_request_that_followed() {
        let mut recording = Recording::default();
        let note = |recording: &mut Recording, turn: &str, note| {
            recording.context_noted(&ContextNoted {
                turn_id: turn.to_string(),
                note,
            });
        };
        let one = recording.ask("p", &[Message::user("hello")]);
        recording.answer(&one, "hi", tokens(1, 1));
        assert_eq!(recording.rounds[0].context, None);

        note(
            &mut recording,
            "turn",
            ContextNote::Summarized(Summarized {
                messages: 14,
                tokens_before: 9_100,
                tokens_after: 2_300,
            }),
        );
        note(
            &mut recording,
            "turn",
            ContextNote::Measured {
                history_tokens: 2_300,
                history_room: 8_000,
            },
        );
        // Another turn's history is not this one's.
        note(
            &mut recording,
            "another",
            ContextNote::LeftOut(LeftOut {
                messages_before: 9,
                messages_after: 4,
                tokens_before: 900,
                tokens_available: 400,
                results_replaced: 0,
                rounds_dropped: 0,
            }),
        );
        recording.ask("p", &[Message::user("summary")]);
        recording.ask("p", &[Message::user("summary"), Message::user("more")]);

        let record = recording.snapshot();
        let context = record.rounds[1].context.expect("the notes are kept");
        assert_eq!(context.history_tokens, Some(2_300));
        assert_eq!(context.history_room, Some(8_000));
        assert_eq!(context.summarized.map(|s| s.messages), Some(14));
        assert_eq!(context.left_out, None);
        // A note is about one request, not the ones after it.
        assert_eq!(record.rounds[2].context, None);

        let written = serde_json::to_value(&record.rounds[0]).expect("a round is JSON");
        assert!(written.get("context").is_none(), "{written}");
        let read: RoundRecord = serde_json::from_value(written).expect("an older round is read");
        assert_eq!(read.context, None);
    }

    fn tokens(input: u64, output: u64) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            ..Usage::default()
        }
    }

    #[test]
    fn a_request_that_extends_the_last_one_records_only_what_is_new() {
        let mut recording = Recording::default();
        let first = vec![Message::system("s"), Message::user("u")];
        let mut second = first.clone();
        second.push(Message::assistant("a"));
        second.push(Message::user("again"));

        let one = recording.ask("p", &first);
        recording.answer(&one, "a", Usage::default());
        let two = recording.ask("p", &second);
        recording.answer(&two, "b", Usage::default());

        let record = recording.snapshot();
        assert_eq!(record.rounds[0].messages_carried, 0);
        assert_eq!(record.rounds[0].messages_added, first);
        assert_eq!(record.rounds[1].messages_carried, 2);
        assert_eq!(record.rounds[1].messages_added, second[2..]);
        assert_eq!(record.request_messages(1), Some(second.clone()));
        // The last request, then the reply to it.
        assert_eq!(record.messages.len(), 5);
        assert_eq!(record.messages[4].content, "b");
    }

    #[test]
    fn a_rewritten_history_is_recorded_whole() {
        let mut recording = Recording::default();
        let long = vec![
            Message::system("s"),
            Message::user("one"),
            Message::assistant("two"),
            Message::user("three"),
        ];
        // What compaction leaves: the same opening, a summary where the
        // middle was.
        let compacted = vec![
            Message::system("s"),
            Message::user("summary of one and two"),
            Message::user("three"),
        ];

        let one = recording.ask("p", &long);
        recording.answer(&one, "x", Usage::default());
        let two = recording.ask("p", &compacted);
        recording.answer(&two, "y", Usage::default());

        let record = recording.snapshot();
        assert_eq!(record.rounds[1].messages_carried, 0);
        assert_eq!(record.rounds[1].messages_added, compacted);
        assert_eq!(record.request_messages(1), Some(compacted));
    }

    #[test]
    fn a_retry_of_the_same_request_adds_nothing() {
        let mut recording = Recording::default();
        let messages = vec![Message::user("u")];
        let one = recording.ask("p", &messages);
        recording.round_finished(&RoundFinished {
            correlation_id: one,
            elapsed: Duration::from_millis(1),
            served_by: Some("m".to_string()),
            configured_model: String::new(),
            end: RoundEnd::Failed {
                error: "connection reset".to_string(),
            },
        });
        let two = recording.ask("p", &messages);
        recording.answer(&two, "ok", Usage::default());

        let record = recording.snapshot();
        assert_eq!(record.rounds[0].error.as_deref(), Some("connection reset"));
        assert_eq!(record.rounds[0].stop_reason, Some(StopReason::Error));
        assert_eq!(record.rounds[1].messages_carried, 1);
        assert!(record.rounds[1].messages_added.is_empty());
        assert_eq!(record.final_text(), "ok");
    }

    #[test]
    fn cost_is_a_whole_sum_or_absent() {
        let mut recording = Recording::default();
        recording
            .pricing
            .insert("priced", ModelPricing::from_dollars_per_mtok(1.0, 2.0));

        let one = recording.ask("priced", &[Message::user("u")]);
        recording.answer(&one, "a", tokens(1_000_000, 500_000));
        let priced = recording.snapshot();
        assert_eq!(priced.cost.expect("priced").total_microusd, 2_000_000);
        assert_eq!(priced.usage.input_tokens, 1_000_000);

        // One round on a provider nobody priced: the total would be wrong,
        // so there is no total.
        let two = recording.ask("free", &[Message::user("u")]);
        recording.answer(&two, "b", tokens(10, 10));
        let mixed = recording.snapshot();
        assert!(mixed.rounds[0].cost.is_some());
        assert_eq!(mixed.rounds[1].cost, None);
        assert_eq!(mixed.cost, None);
        assert_eq!(mixed.usage.input_tokens, 1_000_010);
    }

    #[test]
    fn a_request_that_reported_no_tokens_leaves_the_cost_open() {
        let mut recording = Recording::default();
        recording
            .pricing
            .insert("p", ModelPricing::from_dollars_per_mtok(1.0, 2.0));
        let messages = [Message::user("u")];
        let one = recording.ask("p", &messages);
        recording.answer(&one, "a", tokens(1_000_000, 500_000));

        // One that failed and reported nothing is passed over.
        let failed = recording.ask("p", &messages);
        recording.round_finished(&RoundFinished {
            correlation_id: failed,
            elapsed: Duration::from_millis(1),
            served_by: None,
            configured_model: String::new(),
            end: RoundEnd::Failed {
                error: "connection reset".to_string(),
            },
        });
        let whole = recording.snapshot();
        assert_eq!(whole.cost.expect("known").total_microusd, 2_000_000);

        let two = recording.ask("p", &messages);
        let under_way = recording.snapshot();
        assert_eq!(under_way.cost, None, "nobody knows what it uses");
        recording.answer(&two, "b", Usage::default());
        let record = recording.snapshot();
        assert_eq!(record.cost, None);
        let receipt = TurnReceipt::of(&crate::types::TurnId::new(), &record);
        assert_eq!(receipt.cost_microusd, None);
        assert_eq!(receipt.at_least_microusd, Some(2_000_000));
        assert_eq!((receipt.unreported, receipt.requests), (1, 3));
    }

    #[test]
    fn a_tool_call_names_its_round_and_keeps_rewritten_arguments_apart() {
        let mut recording = Recording::default();
        let correlation = recording.ask("p", &[Message::user("u")]);
        recording.answer(&correlation, "", Usage::default());

        let call = ToolCall {
            id: "call_1".to_string(),
            name: "bash".to_string(),
            arguments: serde_json::json!({ "command": "rm -rf build" }),
        };
        let rewritten = serde_json::json!({ "command": "rm -rf ./build" });
        for arguments_run in [call.arguments.clone(), rewritten.clone()] {
            recording.tool_call_finished(&ToolCallFinished {
                turn_id: "turn".to_string(),
                agent: None,
                delegated_by: None,
                correlation_id: correlation.clone(),
                call: call.clone(),
                arguments_run: Some(arguments_run),
                decision: ToolDecision::Approved,
                decided_by: "callback".to_string(),
                elapsed: Duration::from_millis(40),
                result: ToolResult::Ok(serde_json::json!({ "exit_code": 0 })),
                in_words: None,
                said: None,
            });
        }

        let record = recording.snapshot();
        assert_eq!(record.tool_calls[0].round, Some(0));
        assert_eq!(record.tool_calls[0].arguments_run, None);
        assert_eq!(record.tool_calls[1].arguments_run, Some(rewritten));
        assert_eq!(record.tool_calls[1].duration_ms, 40);
    }
}
