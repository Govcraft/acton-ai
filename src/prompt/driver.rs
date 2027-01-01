//! Carries out what the turn's state machine decides.
//!
//! [`TurnDriver`] holds every actor handle, callback, and executor a turn
//! needs. It performs each [`Command`] and reports the outcome as an
//! [`Event`]; which command comes next is [`TurnMachine`]'s decision alone.

use super::caller::Line;
use super::collector::{run_stream_round, RecordedRequest};
use super::kept::Kept;
use super::machine::{Command, CompactionPass, Event, Notice, Unserved};
use super::tool_call::{Tool, ToolStep};
use super::{
    check_budget, reserve_budget, CompactionGate, Origin, RoomWait, RoundResult, ToolSpec,
};
use crate::accounting::Books;
use crate::checkpoint::{CheckpointSink, TurnFingerprint};
use crate::config::tool::Asker;
use crate::conversation::{Added, AddedMessage};
use crate::error::{ActonAIError, ProviderFault};
use crate::facade::ActonAI;
use crate::llm::{CheckHealth, FailoverEvent, ProviderHealth, SamplingParams};
use crate::messages::{
    LLMRequest, Message, PlanUpdated, StopReason, ToolCall, ToolChoice, ToolDefinition,
    TurnLifecycle, Usage,
};
use crate::policy::{ToolPolicy, TurnCounts};
use crate::record::{ContextNote, LeftOut, Summarized};
use crate::remedy::Remedy;
use crate::telemetry::metrics;
use crate::telemetry::spans::TurnSpan;
use crate::types::{AgentId, ConversationId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Everything one turn reaches outside itself for.
///
/// Travels with the work: each step takes it, uses it, and hands it back with
/// the outcome.
pub(super) struct TurnDriver {
    pub(super) runtime: ActonAI,
    pub(super) turn: TurnSpan,
    pub(super) turn_id: TurnId,
    pub(super) conversation_id: Option<ConversationId>,
    /// The providers by configured name, in the order the machine tries them.
    /// The first is the caller's own.
    pub(super) candidates: Vec<(String, ActorHandle)>,
    /// `None` when nothing is capped.
    pub(super) books: Option<Books>,
    pub(super) policy: Option<ToolPolicy>,
    pub(super) audit: Option<(ActorHandle, crate::audit::AuditConfig)>,
    /// Where audit entries read their timestamps.
    pub(super) time: crate::clock::TimeSource,
    /// `None` when this runtime does not compact.
    pub(super) compaction: Option<CompactionGate>,
    pub(super) checkpoint: CheckpointSink,
    pub(super) fingerprint: TurnFingerprint,
    /// Where the caller hears about progress.
    pub(super) line: Line,
    pub(super) tools: Vec<ToolSpec>,
    /// How long one tool may run.
    pub(super) tool_timeout: Option<Duration>,
    /// What the model is offered, which the policy may have narrowed.
    pub(super) tool_definitions: Vec<ToolDefinition>,
    pub(super) sampling: Option<SamplingParams>,
    /// Calls let through so far, for the policy's per-turn caps.
    pub(super) counts: TurnCounts,
    /// Whether this turn continues an earlier attempt.
    pub(super) resumed: bool,
    /// The caller's full record of the turn, when it asked for one.
    pub(super) recorder: Option<crate::record::RunRecorder>,
    /// Where the files its tools change are kept, when a front end keeps them.
    pub(super) files: Option<crate::kept_files::TurnFiles>,
    /// What the model knows of the files that `write_file` may replace.
    pub(super) known: Option<super::KnownToTools>,
    /// The limits the turn started with, for its record: what it holds each
    /// provider it can go to.
    pub(super) limits: HashMap<String, crate::record::RoundLimits>,
    /// Where the turn says what its tool work leaves for a history.
    pub(super) kept: Option<super::kept::Keeper>,
    /// Whether each kept call is named with an id of ours.
    pub(super) keeps_rounds: bool,
    /// Who to ask, between two rounds, what the person has said meanwhile.
    pub(super) add_from: Option<Asker>,
    /// The agent running the turn and the call that delegated it, if any.
    pub(super) origin: Origin,
}

/// What came of a command.
pub(super) enum Done {
    Event(Box<Event>),
    /// Nothing yet: the turn is to wait this long first.
    Rest(Duration),
    /// Nothing yet: the turn is to make the call at this position first.
    Call(usize, Box<ToolStep>),
    /// Nothing yet: the turn is to ask what the person has said first.
    Ask(Asker),
    /// Nothing at all: the turn waits for the calls it is making.
    Nothing,
}

impl TurnDriver {
    /// Announces each notice, in order.
    pub(super) async fn publish(&self, notices: Vec<Notice>) {
        for notice in notices {
            self.announce(notice).await;
        }
    }

    /// Keeps a note about the turn's history with the run's record, when
    /// one is kept. It reaches the recorder before the request it is about.
    async fn note(&self, note: ContextNote) {
        if let Some(recorder) = &self.recorder {
            recorder.context_noted(self.turn_id.to_string(), note).await;
        }
    }

    async fn announce(&self, notice: Notice) {
        match notice {
            Notice::Compacted(outcome) => {
                self.note(ContextNote::Summarized(Summarized {
                    messages: outcome.messages_elided as u64,
                    tokens_before: outcome.tokens_before as u64,
                    tokens_after: outcome.tokens_after as u64,
                }))
                .await;
                self.runtime
                    .runtime()
                    .broker()
                    .broadcast(TurnLifecycle::ContextCompacted {
                        turn_id: self.turn_id.clone(),
                        tokens_before: outcome.tokens_before as u64,
                        tokens_after: outcome.tokens_after as u64,
                        messages_elided: outcome.messages_elided as u64,
                    })
                    .await;
            }
            Notice::Measured {
                history_tokens,
                history_room,
            } => {
                self.note(ContextNote::Measured {
                    history_tokens: history_tokens as u64,
                    history_room: history_room as u64,
                })
                .await;
                self.runtime
                    .runtime()
                    .broker()
                    .broadcast(TurnLifecycle::ContextMeasured {
                        turn_id: self.turn_id.clone(),
                        history_tokens: history_tokens as u64,
                        history_room: history_room as u64,
                    })
                    .await;
            }
            Notice::Trimmed {
                tokens_before,
                tokens_available,
                messages_before,
                messages_after,
                given_up,
            } => {
                self.note(ContextNote::LeftOut(LeftOut {
                    messages_before: messages_before as u64,
                    messages_after: messages_after as u64,
                    tokens_before: tokens_before as u64,
                    tokens_available: tokens_available as u64,
                    results_replaced: given_up.results_replaced as u64,
                    rounds_dropped: given_up.rounds_dropped as u64,
                }))
                .await;
                self.runtime
                    .runtime()
                    .broker()
                    .broadcast(TurnLifecycle::ContextTrimmed {
                        turn_id: self.turn_id.clone(),
                        tokens_before: tokens_before as u64,
                        tokens_available: tokens_available as u64,
                        messages_before: messages_before as u64,
                        messages_after: messages_after as u64,
                    })
                    .await;
            }
            Notice::FailedOver { from, to } => {
                self.runtime
                    .runtime()
                    .broker()
                    .broadcast(FailoverEvent::FailedOver { from, to })
                    .await;
            }
            Notice::PlanUpdated {
                correlation_id,
                tool_call_id,
                plan,
            } => {
                self.candidates[0]
                    .1
                    .broadcast(PlanUpdated {
                        turn_id: self.turn_id.clone(),
                        correlation_id,
                        tool_call_id,
                        plan,
                    })
                    .await;
            }
            // Whoever keeps the history reads this once the turn is over.
            // Gone already when the turn was dropped, and then it is not
            // waited for.
            Notice::Kept(kept) => {
                if let Some(keeper) = &self.kept {
                    let _ = keeper.send(kept);
                }
            }
            Notice::TookIn(added) => self.took_in(added).await,
            Notice::Repeating { repeats, left } => {
                self.runtime
                    .runtime()
                    .broker()
                    .broadcast(TurnLifecycle::RoundsRepeating {
                        turn_id: self.turn_id.clone(),
                        repeated_rounds: repeats as u64,
                        left: left as u64,
                    })
                    .await;
            }
            // The earlier attempt died before it could record this call, so
            // this is the only place the audit trail can account for it.
            Notice::LeftUncertain {
                correlation_id,
                call,
                feedback,
            } => {
                self.tool_step(correlation_id, call)
                    .record_uncertain(&feedback)
                    .await;
            }
        }
    }

    /// Says that what the person said is in the turn now.
    ///
    /// The history's keeper hears of it first, and without a pause. One
    /// that has gone means the turn is over for its caller: then nobody is
    /// told, and the messages stay where they are.
    async fn took_in(&self, added: Vec<AddedMessage>) {
        if let Some(keeper) = &self.kept {
            if keeper.send(Kept::Said(added.clone())).is_err() {
                return;
            }
        }
        // On a task of its own, begun before anything is waited for: a turn
        // stopped from here on has still said it.
        let told = self
            .add_from
            .as_ref()
            .and_then(Asker::current)
            .map(|asker| {
                let added = Added {
                    turn_id: self.turn_id.clone(),
                    messages: added.clone(),
                };
                asker.clone().tracker().spawn(async move {
                    asker.send(added).await;
                })
            });
        if let Some(recorder) = &self.recorder {
            let said = added
                .iter()
                .map(|added| added.content.to_transcript().into_owned());
            recorder
                .added(self.turn_id.to_string(), said.collect())
                .await;
        }
        if let Some(told) = told {
            let _ = told.await;
        }
    }

    /// Whether the budget lets any of the turn's providers take another
    /// request.
    async fn can_go_on(&self) -> bool {
        let Some(books) = &self.books else {
            return true;
        };
        let providers = self.candidates.iter();
        let asked = providers.map(|(name, _)| check_budget(books, name));
        let answers = futures::future::join_all(asked).await;
        answers.iter().any(Result::is_ok)
    }

    pub(super) async fn perform(&mut self, command: Command) -> Done {
        let event = match command {
            Command::Compact { messages, request } => {
                Event::Compacted(self.compact(&messages, request.as_ref()).await)
            }
            Command::Admit { candidate } => match self.admit(candidate).await {
                Ok(()) => Event::Admitted,
                Err(why) => Event::Unserved(why),
            },
            Command::Dispatch {
                candidate,
                dispatch,
                messages,
                tool_choice,
                reply_limit,
                images_left_out,
            } => {
                let provider = self.candidates[candidate].0.clone();
                let running = self.runtime.inner.roster.get(&provider);
                let attempt = crate::record::Attempt {
                    instead_of: Some(&self.candidates[0].0)
                        .filter(|own| **own != provider)
                        .cloned(),
                    api: running.as_ref().and_then(|one| one.facts.api),
                    location: running.map(|one| one.facts.location.clone()),
                    dispatch,
                    limits: self.limits[&provider],
                    images_left_out,
                    provider,
                };
                self.dispatch(candidate, attempt, messages, tool_choice, reply_limit)
                    .await
            }
            Command::BackOff(delay) => return Done::Rest(delay),
            Command::RunTool {
                position,
                correlation_id,
                call,
                sent_before,
            } => {
                let mut step = self.tool_step(correlation_id, call);
                step.sent_before = sent_before;
                step.pass = self
                    .kept
                    .clone()
                    .map(|keeper| super::kept::Pass { keeper, position });
                return Done::Call(position, Box::new(step));
            }
            Command::AskForMessages => match self.add_from.clone() {
                Some(asker) if self.can_go_on().await => return Done::Ask(asker),
                _ => Event::Heard(Vec::new()),
            },
            Command::SaveProgress(progress) => saved(
                self.checkpoint
                    .record_progress(self.conversation_id.as_ref(), &self.fingerprint, *progress)
                    .await,
            ),
            Command::SaveAnswer(progress, answer) => saved(
                self.checkpoint
                    .record_completion(
                        self.conversation_id.as_ref(),
                        &self.fingerprint,
                        *progress,
                        *answer,
                    )
                    .await,
            ),
        };
        Done::Event(Box::new(event))
    }

    async fn compact(&mut self, messages: &[Message], request: Option<&Message>) -> CompactionPass {
        match &mut self.compaction {
            Some(gate) => {
                gate.apply(
                    &self.runtime.inner.stream_collector,
                    &self.turn_id,
                    messages,
                    request,
                )
                .await
            }
            None => CompactionPass::default(),
        }
    }

    /// Asks the provider's circuit breaker and the budget.
    async fn admit(&self, candidate: usize) -> Result<(), Unserved> {
        let (name, handle) = &self.candidates[candidate];

        // The breaker matters only when there is another provider to try. On
        // its own, the provider refuses the request itself.
        if self.candidates.len() > 1 {
            match handle.ask(CheckHealth).await {
                Ok(ProviderHealth::Open { remaining }) => {
                    return Err(Unserved::Unavailable {
                        reason: format!("circuit open for another {}s", remaining.as_secs()),
                        remedy: Some(Remedy::TryAgain {
                            after: Some(remaining),
                        }),
                        fault: Some(ProviderFault::LeftAlone(remaining)),
                    });
                }
                Ok(_) => {}
                Err(error) => {
                    return Err(Unserved::Unavailable {
                        reason: format!(
                            "could not reach the provider to check its circuit: {error}"
                        ),
                        remedy: None,
                        fault: None,
                    });
                }
            }
        }

        if let Some(books) = &self.books {
            check_budget(books, name)
                .await
                .map_err(Unserved::Rejected)?;
        }
        Ok(())
    }

    /// Sends one request and measures it: one span and one latency sample per
    /// request, whether it is a first attempt, a retry, or a failover.
    async fn dispatch(
        &mut self,
        candidate: usize,
        attempt: crate::record::Attempt,
        mut messages: Vec<Message>,
        tool_choice: Option<ToolChoice>,
        reply_limit: Option<usize>,
    ) -> Event {
        let (name, handle) = &self.candidates[candidate];
        // A history can hold the reasoning of a model that answered before a
        // failover or before the person chose another. It is for that model.
        // What the provider's fallback model wrote stays in, because a rate
        // limit may send the request there: the client takes out what is not
        // for its own model.
        let running = self.runtime.inner.roster.get(name);
        let facts = running.as_ref().map(|one| &one.facts);
        if let Some(facts) = facts {
            for message in &mut messages {
                message
                    .reasoning_state
                    .take_if(|state| !facts.takes_reasoning(state));
            }
        }
        let configured_model = running.as_ref().map_or("", |one| one.model.as_str());
        // Never reused: a retry or a second provider is a separate request.
        let correlation_id = CorrelationId::new();
        let agent_id = AgentId::new();
        let request = LLMRequest {
            correlation_id: correlation_id.clone(),
            agent_id: agent_id.clone(),
            messages,
            tools: (!self.tool_definitions.is_empty()).then(|| self.tool_definitions.clone()),
            sampling: self.sampling.clone(),
            tool_choice,
            max_tokens: reply_limit.map(|limit| u32::try_from(limit).unwrap_or(u32::MAX)),
            // A kept call is named once, as it arrives, and never again.
            own_call_ids: self.keeps_rounds,
            // Of the limits the turn began with, which its history is cut to.
            context_window: self
                .limits
                .get(name)
                .and_then(|limits| limits.context_window_tokens)
                .and_then(|tokens| usize::try_from(tokens).ok()),
        };

        // The most this request can cost is set aside before it is sent. A
        // refusal here costs nothing and is not a round: nothing has been
        // sent or recorded.
        let hold = match &self.books {
            Some(books) => {
                let room = RoomWait::of(&self.origin, &self.turn_id, &self.runtime);
                match reserve_budget(books, name, configured_model, &request, room.as_ref()).await {
                    Ok(hold) => Some(hold),
                    Err(refused) => return Event::Unserved(Unserved::Rejected(refused)),
                }
            }
            None => None,
        };

        let span = self.turn.round(
            name,
            &correlation_id.to_string(),
            &agent_id.to_string(),
            attempt.dispatch,
        );

        let mut noted = None;
        if let Some(recorder) = &self.recorder {
            let expected_model = configured_model;
            // The record holds what is sent, so it holds the reasoning for
            // the model that serves. That is the configured one until the
            // provider says otherwise.
            let messages = match facts {
                Some(facts) => facts.messages_for(expected_model, request.messages.clone()),
                None => request.messages.clone(),
            };
            noted = Some(RecordedRequest {
                recorder,
                provider: facts,
                correlation_id: correlation_id.clone(),
                noted_for: expected_model.to_string(),
                messages: request.messages.clone(),
            });
            recorder
                .round_started(
                    self.turn_id.to_string(),
                    attempt,
                    &request,
                    messages,
                    &self.origin,
                    self.runtime.sampling_sent(name, request.sampling.as_ref()),
                )
                .await;
        }

        let started = std::time::Instant::now();
        let result = run_stream_round(
            &self.runtime.inner.stream_collector,
            handle,
            request,
            &self.turn_id,
            Some(&self.line),
            hold,
            noted,
        )
        .await;
        let elapsed = started.elapsed().as_secs_f64();

        // The model that served, which a rate limit may have changed from the
        // configured one. Unknown when the request never reached a provider.
        let (usage, stop_reason, model) = match &result {
            Ok(RoundResult {
                usage,
                stop_reason,
                model,
                ..
            }) if !model.is_empty() => (*usage, *stop_reason, model.as_str()),
            Ok(round) => (round.usage, round.stop_reason, configured_model),
            Err(_) => (Usage::default(), StopReason::Error, configured_model),
        };
        let outcome = if stop_reason == StopReason::Error {
            metrics::OUTCOME_ERROR
        } else {
            metrics::OUTCOME_OK
        };
        metrics::record_request_duration(name, model, outcome, elapsed);
        span.finish(&usage, stop_reason, outcome, model);
        if let Some(recorder) = &self.recorder {
            let end = match &result {
                Ok(round) => crate::record::RoundEnd::Answered {
                    text: round.text.clone(),
                    tool_calls: round.tool_calls.clone(),
                    broken_call: round.broken_call.clone(),
                    stop_reason: round.stop_reason,
                    usage: round.usage,
                    usage_incomplete: round.usage_incomplete,
                    error: round
                        .transient_error
                        .clone()
                        .or_else(|| round.failure_reason.clone()),
                },
                Err(error) => crate::record::RoundEnd::Failed {
                    error: error.to_string(),
                },
            };
            recorder
                .round_finished(crate::record::RoundFinished {
                    correlation_id: correlation_id.to_string(),
                    elapsed: started.elapsed(),
                    served_by: result
                        .as_ref()
                        .ok()
                        .map(|round| round.model.clone())
                        .filter(|model| !model.is_empty()),
                    configured_model: configured_model.to_string(),
                    end,
                })
                .await;
        }

        match result {
            Ok(result) => Event::RoundEnded {
                correlation_id,
                result: Box::new(result),
            },
            Err(error) => Event::Unserved(Unserved::Rejected(error)),
        }
    }

    fn tool_step(&self, correlation_id: CorrelationId, call: ToolCall) -> ToolStep {
        let tool = self
            .tools
            .iter()
            .find(|spec| spec.definition.name == call.name)
            .map(|spec| Tool {
                executor: Arc::clone(&spec.executor),
                idempotent: spec.definition.idempotent,
            });
        // An agent's own limit stands in for the general one: a task is a
        // whole turn, not one operation.
        let timeout = match tool.as_ref().and_then(|tool| tool.executor.delegate()) {
            Some(delegate) => delegate.time_limit(),
            // A person takes as long as they take to answer a question.
            None if tool
                .as_ref()
                .is_some_and(|tool| tool.executor.waits_for_person(&call.arguments)) =>
            {
                None
            }
            None => self.tool_timeout,
        };
        ToolStep {
            call,
            tool,
            timeout,
            broadcaster: self.candidates[0].1.clone(),
            span: self.turn.clone(),
            turn_id: self.turn_id.clone(),
            correlation_id,
            conversation_id: self.conversation_id.clone(),
            line: self.line.clone(),
            policy: self.policy.clone(),
            counts: self.counts.clone(),
            keeper: None,
            audit: self.audit.clone(),
            time: self.time.clone(),
            resumed: self.resumed,
            started: Instant::now(),
            recorder: self.recorder.clone(),
            files: self.files.clone(),
            known: self.known.clone(),
            origin: self.origin.clone(),
            sent_before: None,
            refused_before: None,
            pass: None,
        }
    }
}

fn saved(result: Result<(), ActonAIError>) -> Event {
    match result {
        Ok(()) => Event::Saved,
        Err(error) => Event::SaveFailed(error),
    }
}
