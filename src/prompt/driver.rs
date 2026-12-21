//! Carries out what the turn's state machine decides.
//!
//! [`TurnDriver`] holds every actor handle, callback, and executor a turn
//! needs. It performs each [`Command`] and reports the outcome as an
//! [`Event`]; which command comes next is [`TurnMachine`]'s decision alone.

use super::caller::Line;
use super::collector::run_stream_round;
use super::machine::{Command, CompactionPass, Event, Notice, Unserved};
use super::{check_budget, CompactionGate, RoundResult, ToolSpec, ToolStep};
use crate::checkpoint::{CheckpointSink, TurnFingerprint};
use crate::error::ActonAIError;
use crate::facade::ActonAI;
use crate::llm::{CheckHealth, FailoverEvent, ProviderHealth, SamplingParams};
use crate::messages::{
    LLMRequest, Message, PlanUpdated, StopReason, ToolChoice, ToolDefinition, TurnLifecycle, Usage,
};
use crate::policy::{ToolPolicy, TurnCounts};
use crate::telemetry::metrics;
use crate::telemetry::spans::TurnSpan;
use crate::types::{AgentId, ConversationId, CorrelationId, TurnId};
use acton_reactive::prelude::*;
use std::time::Duration;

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
    pub(super) accountant: Option<ActorHandle>,
    pub(super) policy: Option<ToolPolicy>,
    pub(super) audit: Option<(ActorHandle, crate::audit::AuditConfig)>,
    /// `None` when this runtime does not compact.
    pub(super) compaction: Option<CompactionGate>,
    pub(super) checkpoint: CheckpointSink,
    pub(super) fingerprint: TurnFingerprint,
    /// Where the caller hears about progress.
    pub(super) line: Line,
    pub(super) tools: Vec<ToolSpec>,
    /// What the model is offered, which the policy may have narrowed.
    pub(super) tool_definitions: Vec<ToolDefinition>,
    pub(super) sampling: Option<SamplingParams>,
    /// Calls run so far, for the policy's per-turn caps.
    pub(super) counts: TurnCounts,
    /// Whether this turn continues an earlier attempt.
    pub(super) resumed: bool,
}

/// What came of a command.
pub(super) enum Done {
    Event(Box<Event>),
    /// Nothing yet: the turn is to wait this long first.
    Rest(Duration),
}

impl TurnDriver {
    /// Announces each notice, in order.
    pub(super) async fn publish(&self, notices: Vec<Notice>) {
        for notice in notices {
            self.announce(notice).await;
        }
    }

    async fn announce(&self, notice: Notice) {
        match notice {
            Notice::Compacted(outcome) => {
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
            // The earlier attempt died before it could record this call, so
            // this is the only place the audit trail can account for it.
            Notice::LeftUncertain {
                correlation_id,
                call,
                feedback,
            } => {
                self.tool_step(&correlation_id)
                    .record_uncertain(&call, &feedback)
                    .await;
            }
        }
    }

    pub(super) async fn perform(&mut self, command: Command) -> Done {
        let event = match command {
            Command::Compact(messages) => Event::Compacted(self.compact(&messages).await),
            Command::Admit { candidate } => match self.admit(candidate).await {
                Ok(()) => Event::Admitted,
                Err(why) => Event::Unserved(why),
            },
            Command::Dispatch {
                candidate,
                dispatch,
                messages,
                tool_choice,
            } => {
                self.dispatch(candidate, dispatch, messages, tool_choice)
                    .await
            }
            Command::BackOff(delay) => return Done::Rest(delay),
            Command::RunTool {
                correlation_id,
                call,
            } => {
                let mut counts = std::mem::take(&mut self.counts);
                let (outcome, executed) = self
                    .tool_step(&correlation_id)
                    .run(&self.tools, &mut counts, &call)
                    .await;
                self.counts = counts;
                Event::ToolFinished { outcome, executed }
            }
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

    async fn compact(&mut self, messages: &[Message]) -> CompactionPass {
        match &mut self.compaction {
            Some(gate) => {
                gate.apply(
                    &self.runtime.inner.stream_collector,
                    &self.turn_id,
                    messages,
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
                    return Err(Unserved::Unavailable(format!(
                        "circuit open for another {}s",
                        remaining.as_secs(),
                    )));
                }
                Ok(_) => {}
                Err(error) => {
                    return Err(Unserved::Unavailable(format!(
                        "could not reach the provider to check its circuit: {error}"
                    )));
                }
            }
        }

        if let Some(accountant) = &self.accountant {
            check_budget(accountant, name)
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
        dispatch: usize,
        messages: Vec<Message>,
        tool_choice: Option<ToolChoice>,
    ) -> Event {
        let (name, handle) = &self.candidates[candidate];
        let configured_model = || self.runtime.provider_model(name).unwrap_or_default();
        // Never reused: a retry or a second provider is a separate request.
        let correlation_id = CorrelationId::new();
        let agent_id = AgentId::new();
        let span = self.turn.round(
            name,
            &correlation_id.to_string(),
            &agent_id.to_string(),
            dispatch,
        );
        let request = LLMRequest {
            correlation_id: correlation_id.clone(),
            agent_id,
            messages,
            tools: (!self.tool_definitions.is_empty()).then(|| self.tool_definitions.clone()),
            sampling: self.sampling.clone(),
            tool_choice,
        };

        let started = std::time::Instant::now();
        let result = run_stream_round(
            &self.runtime.inner.stream_collector,
            handle,
            request,
            &self.turn_id,
            Some(&self.line),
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
            Ok(round) => (round.usage, round.stop_reason, configured_model()),
            Err(_) => (Usage::default(), StopReason::Error, configured_model()),
        };
        let outcome = if stop_reason == StopReason::Error {
            metrics::OUTCOME_ERROR
        } else {
            metrics::OUTCOME_OK
        };
        metrics::record_request_duration(name, model, outcome, elapsed);
        span.finish(&usage, stop_reason, outcome, model);

        match result {
            Ok(result) => Event::RoundEnded {
                correlation_id,
                result,
            },
            Err(error) => Event::Unserved(Unserved::Rejected(error)),
        }
    }

    fn tool_step<'a>(&'a self, correlation_id: &'a CorrelationId) -> ToolStep<'a> {
        ToolStep {
            provider_handle: &self.candidates[0].1,
            turn: &self.turn,
            turn_id: &self.turn_id,
            line: &self.line,
            correlation_id,
            conversation_id: self.conversation_id.as_ref(),
            policy: self.policy.as_ref(),
            audit: self.audit.as_ref(),
            resumed: self.resumed,
        }
    }
}

fn saved(result: Result<(), ActonAIError>) -> Event {
    match result {
        Ok(()) => Event::Saved,
        Err(error) => Event::SaveFailed(error),
    }
}
