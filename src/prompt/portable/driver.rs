//! A different decision maker drives the existing hosted command handlers.

use super::binding::Approved;
use super::{recover, Call, HostError, Progress, Recovery, Round, RoundHost};
use crate::checkpoint::uncertain_feedback;
use crate::error::ActonAIError;
use crate::messages::{Message, StopReason};
use crate::prompt::driver::Done;
use crate::prompt::machine::{Command, Event, Notice, Unserved};
use crate::prompt::tool_call::{self, Answer, ToolOutcome};
use crate::prompt::{caller, Prepared, PromptBuilder, StreamCallbacks, TurnDriver};
use crate::telemetry::spans::TurnSpan;
use crate::types::{CorrelationId, TurnId};
use std::sync::Arc;

fn failed_step() -> HostError {
    ActonAIError::prompt_failed("unexpected response from the hosted turn driver").into()
}

fn rejected(why: Unserved) -> HostError {
    match why {
        Unserved::Unavailable { reason, remedy, .. } => ActonAIError::provider_error(reason)
            .with_remedy(remedy)
            .into(),
        Unserved::Rejected(error) => error.into(),
    }
}

impl RoundHost {
    pub(super) fn ensure_running(&self) -> Result<(), HostError> {
        if self.runtime.is_shutdown() {
            return Err(ActonAIError::runtime_shutdown().into());
        }
        if !self.runtime.admission_state().admits() {
            return Err(HostError::NotAdmitted);
        }
        Ok(())
    }

    async fn driver(&mut self) -> Result<&mut TurnDriver, HostError> {
        if self.driver.is_none() {
            let id =
                TurnId::parse(&self.key.to_string()).map_err(|_| HostError::InvalidCheckpoint)?;
            let span = TurnSpan::start(self.runtime.default_provider_name(), false);
            let mut prompt = PromptBuilder::new(self.runtime.clone(), String::new())
                .with_tool_specs(self.registry.tools.clone());
            let (line, listener) =
                caller::connect(id.clone(), StreamCallbacks::default(), &mut prompt.tools);
            // This path consumes complete rounds and has no token callbacks.
            drop(listener);
            let Prepared::Ready(_, mut driver) = prompt.prepare(line, span, id).await? else {
                return Err(failed_step());
            };
            driver.tool_definitions = self
                .registry
                .entries
                .iter()
                .map(|entry| entry.contract.definition.clone())
                .collect();
            driver.resumed = self.resumed;
            self.driver = Some(driver);
        }
        let driver = self.driver.as_deref_mut().ok_or_else(failed_step)?;
        driver.counts = self.counts.clone();
        Ok(driver)
    }

    pub(super) async fn admit(&mut self, round: Round) -> Result<(), HostError> {
        self.ensure_running()?;
        if usize::from(round.number()) > self.runtime.default_max_tool_rounds() {
            return Err(HostError::NotAdmitted);
        }
        let Done::Event(event) = self
            .driver()
            .await?
            .perform(Command::Admit { candidate: 0 })
            .await
        else {
            return Err(failed_step());
        };
        match *event {
            Event::Admitted => Ok(()),
            Event::Unserved(why) => Err(rejected(why)),
            _ => Err(failed_step()),
        }
    }

    pub(super) async fn infer(
        &mut self,
        round: Round,
    ) -> Result<(Message, CorrelationId), HostError> {
        let command = Command::Dispatch {
            candidate: 0,
            dispatch: usize::from(round.number()),
            messages: self.history().to_vec(),
            tool_choice: None,
            // A portable turn's history is not fitted to a window here, so
            // the reply keeps the provider's own limit.
            reply_limit: None,
            images_left_out: 0,
        };
        let Done::Event(event) = self.driver().await?.perform(command).await else {
            return Err(failed_step());
        };
        match *event {
            Event::RoundEnded {
                correlation_id,
                result,
            } => {
                if result.stop_reason == StopReason::Error {
                    return Err(ActonAIError::provider_error("portable model round failed")
                        .with_remedy(result.remedy)
                        .into());
                }
                let message = if result.tool_calls.is_empty() {
                    Message::assistant(result.text)
                } else {
                    Message::assistant_with_tools(result.text, result.tool_calls)
                };
                Ok((message, correlation_id))
            }
            Event::Unserved(why) => Err(rejected(why)),
            _ => Err(failed_step()),
        }
    }

    pub(super) async fn delegate(
        &mut self,
        call: Call,
        interrupted: bool,
    ) -> Result<(Message, bool), HostError> {
        let proposal = self.journal.pending(call)?.clone();
        let correlation_id = self.journal.correlation()?;
        let idempotent = self.registry.by_code(call.tool())?.definition.idempotent;
        let driver = self.driver().await?;
        if interrupted {
            driver.resumed = true;
            if recover(Progress::<()>::Started, idempotent) == Recovery::Uncertain {
                let feedback = uncertain_feedback(&proposal.name);
                let result = Message::tool(&proposal.id, &feedback);
                driver
                    .publish(vec![Notice::LeftUncertain {
                        correlation_id,
                        call: proposal,
                        feedback,
                    }])
                    .await;
                // Conservatively charge the unknown attempt to the policy cap.
                return Ok((result, true));
            }
        }
        let command = Command::RunTool {
            position: usize::from(call.position()),
            correlation_id,
            call: proposal.clone(),
            sent_before: None,
        };
        let Done::Call(_, mut step) = driver.perform(command).await else {
            return Err(failed_step());
        };
        let tool = step.tool.as_mut().ok_or(HostError::UnexpectedRequest)?;
        tool.executor = Arc::new(Approved {
            executor: Arc::clone(&tool.executor),
            call: proposal.clone(),
        });
        let answer = tool_call::delegate(&driver.runtime.inner.turns, *step).await?;
        match answer {
            Answer::Finished { outcome, .. } => {
                let admitted = !matches!(outcome, ToolOutcome::Refused(_));
                Ok((
                    crate::tools::output::tool_message(proposal.id, &outcome.as_tool_result()),
                    admitted,
                ))
            }
            Answer::Panicked(_) => Err(ActonAIError::prompt_failed(
                "a delegated tool or its approval hook panicked",
            )
            .into()),
        }
    }
}
