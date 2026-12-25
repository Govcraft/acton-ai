//! Host one device-controlled agent turn.
//!
//! [`Turn`] is also available in the independent `acton-ai-core` crate.
//! [`RoundHost`] retains the transcript and proposals, uses the same driver
//! as `PromptBuilder` for provider admission and requests, and delegates
//! approved tools to the existing supervised tool actors.
//!
//! The application authenticates requests, keeps one writer for each
//! [`TurnKey`], and persists both peers' checkpoints. Never create a fresh
//! host for a key whose device may still be retrying a request.

mod binding;
mod driver;
mod error;
mod journal;

pub use acton_ai_core::*;
pub use binding::{Binding, Project};
pub use error::HostError;

use super::TurnDriver;
use crate::facade::ActonAI;
use crate::messages::Message;
use crate::policy::TurnCounts;
use binding::Registry;
use journal::{local_result, Journal};
use std::future::Future;
use std::io;

/// Host resources for one independently driven device turn.
///
/// The host retains full text, registered executors and their arguments.
/// Only a [`Request::Delegate`] for the exact pending proposal may start a
/// hosted tool. Duplicate requests replay their original receipts.
///
/// Use [`Self::handle_durable`] where the host itself can restart. A device
/// reboot alone can retry using [`Self::handle`] on the same live instance.
pub struct RoundHost {
    runtime: ActonAI,
    key: TurnKey,
    registry: Registry,
    journal: Journal,
    replies: Vec<Response>,
    counts: TurnCounts,
    driver: Option<Box<TurnDriver>>,
    resumed: bool,
}

impl RoundHost {
    /// Start one fresh history on the runtime's default provider. Only the
    /// explicitly bound tools are offered to the model.
    pub fn new(
        ai: &ActonAI,
        key: TurnKey,
        messages: Vec<Message>,
        bindings: Vec<Binding>,
    ) -> Result<Self, HostError> {
        if messages.is_empty() {
            return Err(HostError::EmptyHistory);
        }
        let registry = Registry::new(ai, bindings)?;
        let contracts = registry
            .entries
            .iter()
            .map(|entry| entry.contract.clone())
            .collect();
        Ok(Self {
            runtime: ai.clone(),
            key,
            registry,
            journal: Journal::new(ai, key, messages, contracts),
            replies: Vec::new(),
            counts: TurnCounts::new(),
            driver: None,
            resumed: false,
        })
    }

    /// All host-held messages, including any current round awaiting results.
    #[must_use]
    pub fn history(&self) -> &[Message] {
        &self.journal.messages
    }

    /// The final assistant text once the model has finished.
    #[must_use]
    pub fn answer(&self) -> Option<&str> {
        if self.replies.last()?.reply() != Reply::Answer {
            return None;
        }
        // An assistant message is text; the model does not answer in images.
        self.history().last()?.content.as_text()
    }

    /// Perform one request with in-memory receipts. Keep this host alive
    /// for the lifetime of the turn, including any device resets.
    pub async fn handle(&mut self, request: Request) -> Result<Response, HostError> {
        self.perform(request, |_| Ok(std::future::ready(Ok(()))))
            .await
    }

    /// Persist dispatch intent before inference or a delegated effect. Commit
    /// the result and replay receipt together before returning a response.
    ///
    /// The callback must atomically commit the newest image for this key.
    /// On failure or cancellation retry the same request with the same host,
    /// or restore its latest durable image. Never roll an image back. An
    /// interrupted provider dispatch returns [`HostError::InferenceUncertain`]
    /// to prevent automatic rebilling. A delegated operation follows
    /// [`recover`], including renewed policy checks for a safe retry.
    pub async fn handle_durable<F, Fut>(
        &mut self,
        request: Request,
        mut persist: F,
    ) -> Result<Response, HostError>
    where
        F: FnMut(Vec<u8>) -> Fut,
        Fut: Future<Output = io::Result<()>>,
    {
        self.perform(request, |journal| journal.checkpoint().map(&mut persist))
            .await
    }

    async fn perform<F, Fut>(
        &mut self,
        request: Request,
        mut persist: F,
    ) -> Result<Response, HostError>
    where
        F: FnMut(&Journal) -> Result<Fut, HostError>,
        Fut: Future<Output = io::Result<()>>,
    {
        if let Some(prior) = self
            .replies
            .iter()
            .rev()
            .find(|reply| reply.request() == request)
            .copied()
        {
            // A previous acknowledgement may have been lost, or the last
            // save may itself have failed after an effect completed.
            persist(&self.journal)?.await.map_err(HostError::Storage)?;
            return Ok(prior);
        }
        self.validate(request)?;
        let interrupted = self.journal.started()?.is_some();
        let response = match request {
            Request::Report(call, outcome) => {
                let message = local_result(self.journal.pending(call)?, outcome);
                self.record(request, message, None, false)?
            }
            Request::Infer(round) => {
                if interrupted {
                    return Err(HostError::InferenceUncertain);
                }
                self.admit(round).await?;
                self.journal.commit_intent(request, &mut persist).await?;
                let (message, correlation) = self.infer(round).await?;
                self.record(request, message, Some(correlation), false)?
            }
            Request::Delegate(call) => {
                self.ensure_running()?;
                self.journal.commit_intent(request, &mut persist).await?;
                let (message, admitted) = self.delegate(call, interrupted).await?;
                self.record(request, message, None, admitted)?
            }
        };
        persist(&self.journal)?.await.map_err(HostError::Storage)?;
        Ok(response)
    }
}
