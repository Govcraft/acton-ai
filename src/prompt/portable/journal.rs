//! One ordered history and its request receipts. A receipt and the message
//! it appended commit together. The only outstanding dispatch, if any,
//! names the next step after the last complete receipt.

use super::{
    binding::Contract, Call, HostError, Outcome, Reply, Request, Response, RoundHost, TurnKey,
};
use crate::facade::ActonAI;
use crate::messages::{Message, MessageRole, ToolCall};
use crate::types::CorrelationId;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::future::Future;
use std::io;

const VERSION: u8 = 1;

#[derive(Serialize, Deserialize)]
struct Receipt {
    response: Vec<u8>,
    /// Present on an inference. Subsequent calls use that same correlation.
    inference: Option<CorrelationId>,
    /// Hosted calls admitted by the gate, including conservative recovery.
    admitted: bool,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Journal {
    version: u8,
    key: String,
    provider: String,
    model: Option<String>,
    bindings: Vec<Contract>,
    pub(super) messages: Vec<Message>,
    receipts: Vec<Receipt>,
    started: Option<Vec<u8>>,
}

impl Journal {
    pub(super) fn new(
        ai: &ActonAI,
        key: TurnKey,
        messages: Vec<Message>,
        bindings: Vec<Contract>,
    ) -> Self {
        let provider = ai.default_provider_name();
        Self {
            version: VERSION,
            key: key.to_string(),
            provider: provider.to_owned(),
            model: ai.provider_model(provider).map(str::to_owned),
            bindings,
            messages,
            receipts: Vec::new(),
            started: None,
        }
    }

    pub(super) fn started(&self) -> Result<Option<Request>, HostError> {
        self.started
            .as_deref()
            .map(Request::decode)
            .transpose()
            .map_err(Into::into)
    }

    pub(super) fn begin(&mut self, request: Request) -> Result<(), HostError> {
        let mut bytes = vec![0; Request::LEN];
        request.encode(&mut bytes)?;
        self.started = Some(bytes);
        Ok(())
    }

    pub(super) async fn commit_intent<F, Fut>(
        &mut self,
        request: Request,
        persist: &mut F,
    ) -> Result<(), HostError>
    where
        F: FnMut(&Self) -> Result<Fut, HostError>,
        Fut: Future<Output = io::Result<()>>,
    {
        // A save can fail or be cancelled. Until it succeeds no effect has
        // been issued, so retain the previous state while awaiting the write.
        let previous = self.started.take();
        self.begin(request)?;
        let write = persist(self);
        let staged = std::mem::replace(&mut self.started, previous);
        write?.await.map_err(HostError::Storage)?;
        self.started = staged;
        Ok(())
    }

    pub(super) fn checkpoint(&self) -> Result<Vec<u8>, HostError> {
        let mut bytes = serde_json::to_vec(self).map_err(|_| HostError::InvalidCheckpoint)?;
        let digest = blake3::hash(&bytes);
        bytes.extend_from_slice(digest.as_bytes());
        Ok(bytes)
    }

    pub(super) fn correlation(&self) -> Result<CorrelationId, HostError> {
        self.receipts
            .iter()
            .rev()
            .find_map(|record| record.inference.clone())
            .ok_or(HostError::UnexpectedRequest)
    }

    pub(super) fn calls(&self, call: Call) -> Result<&[ToolCall], HostError> {
        self.messages
            .iter()
            .rev()
            .nth(usize::from(call.position()))
            .and_then(|message| message.tool_calls.as_deref())
            .ok_or(HostError::UnexpectedRequest)
    }

    pub(super) fn pending(&self, call: Call) -> Result<&ToolCall, HostError> {
        self.calls(call)?
            .get(usize::from(call.position()))
            .ok_or(HostError::UnexpectedRequest)
    }
}

impl RoundHost {
    /// Serialize the full host history, contract and replay receipts.
    /// Store privately. The image contains unredacted prompts and arguments.
    /// The checksum detects accidental damage. The storage layer provides
    /// authenticity, freshness and exclusive ownership.
    pub fn checkpoint(&self) -> Result<Vec<u8>, HostError> {
        self.journal.checkpoint()
    }

    /// Allow another attempt at precisely the interrupted inference after
    /// checking with the provider or explicitly accepting possible double
    /// billing. This issues no request and cannot authorize tool execution.
    pub fn authorize_inference_retry(&mut self, request: Request) -> Result<(), HostError> {
        if !matches!(request, Request::Infer(_)) || self.journal.started()? != Some(request) {
            return Err(HostError::UnexpectedRequest);
        }
        self.journal.started = None;
        Ok(())
    }

    /// Restore the latest committed image. The provider, tools, placement,
    /// schemas and projections must still match the original turn.
    pub fn restore(
        ai: &ActonAI,
        key: TurnKey,
        bindings: Vec<super::Binding>,
        bytes: &[u8],
    ) -> Result<Self, HostError> {
        let (body, digest) = bytes
            .split_last_chunk::<{ blake3::OUT_LEN }>()
            .ok_or(HostError::InvalidCheckpoint)?;
        if blake3::hash(body).as_bytes() != digest {
            return Err(HostError::InvalidCheckpoint);
        }
        let mut saved: Journal =
            serde_json::from_slice(body).map_err(|_| HostError::InvalidCheckpoint)?;
        let prefix = saved
            .messages
            .len()
            .checked_sub(saved.receipts.len())
            .ok_or(HostError::InvalidCheckpoint)?;
        let appended = saved.messages.split_off(prefix);
        let started = saved.started()?;
        let mut host = Self::new(ai, key, saved.messages, bindings)?;
        if saved.version != VERSION
            || saved.key != host.journal.key
            || saved.provider != host.journal.provider
            || saved.model != host.journal.model
            || saved.bindings != host.journal.bindings
        {
            return Err(HostError::InvalidCheckpoint);
        }

        // Reconstruct every pending position, policy count and receipt
        // against the current registry, without dispatching any effect.
        for (record, message) in saved.receipts.into_iter().zip(appended) {
            let response = Response::decode(&record.response)?;
            let request = response.request();
            host.validate(request)?;
            if host.record(request, message, record.inference, record.admitted)? != response {
                return Err(HostError::InvalidCheckpoint);
            }
        }
        if let Some(request) = started {
            if matches!(request, Request::Report(..)) {
                return Err(HostError::InvalidCheckpoint);
            }
            host.validate(request)?;
            host.journal.begin(request)?;
        }
        host.resumed = true;
        Ok(host)
    }

    /// A duplicate already has a cached receipt and never reaches this check.
    pub(super) fn validate(&self, request: Request) -> Result<(), HostError> {
        if request.round().key() != self.key
            || self
                .journal
                .started()?
                .is_some_and(|active| active != request)
        {
            return Err(HostError::UnexpectedRequest);
        }
        let previous = self.replies.last().copied();
        let expected = match request {
            Request::Infer(round) => match previous {
                None => round.number() == 1,
                Some(last) => {
                    last.reply() == Reply::NextRound
                        && last.request().round().number().checked_add(1) == Some(round.number())
                }
            },
            Request::Report(call, _) | Request::Delegate(call) => {
                let contract = self.registry.by_code(call.tool())?;
                previous.and_then(Response::proposal) == Some(call)
                    && matches!(
                        (contract.host, request),
                        (true, Request::Delegate(_))
                            | (false, Request::Report(..))
                            | (true, Request::Report(_, Outcome::Refused))
                    )
            }
        };
        expected.then_some(()).ok_or(HostError::UnexpectedRequest)
    }

    fn infer_reply(&self, message: &Message) -> Result<Reply, HostError> {
        if message.role != MessageRole::Assistant || message.tool_call_id.is_some() {
            return Err(HostError::InvalidCheckpoint);
        }
        let Some(calls) = &message.tool_calls else {
            return Ok(Reply::Answer);
        };
        // Check the full batch before giving the device the first proposal.
        let mut ids = HashSet::new();
        if calls.len() > usize::from(u16::MAX)
            || calls.iter().any(|call| {
                call.id.trim().is_empty()
                    || !ids.insert(&call.id)
                    || self.registry.project(call).is_none()
            })
        {
            return Ok(Reply::Invalid);
        }
        Ok(calls
            .first()
            .and_then(|call| self.registry.project(call))
            .unwrap_or(Reply::Invalid))
    }

    pub(super) fn record(
        &mut self,
        request: Request,
        message: Message,
        inference: Option<CorrelationId>,
        admitted: bool,
    ) -> Result<Response, HostError> {
        if matches!(request, Request::Infer(_)) != inference.is_some()
            || (admitted && !matches!(request, Request::Delegate(_)))
        {
            return Err(HostError::InvalidCheckpoint);
        }
        let reply = match request {
            Request::Infer(_) => self.infer_reply(&message)?,
            Request::Report(call, _) | Request::Delegate(call) => {
                let proposal = self.journal.pending(call)?;
                if message.role != MessageRole::Tool
                    || message.tool_calls.is_some()
                    || message.tool_call_id.as_deref() != Some(proposal.id.as_str())
                {
                    return Err(HostError::InvalidCheckpoint);
                }
                if let Request::Report(_, outcome) = request {
                    if message != local_result(proposal, outcome) {
                        return Err(HostError::InvalidCheckpoint);
                    }
                }
                match self
                    .journal
                    .calls(call)?
                    .get(usize::from(call.position()) + 1)
                {
                    Some(next) => self.registry.project(next).unwrap_or(Reply::Invalid),
                    None => Reply::NextRound,
                }
            }
        };
        let response = Response::new(request, reply)?;
        let mut encoded = vec![0; Response::LEN];
        response.encode(&mut encoded)?;
        if let Request::Delegate(call) = request {
            if admitted {
                self.counts.record(&self.journal.pending(call)?.name);
            }
        }
        self.journal.messages.push(message);
        self.journal.receipts.push(Receipt {
            response: encoded,
            inference,
            admitted,
        });
        self.journal.started = None;
        self.replies.push(response);
        Ok(response)
    }
}

pub(super) fn local_result(call: &ToolCall, outcome: Outcome) -> Message {
    let result = match outcome {
        Outcome::Value(value) => value.to_string(),
        Outcome::Failed => "Error: local operation failed".to_owned(),
        Outcome::Refused => "The device refused this operation.".to_owned(),
        // The device can decline to repeat even an idempotent operation.
        // Its retry policy is local and is absent from this report.
        Outcome::Uncertain => format!(
            "The device may have run `{}`. Whether it completed is unknown. \
             Verify the current state before deciding whether to repeat it.",
            call.name,
        ),
    };
    crate::tools::output::tool_message(&call.id, &result)
}
