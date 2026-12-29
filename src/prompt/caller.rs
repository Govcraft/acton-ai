//! The line between a running turn and the caller waiting for its answer.
//!
//! A turn runs in its own actor, but the callbacks belong to the caller and
//! run in the caller's task. The turn reports over a [`Line`]; the caller's
//! future is a [`Listener`] working through those reports in order.
//!
//! Hanging up is how a caller cancels: when its future is dropped, on
//! whatever thread, the line closes and the turn stops.

use super::{StreamCallbacks, ToolResultCallback, ToolSpec};
use crate::conversation::StreamToken;
use crate::conversation::{RoundStarted, ToolEnded, ToolStarted};
use crate::error::ActonAIError;
use crate::messages::StopReason;
use crate::stream::{CollectedResponse, StreamContext};
use crate::tools::ToolError;
use crate::types::TurnId;
use acton_reactive::prelude::*;
use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use sync_wrapper::SyncWrapper;
use tokio::sync::{mpsc, oneshot};

/// What a turn hands back: the response, plus the validated answer or proposal
/// when one was being extracted.
pub(super) type Answer = (CollectedResponse, Option<serde_json::Value>);

/// The payload of a panic, on its way to the caller's task.
pub(super) type PanicPayload = Box<dyn Any + Send>;

enum Update {
    RoundStarted(StreamContext),
    Token(String),
    RoundEnded {
        context: StreamContext,
        stop_reason: StopReason,
        heard: oneshot::Sender<()>,
    },
    ToolReturned {
        tool: String,
        result: Result<serde_json::Value, String>,
        heard: oneshot::Sender<()>,
    },
    ToolStarted(ToolStarted),
    ToolEnded(ToolEnded),
    Finished(Result<Answer, ActonAIError>),
    Panicked(SyncWrapper<PanicPayload>),
}

/// The turn's end.
#[derive(Clone, Debug)]
pub(super) struct Line {
    updates: mpsc::UnboundedSender<Update>,
    wants_tokens: bool,
    /// The tools whose results the caller asked to see.
    watched_tools: Arc<[String]>,
    /// Whether an actor is told when a tool call begins and ends.
    reports_tools: bool,
}

impl Line {
    /// Whether the caller has anything to do with individual tokens.
    pub(super) fn wants_tokens(&self) -> bool {
        self.wants_tokens
    }

    pub(super) fn is_closed(&self) -> bool {
        self.updates.is_closed()
    }

    /// Resolves once the caller has hung up.
    pub(super) async fn closed(&self) {
        self.updates.closed().await;
    }

    pub(super) fn round_started(&self, context: StreamContext) {
        self.tell(Update::RoundStarted(context));
    }

    pub(super) fn token(&self, text: String) {
        self.tell(Update::Token(text));
    }

    /// Returns once the caller has seen everything up to the end of this
    /// round, so its callbacks never fall behind what the turn does next.
    pub(super) async fn round_ended(&self, context: StreamContext, stop_reason: StopReason) {
        self.tell_and_wait(|heard| Update::RoundEnded {
            context,
            stop_reason,
            heard,
        })
        .await;
    }

    /// Returns once the caller's callback for `tool`, if it has one, has run.
    pub(super) async fn tool_returned(
        &self,
        tool: &str,
        result: &Result<serde_json::Value, ToolError>,
    ) {
        if !self.watched_tools.iter().any(|watched| watched == tool) {
            return;
        }
        let result = match result {
            Ok(value) => Ok(value.clone()),
            Err(error) => Err(error.to_string()),
        };
        self.tell_and_wait(|heard| Update::ToolReturned {
            tool: tool.to_string(),
            result,
            heard,
        })
        .await;
    }

    /// Whether anyone on this line is told when a tool call begins and
    /// ends. Asked first, so the events are only built for someone.
    pub(super) fn reports_tools(&self) -> bool {
        self.reports_tools
    }

    /// A tool call began. It travels the way tokens do, so the caller's
    /// actor hears of it after every token streamed before it.
    pub(super) fn tool_started(&self, started: ToolStarted) {
        if self.reports_tools {
            self.tell(Update::ToolStarted(started));
        }
    }

    /// A tool call ended, in the same order.
    pub(super) fn tool_ended(&self, ended: ToolEnded) {
        if self.reports_tools {
            self.tell(Update::ToolEnded(ended));
        }
    }

    pub(super) fn finish(&self, result: Result<Answer, ActonAIError>) {
        self.tell(Update::Finished(result));
    }

    /// Continues a panic in the caller's task, where it would have surfaced
    /// had the caller run this code itself.
    pub(super) fn panicked(&self, payload: PanicPayload) {
        self.tell(Update::Panicked(SyncWrapper::new(payload)));
    }

    /// A caller that has hung up hears nothing. The turn learns of that from
    /// [`closed`](Self::closed), so there is nothing to do about it here.
    fn tell(&self, update: Update) {
        let _ = self.updates.send(update);
    }

    async fn tell_and_wait(&self, update: impl FnOnce(oneshot::Sender<()>) -> Update) {
        let (heard, wait) = oneshot::channel();
        self.tell(update(heard));
        let _ = wait.await;
    }
}

/// The caller's end.
pub(super) struct Listener {
    updates: mpsc::UnboundedReceiver<Update>,
    /// Named on every token an actor is sent.
    turn_id: TurnId,
    callbacks: StreamCallbacks,
    tool_callbacks: HashMap<String, SyncWrapper<ToolResultCallback>>,
    /// Whether a round has started that did not serve. The next one is in
    /// its place.
    unserved: bool,
    /// Whether the round that runs is in the place of another.
    starts_over: bool,
}

/// Opens a line, taking the caller's callbacks off what the turn will run.
pub(super) fn connect(
    turn_id: TurnId,
    callbacks: StreamCallbacks,
    tools: &mut [ToolSpec],
) -> (Line, Listener) {
    let mut tool_callbacks = HashMap::new();
    let mut seen = std::collections::HashSet::new();
    for tool in tools {
        let callback = tool.on_result.take();
        // The first tool of a name is the one that runs.
        if !seen.insert(tool.definition.name.clone()) {
            continue;
        }
        if let Some(callback) = callback.and_then(|callback| callback.into_inner().ok()) {
            tool_callbacks.insert(tool.definition.name.clone(), SyncWrapper::new(callback));
        }
    }

    let (sender, updates) = mpsc::unbounded_channel();
    let line = Line {
        updates: sender,
        wants_tokens: callbacks.on_token.is_some()
            || callbacks.token_target.is_some()
            || callbacks.report_to.is_some()
            || callbacks.heard.is_some(),
        watched_tools: tool_callbacks.keys().cloned().collect(),
        reports_tools: callbacks.report_to.is_some(),
    };
    let listener = Listener {
        updates,
        turn_id,
        callbacks,
        tool_callbacks,
        unserved: false,
        starts_over: false,
    };
    (line, listener)
}

impl Listener {
    /// Sends the reporting actor one event of the turn.
    ///
    /// # Errors
    ///
    /// When the actor has stopped. It will never see the answer, so nobody
    /// is left to spend money for, and the error hangs up, which ends the
    /// turn.
    async fn report<M>(&self, event: M) -> Result<(), ActonAIError>
    where
        M: acton_reactive::prelude::ActonMessage + Send + Sync + 'static,
    {
        let Some(receiver) = &self.callbacks.report_to else {
            return Ok(());
        };
        receiver
            .create_envelope(None)
            .try_send(event)
            .await
            .map_err(|_| ActonAIError::turn_cancelled())
    }

    /// Runs the caller's callbacks until the turn has an answer.
    ///
    /// # Panics
    ///
    /// Panics when a tool panicked inside the turn, with the same payload.
    pub(super) async fn listen(mut self) -> Result<Answer, ActonAIError> {
        while let Some(update) = self.updates.recv().await {
            match update {
                Update::RoundStarted(mut context) => {
                    self.starts_over = std::mem::replace(&mut self.unserved, true);
                    context.starts_over = self.starts_over;
                    if let Some(heard) = &self.callbacks.heard {
                        let _ = heard.send(super::Arrived::Round {
                            starts_over: context.starts_over,
                        });
                    }
                    if let Some(callback) = &mut self.callbacks.on_start {
                        callback.get_mut()(&context);
                    }
                    self.report(RoundStarted {
                        turn_id: self.turn_id.clone(),
                        correlation_id: context.correlation_id,
                        starts_over: context.starts_over,
                    })
                    .await?;
                }
                Update::Token(text) => {
                    if let Some(callback) = &mut self.callbacks.on_token {
                        callback.get_mut()(&text);
                    }
                    // First, so the copy never lacks a token an actor was
                    // sent.
                    if let Some(heard) = &self.callbacks.heard {
                        let _ = heard.send(super::Arrived::Token(text.clone()));
                    }
                    if let Some(target) = &self.callbacks.token_target {
                        target
                            .send(StreamToken::new(self.turn_id.clone(), text.as_str()))
                            .await;
                    }
                    if let Some(receiver) = &self.callbacks.report_to {
                        let token = StreamToken::new(self.turn_id.clone(), text);
                        // An actor that has stopped will never see the
                        // answer, so nobody is left to spend money for.
                        // Returning hangs up, which ends the turn.
                        if receiver
                            .create_envelope(None)
                            .try_send(token)
                            .await
                            .is_err()
                        {
                            return Err(ActonAIError::turn_cancelled());
                        }
                    }
                }
                Update::RoundEnded {
                    mut context,
                    stop_reason,
                    heard,
                } => {
                    self.unserved &= stop_reason == StopReason::Error;
                    context.starts_over = self.starts_over;
                    if let Some(callback) = &mut self.callbacks.on_end {
                        callback.get_mut()(&context, stop_reason);
                    }
                    let _ = heard.send(());
                }
                Update::ToolReturned {
                    tool,
                    result,
                    heard,
                } => {
                    if let Some(callback) = self.tool_callbacks.get_mut(&tool) {
                        callback.get_mut()(result.as_ref().map_err(String::as_str));
                    }
                    let _ = heard.send(());
                }
                Update::ToolStarted(started) => self.report(started).await?,
                Update::ToolEnded(ended) => self.report(ended).await?,
                Update::Finished(result) => return result,
                Update::Panicked(payload) => std::panic::resume_unwind(payload.into_inner()),
            }
        }
        // The turn ended without a word, which only a stopping runtime does.
        Err(ActonAIError::runtime_shutdown())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::CorrelationId;
    use std::sync::Mutex;
    use tokio::time::{timeout, Duration};

    fn context() -> StreamContext {
        StreamContext::new(TurnId::new(), CorrelationId::new())
    }

    #[tokio::test]
    async fn the_turn_waits_for_the_callers_callbacks_at_the_end_of_a_round() {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let (tokens, ends) = (heard.clone(), heard.clone());
        let callbacks = StreamCallbacks {
            on_token: Some(SyncWrapper::new(Box::new(move |token: &str| {
                tokens.lock().unwrap().push(token.to_string());
            }))),
            on_end: Some(SyncWrapper::new(Box::new(move |_, _| {
                ends.lock().unwrap().push("end".to_string());
            }))),
            ..StreamCallbacks::default()
        };
        let (line, listener) = connect(TurnId::new(), callbacks, &mut []);

        line.token("hello".to_string());
        let round_ended = line.round_ended(context(), StopReason::EndTurn);
        tokio::pin!(round_ended);
        assert!(
            futures::poll!(&mut round_ended).is_pending(),
            "nobody has listened yet"
        );

        let listening = tokio::spawn(listener.listen());
        timeout(Duration::from_secs(5), round_ended).await.unwrap();
        assert_eq!(*heard.lock().unwrap(), ["hello", "end"]);

        line.finish(Err(ActonAIError::prompt_failed("done")));
        assert!(listening.await.unwrap().is_err());
    }

    #[tokio::test]
    async fn dropping_the_listener_closes_the_line_and_releases_the_turn() {
        let (line, listener) = connect(TurnId::new(), StreamCallbacks::default(), &mut []);
        assert!(!line.is_closed());

        drop(listener);

        timeout(Duration::from_secs(5), async {
            line.closed().await;
            line.round_ended(context(), StopReason::EndTurn).await;
        })
        .await
        .expect("a turn must never wait for a caller that has gone");
    }

    #[tokio::test]
    async fn a_line_dropped_without_an_answer_reads_as_a_shutdown() {
        let (line, listener) = connect(TurnId::new(), StreamCallbacks::default(), &mut []);
        drop(line);

        let error = listener.listen().await.unwrap_err();
        assert_eq!(error, ActonAIError::runtime_shutdown());
    }
}
