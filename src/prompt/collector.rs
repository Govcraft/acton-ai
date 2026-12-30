//! One broker subscriber for all provider streams in the runtime.

use super::caller::Line;
use super::{Hold, RoundResult};
use crate::clock::WaitClock;
use crate::error::ActonAIError;
use crate::messages::{
    CancelRequest, LLMRequest, LLMResponse, LLMStreamEnd, LLMStreamStart, LLMStreamToken,
    LLMStreamToolCall, Message, RequestHeld, RequestSent, RoundOutcome, RoundSettled, ToolCall,
};
use crate::providers::ProviderFacts;
use crate::record::{BrokenOff, RunRecorder};
use crate::stream::StreamContext;
use crate::tell;
use crate::types::{CorrelationId, TurnId};
use acton_reactive::prelude::*;
use silence::{Silence, Watcher};
use std::collections::HashMap;
use std::time::Duration;
use tokio::sync::mpsc;

pub(crate) mod silence;

#[acton_actor]
struct StreamCollector {
    rounds: HashMap<CorrelationId, ActiveRound>,
    /// The turns that somebody watches.
    watched: HashMap<TurnId, Watcher>,
    /// How many requests of those went out.
    sent: u64,
}

#[derive(Debug)]
struct ActiveRound {
    turn: TurnId,
    /// Set while a request of a watched turn has no answer.
    silence: Option<Silence>,
    text: String,
    token_count: usize,
    tool_calls: Vec<ToolCall>,
    /// Whether it may have used more tokens than its end will say.
    usage_incomplete: bool,
    forward_tokens: bool,
    events: mpsc::UnboundedSender<RoundEvent>,
}

impl ActiveRound {
    fn was_sent_to(&self, model: &str) {
        let _ = self.events.send(RoundEvent::SentTo(model.to_string()));
    }
}

#[acton_message]
struct RegisterRound {
    id: CorrelationId,
    turn: TurnId,
    forward_tokens: bool,
    events: mpsc::UnboundedSender<RoundEvent>,
}

#[acton_message]
struct CancelRound(CorrelationId);

/// Asks what has arrived of the answers to these requests.
#[acton_message]
struct WrittenSoFar(Vec<String>);

/// Reply to [`WrittenSoFar`], without the requests that are not open.
#[acton_message]
struct Written(Vec<BrokenOff>);

impl Request for WrittenSoFar {
    type Response = Written;
}

/// Puts into `recorder` what the model has written in the requests that are
/// still open.
///
/// For a turn that is about to be let go of, and with it what was collected.
/// Call it before that. It waits for `limit` at the most.
pub(crate) async fn note_what_is_written(
    collector: &ActorHandle,
    recorder: &RunRecorder,
    limit: Duration,
) {
    let noting = async {
        let Ok(record) = recorder.snapshot().await else {
            return;
        };
        let open = record.rounds.iter().filter(|round| round.is_open());
        let open: Vec<String> = open.map(|round| round.correlation_id.clone()).collect();
        if open.is_empty() {
            return;
        }
        match collector.ask_with_timeout(WrittenSoFar(open), limit).await {
            Ok(Written(rounds)) => {
                for round in rounds {
                    recorder.broken_off(round).await;
                }
            }
            Err(error) => tracing::debug!(%error, "what a stopped turn had written"),
        }
    };
    if tokio::time::timeout(limit, noting).await.is_err() {
        tracing::debug!("what a stopped turn had written was not noted in time");
    }
}

enum RoundEvent {
    /// The request goes out to this model.
    SentTo(String),
    Start,
    Token(String),
    End(Box<RoundResult>),
}

/// Register the subscriber once, before the runtime starts serving turns.
/// A stopped root remains in Acton's registry for the runtime's lifetime.
///
/// `clock` measures how long a request has no answer.
pub(crate) async fn start_stream_collector(
    runtime: &mut ActorRuntime,
    clock: &WaitClock,
) -> ActorHandle {
    let mut collector = runtime.new_actor::<StreamCollector>();

    collector.mutate_on_sync::<RegisterRound>(|actor, ctx| {
        let registration = ctx.message();
        actor.model.rounds.insert(
            registration.id.clone(),
            ActiveRound {
                turn: registration.turn.clone(),
                silence: None,
                text: String::new(),
                token_count: 0,
                tool_calls: Vec::new(),
                usage_incomplete: false,
                forward_tokens: registration.forward_tokens,
                events: registration.events.clone(),
            },
        );
    });
    collector.mutate_on_sync::<CancelRound>(|actor, ctx| {
        actor.model.rounds.remove(&ctx.message().0);
    });
    collector.act_on::<WrittenSoFar>(|actor, ctx| {
        let asked = &ctx.message().0;
        let open = actor.model.rounds.iter();
        let written = open
            .filter(|(id, _)| asked.contains(&id.to_string()))
            .map(|(id, round)| BrokenOff {
                correlation_id: id.to_string(),
                text: round.text.clone(),
                tool_calls: round.tool_calls.clone(),
            })
            .collect();
        let asker = ctx.reply_envelope();
        Reply::pending(async move { asker.send(Written(written)).await })
    });
    silence::configure(&mut collector, clock);
    collector.mutate_on_sync::<LLMStreamStart>(|actor, ctx| {
        if let Some(round) = actor.model.rounds.get(&ctx.message().correlation_id) {
            let _ = round.events.send(RoundEvent::Start);
        }
    });
    collector.mutate_on_sync::<LLMStreamToken>(|actor, ctx| {
        let event = ctx.message();
        if let Some(round) = actor.model.rounds.get_mut(&event.correlation_id) {
            round.silence = None;
            round.text.push_str(&event.token);
            round.token_count += 1;
            if round.forward_tokens {
                let _ = round.events.send(RoundEvent::Token(event.token.clone()));
            }
        }
    });
    collector.mutate_on_sync::<LLMStreamToolCall>(|actor, ctx| {
        let event = ctx.message();
        if let Some(round) = actor.model.rounds.get_mut(&event.correlation_id) {
            round.silence = None;
            round.tool_calls.push(event.tool_call.clone());
        }
    });
    // The whole answer at once, from a provider that does not stream. A
    // streamed round has already ended, and is gone, when its copy arrives.
    collector.mutate_on_sync::<LLMResponse>(|actor, ctx| {
        let response = ctx.message();
        if let Some(round) = actor.model.rounds.get_mut(&response.correlation_id) {
            round.silence = None;
            let _ = round.events.send(RoundEvent::Start);
            if round.forward_tokens && !response.content.is_empty() {
                let _ = round
                    .events
                    .send(RoundEvent::Token(response.content.clone()));
            }
            round.text.clone_from(&response.content);
            round.tool_calls = response.tool_calls.clone().unwrap_or_default();
        }
    });
    // Comes before the end of the round it is about.
    collector.mutate_on_sync::<RoundSettled>(|actor, ctx| {
        let settled = ctx.message();
        if let Some(round) = actor.model.rounds.get_mut(&settled.correlation_id) {
            round.usage_incomplete |= settled.outcome == RoundOutcome::Unknown;
        }
    });
    collector.mutate_on_sync::<LLMStreamEnd>(|actor, ctx| {
        let end = ctx.message();
        if let Some(round) = actor.model.rounds.remove(&end.correlation_id) {
            let _ = round.events.send(RoundEvent::End(Box::new(RoundResult {
                text: round.text,
                token_count: round.token_count,
                tool_calls: round.tool_calls,
                stop_reason: end.stop_reason,
                usage: end.usage,
                usage_incomplete: round.usage_incomplete,
                model: end.model.clone(),
                transient_error: end.transient_error.clone(),
                failure_reason: end.failure_reason.clone(),
                remedy: end.remedy.clone(),
                fault: end.fault,
                sign_in_required: end.sign_in_required,
                user_after_tools_refused: end.user_after_tools_refused,
                request_refused: end.request_refused,
                reasoning_state: end.reasoning_state.clone(),
                broken_call: end.broken_call.clone(),
            })));
        }
    });

    collector.handle().subscribe::<RequestSent>().await;
    collector.handle().subscribe::<RequestHeld>().await;
    collector.handle().subscribe::<LLMStreamStart>().await;
    collector.handle().subscribe::<LLMStreamToken>().await;
    collector.handle().subscribe::<LLMStreamToolCall>().await;
    collector.handle().subscribe::<LLMResponse>().await;
    collector.handle().subscribe::<RoundSettled>().await;
    collector.handle().subscribe::<LLMStreamEnd>().await;
    collector.start().await
}

/// Dropping a prompt must release its accumulated state even if the
/// provider never emits another token or a terminal event, and must stop the
/// provider generating an answer nobody will read.
struct PendingRound<'a> {
    collector: &'a ActorHandle,
    provider: &'a ActorHandle,
    id: Option<CorrelationId>,
}

impl<'a> PendingRound<'a> {
    // Enqueue registration before dispatch. No provider event for this ID
    // can overtake it in the collector's FIFO inbox.
    async fn register(
        collector: &'a ActorHandle,
        provider: &'a ActorHandle,
        id: &CorrelationId,
        turn: &TurnId,
        forward_tokens: bool,
    ) -> Result<(Self, mpsc::UnboundedReceiver<RoundEvent>), ActonAIError> {
        let (events, receiver) = mpsc::unbounded_channel();
        collector
            .create_envelope(None)
            .try_send(RegisterRound {
                id: id.clone(),
                turn: turn.clone(),
                forward_tokens,
                events,
            })
            .await
            .map_err(|_| ActonAIError::runtime_shutdown())?;
        Ok((
            Self {
                collector,
                provider,
                id: Some(id.clone()),
            },
            receiver,
        ))
    }
}

impl Drop for PendingRound<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            tell::soon_while_running(self.collector, CancelRound(id.clone()));
            tell::soon_while_running(self.provider, CancelRequest { correlation_id: id });
        }
    }
}

/// A request that a turn's record holds.
pub(super) struct RecordedRequest<'a> {
    pub(super) recorder: &'a RunRecorder,
    /// What is known of the provider the request goes to.
    pub(super) provider: Option<&'a ProviderFacts>,
    pub(super) correlation_id: CorrelationId,
    /// The model whose messages the record holds: the configured one until
    /// the provider names another.
    pub(super) noted_for: String,
    /// The request's messages, with the reasoning of every model of the
    /// provider that may serve it.
    pub(super) messages: Vec<Message>,
}

impl RecordedRequest<'_> {
    /// Notes the model the request goes to, and what that model is sent
    /// when the record holds what another one was sent.
    ///
    /// One request can go out several times, and not only from the main
    /// model to the fallback: a fallback that is refused for a limit that is
    /// over at once hands it back to the main model.
    async fn sent_to(&mut self, model: String) {
        let messages = self
            .provider
            .filter(|_| model != self.noted_for)
            .map(|provider| provider.messages_for(&model, self.messages.clone()));
        self.noted_for.clone_from(&model);
        self.recorder
            .round_sent(self.correlation_id.to_string(), model, messages)
            .await;
    }
}

/// Sends one request and reports the round to the caller as it streams.
///
/// `line` is `None` for a request the caller did not ask for. The collector
/// never waits on a particular caller, and only turns asking for individual
/// tokens queue a copy alongside the collected text.
///
/// `hold`, when there is one, is given up when this returns or is dropped,
/// whichever way the request ended.
///
/// `noted`, when there is one, puts into the turn's record which model the
/// request goes to, as soon as the provider says so.
pub(super) async fn run_stream_round(
    collector: &ActorHandle,
    provider: &ActorHandle,
    request: LLMRequest,
    turn_id: &TurnId,
    line: Option<&Line>,
    mut hold: Option<Hold>,
    mut noted: Option<RecordedRequest<'_>>,
) -> Result<RoundResult, ActonAIError> {
    let context = StreamContext::new(turn_id.clone(), request.correlation_id.clone());
    let (mut pending, mut receiver) = PendingRound::register(
        collector,
        provider,
        &request.correlation_id,
        turn_id,
        line.is_some_and(Line::wants_tokens),
    )
    .await?;
    provider
        .create_envelope(None)
        .try_send(request)
        .await
        .map_err(|e| ActonAIError::provider_error(format!("could not dispatch request: {e}")))?;
    // The provider has the request and will say how it ends. Nothing is
    // awaited between the send and this line, so a caller that is stopped
    // cannot land in between.
    if let Some(hold) = &mut hold {
        hold.handed_over();
    }

    while let Some(event) = receiver.recv().await {
        match event {
            RoundEvent::SentTo(model) => {
                if let Some(noted) = &mut noted {
                    noted.sent_to(model).await;
                }
            }
            RoundEvent::Start => {
                if let Some(line) = line {
                    line.round_started(context.clone());
                }
            }
            RoundEvent::Token(text) => {
                if let Some(line) = line {
                    line.token(text);
                }
            }
            RoundEvent::End(result) => {
                pending.id = None;
                if let Some(line) = line {
                    line.round_ended(context, result.stop_reason).await;
                }
                return Ok(*result);
            }
        }
    }
    // Shutdown drops the collector's senders and wakes every waiter.
    pending.id = None;
    Err(ActonAIError::runtime_shutdown())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::messages::{StopReason, Usage};
    use tokio::time::timeout;

    #[tokio::test]
    async fn cancelled_round_releases_its_sender_without_waiting_for_more_events() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let collector = start_stream_collector(&mut runtime, &WaitClock::default()).await;
        let (pending, mut events) = PendingRound::register(
            &collector,
            &collector,
            &CorrelationId::new(),
            &TurnId::new(),
            false,
        )
        .await
        .unwrap();
        drop(pending);

        // Only removing the round drops its last sender.
        assert!(timeout(Duration::from_secs(3), events.recv())
            .await
            .expect("a cancelled registration must be discarded")
            .is_none());
        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn end_removes_only_its_round_and_shutdown_wakes_remaining_waiters() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let collector = start_stream_collector(&mut runtime, &WaitClock::default()).await;
        let id = CorrelationId::new();
        let (mut first, mut events) =
            PendingRound::register(&collector, &collector, &id, &TurnId::new(), false)
                .await
                .unwrap();
        let (mut other, waiting) = PendingRound::register(
            &collector,
            &collector,
            &CorrelationId::new(),
            &TurnId::new(),
            false,
        )
        .await
        .unwrap();
        collector
            .send(LLMStreamToken {
                correlation_id: id.clone(),
                token: "first".to_owned(),
            })
            .await;
        collector
            .send(LLMStreamEnd {
                correlation_id: id,
                stop_reason: StopReason::EndTurn,
                usage: Usage::default(),
                model: "degraded".to_owned(),
                transient_error: None,
                failure_reason: None,
                remedy: None,
                fault: None,
                sign_in_required: false,
                user_after_tools_refused: false,
                request_refused: None,
                reasoning_state: None,
                broken_call: None,
            })
            .await;
        let Some(RoundEvent::End(result)) = events.recv().await else {
            panic!("missing terminal event");
        };
        first.id = None;
        assert_eq!(result.model, "degraded");
        assert_eq!(result.text, "first");
        assert_eq!(result.token_count, 1);
        assert!(
            timeout(Duration::from_secs(3), events.recv())
                .await
                .unwrap()
                .is_none(),
            "the completed round was retained"
        );
        assert!(!waiting.is_closed());
        runtime.shutdown_all().await.unwrap();
        assert!(waiting.is_closed());
        other.id = None;
    }
}
