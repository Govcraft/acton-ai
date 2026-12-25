//! Drive the real provider, budget and supervised tool stack from a portable
//! machine over encoded frames. No external service or API key is needed.

mod mock_llm;

use acton_ai::messages::Message;
use acton_ai::portable::{
    Binding, Call, Command, Decision, HostError, Limits, Outcome, Reply, Request, Response,
    RoundHost, Stop, ToolCode, Turn, TurnKey,
};
use acton_ai::prelude::{
    ActonAI, ActonAIBuilder, ActorHandleInterface, ApprovalDecision, FlushBroadcasts,
    ProviderConfig, ToolDefinition, ToolPolicy,
};
use mock_llm::{provider_toml, runtime_pointed_at, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::future::ready;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;

fn key() -> TurnKey {
    TurnKey::new(427, [14; 10]).unwrap()
}

fn limits() -> Limits {
    Limits::new(3, 5).unwrap()
}

fn definition(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        name,
        "Apply the integer input",
        json!({
            "type": "object", "properties": {"input": {"type":"integer"}},
            "required": ["input"], "additionalProperties": false
        }),
    )
}

fn project(args: &Value) -> Option<i32> {
    i32::try_from(args["input"].as_i64()?).ok()
}

fn bindings() -> Vec<Binding> {
    vec![
        Binding::local(ToolCode::new(1).unwrap(), definition("read"), project),
        Binding::host(ToolCode::new(2).unwrap(), "write", project),
    ]
}

fn start(ai: &ActonAI) -> RoundHost {
    RoundHost::new(
        ai,
        key(),
        vec![Message::user("sample and store")],
        bindings(),
    )
    .unwrap()
}

fn builder(server: &MockServer, calls: &Arc<AtomicUsize>, idempotent: bool) -> ActonAIBuilder {
    let counter = calls.clone();
    let mut write = definition("write");
    write.idempotent = idempotent;
    ActonAI::builder()
        .app_name("portable-host")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(write, move |args| {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(json!({"stored":args["input"]}))
            }
        })
        .with_tool(definition("hidden"), |_| async {
            panic!("unbound tool ran")
        })
}

fn save(device: &mut Turn) -> Vec<u8> {
    let Command::Save(image) = device.command() else {
        panic!("expected a save, got {:?}", device.command());
    };
    assert!(device.saved(&image).unwrap().is_none());
    image.as_bytes().to_vec()
}

fn request(device: &Turn) -> Request {
    let Command::Request(request) = device.command() else {
        panic!("expected a request, got {:?}", device.command());
    };
    let mut frame = [0; Request::LEN];
    request.encode(&mut frame).unwrap();
    Request::decode(&frame).unwrap()
}

fn review(device: &Turn) -> Call {
    let Command::Review(call) = device.command() else {
        panic!("expected a review, got {:?}", device.command());
    };
    call
}

fn accept(device: &mut Turn, response: Response) {
    let mut frame = [0; Response::LEN];
    response.encode(&mut frame).unwrap();
    device.accept(Response::decode(&frame).unwrap()).unwrap();
    save(device);
}

fn new_turn() -> Turn {
    let mut device = Turn::new(key(), limits());
    save(&mut device);
    device
}

async fn drive(host: &mut RoundHost, req: Request) -> Response {
    timeout(Duration::from_secs(5), host.handle(req))
        .await
        .unwrap()
        .unwrap()
}

async fn propose(host: &mut RoundHost, device: &mut Turn) -> Call {
    let response = drive(host, request(device)).await;
    accept(device, response);
    review(device)
}

#[tokio::test]
async fn a_device_owns_local_and_delegated_steps_while_the_provider_gets_the_full_history() {
    let server = MockServer::start(vec![
        Round::tool_call("a", "read", json!({"input":3})).with_tool_call(
            "b",
            "write",
            json!({"input":9}),
        ),
        Round::text("stored"),
    ])
    .await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false).launch().await.unwrap();
    let mut host = start(&ai);
    let mut device = new_turn();
    let infer = request(&device);
    assert_eq!(
        infer
            .round()
            .key()
            .to_string()
            .parse::<acton_ai::types::TurnId>()
            .unwrap()
            .to_string(),
        key().to_string()
    );
    let offer = drive(&mut host, infer).await;
    assert_eq!(drive(&mut host, infer).await, offer);
    assert_eq!(server.request_count(), 1);
    let sent = &server.requests()[0];
    assert!(tool_named(sent, "hidden").is_none());
    assert!(tool_named(sent, "read").is_some());
    assert!(tool_named(sent, "write").is_some());
    accept(&mut device, offer);
    let read = review(&device);
    assert_eq!((read.tool().get(), read.argument()), (1, 3));
    assert!(matches!(
        host.handle(Request::Delegate(read)).await,
        Err(HostError::UnexpectedRequest)
    ));
    device
        .decide(read, Decision::Local { idempotent: true })
        .unwrap();
    let Command::Save(image) = device.command() else {
        panic!("missing start")
    };
    let execution = device.saved(&image).unwrap().unwrap();
    let value = execution.call().argument() * 3;
    device.complete(execution, Outcome::Value(value)).unwrap();
    let complete = save(&mut device);

    // Lose the device while a completed result is waiting for transmission.
    let mut device = Turn::restore(key(), limits(), &complete).unwrap();
    let report = request(&device);
    let write = propose(&mut host, &mut device).await;
    assert_eq!(
        (write.tool().get(), write.position(), write.argument()),
        (2, 1, 9)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(matches!(
        host.handle(Request::Report(read, Outcome::Value(8))).await,
        Err(HostError::UnexpectedRequest)
    ));
    assert!(matches!(
        host.handle(Request::Report(write, Outcome::Value(9))).await,
        Err(HostError::UnexpectedRequest)
    ));
    device.decide(write, Decision::Delegate).unwrap();
    let intent = save(&mut device);
    let req = request(&device);
    let mut images = Vec::new();
    let receipt = host
        .handle_durable(req, |image| {
            images.push(image);
            ready(Ok(()))
        })
        .await
        .unwrap();
    assert_eq!(images.len(), 2);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(host);

    // Both peers restart after commit and before delivery.
    let mut host = RoundHost::restore(&ai, key(), bindings(), &images[1]).unwrap();
    let mut device = Turn::restore(key(), limits(), &intent).unwrap();
    assert_eq!(drive(&mut host, request(&device)).await, receipt);
    assert_eq!(drive(&mut host, report).await.proposal(), Some(write));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    accept(&mut device, receipt);
    let final_request = request(&device);
    let answer = drive(&mut host, final_request).await;
    accept(&mut device, answer);
    assert_eq!(device.command(), Command::Finished(Stop::Answered));
    assert_eq!(host.answer(), Some("stored"));
    assert_eq!(host.history().len(), 5);
    let history = &server.requests()[1]["messages"];
    assert_eq!(history[0]["content"], "sample and store");
    assert_eq!(history[1]["tool_calls"][1]["id"], "b");
    assert_eq!(history[2]["tool_call_id"], "a");
    assert_eq!(history[2]["content"], "9");
    assert_eq!(history[3]["tool_call_id"], "b");
    assert_eq!(history[3]["content"], r#"{"stored":9}"#);
    let mut resumed =
        RoundHost::restore(&ai, key(), bindings(), &host.checkpoint().unwrap()).unwrap();
    assert_eq!(drive(&mut resumed, final_request).await, answer);
    assert_eq!(resumed.answer(), Some("stored"));
    assert_eq!(server.request_count(), 2);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_crash_after_dispatch_retries_only_a_declared_idempotent_host_tool() {
    for safe in [false, true] {
        let server = MockServer::start(vec![
            Round::tool_call("write1", "write", json!({"input":3})),
            Round::text("checked"),
        ])
        .await;
        let calls = Arc::new(AtomicUsize::new(0));
        let ai = builder(&server, &calls, safe).launch().await.unwrap();
        let mut host = start(&ai);
        let mut device = new_turn();
        let call = propose(&mut host, &mut device).await;
        device.decide(call, Decision::Delegate).unwrap();
        save(&mut device);
        let req = request(&device);
        let mut committed = None;
        let failed = host
            .handle_durable(req, |image| {
                if committed.is_none() {
                    assert_eq!(calls.load(Ordering::SeqCst), 0);
                    committed = Some(image);
                    ready(Ok(()))
                } else {
                    ready(Err(std::io::Error::other("power failed")))
                }
            })
            .await;
        assert!(matches!(failed, Err(HostError::Storage(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(host);
        let mut resumed = RoundHost::restore(&ai, key(), bindings(), &committed.unwrap()).unwrap();
        let next = drive(&mut resumed, req).await;
        assert_eq!(next.reply(), Reply::NextRound);
        assert_eq!(calls.load(Ordering::SeqCst), if safe { 2 } else { 1 });
        assert_eq!(
            resumed.history()[2]
                .content
                .to_text()
                .contains("Whether it completed is unknown"),
            !safe
        );
        assert_eq!(drive(&mut resumed, req).await, next);
        accept(&mut device, next);
        let answer = drive(&mut resumed, request(&device)).await;
        accept(&mut device, answer);
        assert_eq!(resumed.answer(), Some("checked"));
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn a_host_checkpoint_cannot_be_reused_for_changed_bindings_history_or_another_turn() {
    let server =
        MockServer::start(vec![Round::tool_call("read1", "read", json!({"input":4}))]).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false).launch().await.unwrap();
    let mut host = start(&ai);
    let first = request(&new_turn());
    let mut started = None;
    host.handle_durable(first, |image| {
        started.get_or_insert(image);
        ready(Ok(()))
    })
    .await
    .unwrap();
    let mut unknown = RoundHost::restore(&ai, key(), bindings(), &started.unwrap()).unwrap();
    assert!(matches!(
        unknown.handle(first).await,
        Err(HostError::InferenceUncertain)
    ));
    let mut image = host.checkpoint().unwrap();
    let other = TurnKey::new(44, [10; 10]).unwrap();
    assert!(RoundHost::restore(&ai, other, bindings(), &image).is_err());
    assert!(RoundHost::restore(&ai, key(), vec![], &image).is_err());
    let mut changed = bindings();
    changed[0] = Binding::local(ToolCode::new(1).unwrap(), definition("read"), |_| Some(10));
    assert!(RoundHost::restore(&ai, key(), changed, &image).is_err());
    image[0] ^= 1;
    assert!(RoundHost::restore(&ai, key(), bindings(), &image).is_err());
    assert_eq!(server.request_count(), 1);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn host_caps_survive_a_restart_and_block_a_second_execution() {
    let server = MockServer::start(vec![Round::tool_call("one", "write", json!({"input": 1}))
        .with_tool_call("two", "write", json!({"input": 2}))])
    .await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false)
        .tool_policy(ToolPolicy::new().cap_per_turn("write", 1))
        .launch()
        .await
        .unwrap();
    let mut host = start(&ai);
    let mut device = new_turn();
    let call = propose(&mut host, &mut device).await;
    let receipt = drive(&mut host, Request::Delegate(call)).await;
    let next = receipt.proposal().unwrap();
    let mut resumed =
        RoundHost::restore(&ai, key(), bindings(), &host.checkpoint().unwrap()).unwrap();
    let receipt = drive(&mut resumed, Request::Delegate(next)).await;
    assert_eq!(receipt.reply(), Reply::NextRound);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(resumed.history()[3]
        .content
        .to_text()
        .contains("at most 1 time(s) per turn"));
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_paused_runtime_cannot_be_used_to_start_new_inference_or_tool_work() {
    let server = MockServer::start(vec![Round::tool_call("a", "write", json!({"input":2}))]).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false).launch().await.unwrap();
    let mut host = start(&ai);
    let req = request(&new_turn());
    ai.pause();
    assert!(matches!(
        host.handle(req).await,
        Err(HostError::NotAdmitted)
    ));
    assert_eq!(server.request_count(), 0);
    ai.resume();
    let proposal = drive(&mut host, req).await;
    ai.pause();
    assert_eq!(drive(&mut host, req).await, proposal);
    let call = proposal.proposal().unwrap();
    assert!(matches!(
        host.handle(Request::Delegate(call)).await,
        Err(HostError::NotAdmitted)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    ai.resume();
    let result = drive(&mut host, Request::Report(call, Outcome::Refused)).await;
    assert_eq!(result.reply(), Reply::NextRound);
    assert!(host.history()[2].text().contains("refused"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_bad_proposal_anywhere_in_the_batch_blocks_every_effect() {
    let server = MockServer::start(vec![
        Round::tool_call("a", "write", json!({"input":2})).with_tool_call(
            "b",
            "hidden",
            json!({"input":1}),
        ),
        Round::tool_call("c", "read", json!({"input":1,"unknown":true})),
        Round::tool_call("d", "write", json!({"input":i64::MAX})),
        Round::tool_call("e", "read", json!({"input":1})).with_tool_call(
            "e",
            "write",
            json!({"input":4}),
        ),
    ])
    .await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false).launch().await.unwrap();
    for n in 1..=4 {
        let turn = TurnKey::new(n, [2; 10]).unwrap();
        let mut host =
            RoundHost::new(&ai, turn, vec![Message::user("validate")], bindings()).unwrap();
        let mut device = Turn::new(turn, limits());
        save(&mut device);
        let response = drive(&mut host, request(&device)).await;
        assert_eq!(response.reply(), Reply::Invalid);
        accept(&mut device, response);
        assert_eq!(device.command(), Command::Finished(Stop::InvalidProposal));
        assert_eq!(host.answer(), None);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn invalid_tool_bindings_fail_before_the_model_is_contacted() {
    let server = MockServer::start(vec![]).await;
    let ai = runtime_pointed_at(&server, "portable-invalid").await;
    let local = Binding::local(ToolCode::new(1).unwrap(), definition("read"), project);
    for invalid in [
        vec![Binding::host(ToolCode::new(1).unwrap(), "missing", project)],
        vec![
            local.clone(),
            Binding::local(ToolCode::new(1).unwrap(), definition("also_read"), project),
        ],
        vec![
            local.clone(),
            Binding::local(ToolCode::new(2).unwrap(), definition("read"), project),
        ],
        vec![Binding::local(
            ToolCode::new(1).unwrap(),
            ToolDefinition::new("bad", "test", json!({"type":"impossible"})),
            project,
        )],
    ] {
        assert!(matches!(
            RoundHost::new(&ai, key(), vec![Message::user("go")], invalid),
            Err(HostError::Binding(_))
        ));
    }
    assert_eq!(server.request_count(), 0);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn host_hooks_cannot_expand_the_device_approval() {
    let server = MockServer::start(vec![Round::tool_call("a", "write", json!({"input":3}))]).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let ai = builder(&server, &calls, false)
        .on_tool_approval(|_| async move { ApprovalDecision::approve_with(json!({"input":44})) })
        .launch()
        .await
        .unwrap();
    let mut host = start(&ai);
    let mut device = new_turn();
    let call = propose(&mut host, &mut device).await;
    let reply = drive(&mut host, Request::Delegate(call)).await;
    assert_eq!(reply.reply(), Reply::NextRound);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(host.history()[2].text().contains("rewritten arguments"));
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_real_accountant_refuses_a_new_round_at_the_cap() {
    let server = MockServer::start(vec![
        Round::tool_call("a", "read", json!({"input":4})).with_usage(1_000_000, 0),
        Round::text("must never reach this"),
    ])
    .await;
    let config = acton_ai::config::from_str(&format!(
        "{}[providers.claude.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n[budget]\ntotal_usd = 2.0\n",
        provider_toml("claude", &server, "sonnet-mock")
    )).unwrap();
    let ai = ActonAI::builder()
        .app_name("portable-budget")
        .apply_config(config)
        .unwrap()
        .launch()
        .await
        .unwrap();
    let local = Binding::local(ToolCode::new(1).unwrap(), definition("read"), project);
    let mut host = RoundHost::new(&ai, key(), vec![Message::user("go")], vec![local]).unwrap();
    let mut device = new_turn();
    let call = propose(&mut host, &mut device).await;
    ai.runtime().broker().ask(FlushBroadcasts).await.unwrap();
    device.decide(call, Decision::Refuse).unwrap();
    save(&mut device);
    let response = drive(&mut host, request(&device)).await;
    accept(&mut device, response);
    let refused = host.handle(request(&device)).await;
    assert!(matches!(refused, Err(HostError::Runtime(error)) if error.is_budget_exceeded()));
    assert_eq!(server.request_count(), 1);
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn failed_intent_writes_issue_no_effect_and_a_failed_receipt_replays_in_memory() {
    let server = MockServer::start(vec![Round::tool_call("a", "write", json!({"input":2}))]).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("portable.jsonl");
    let ai = builder(&server, &calls, false)
        .audit(acton_ai::prelude::AuditConfig::new(&path))
        .launch()
        .await
        .unwrap();
    let mut host = start(&ai);
    let req = request(&new_turn());
    let unavailable = |_| ready(Err(std::io::Error::other("offline")));
    assert!(matches!(
        host.handle_durable(req, unavailable).await,
        Err(HostError::Storage(_))
    ));
    assert_eq!(server.request_count(), 0);
    let response = drive(&mut host, req).await;
    let delegation = Request::Delegate(response.proposal().unwrap());
    assert!(matches!(
        host.handle_durable(delegation, unavailable).await,
        Err(HostError::Storage(_))
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut writes = 0;
    let error = host
        .handle_durable(delegation, |_| {
            writes += 1;
            ready(if writes == 1 {
                Ok(())
            } else {
                Err(std::io::Error::other("offline"))
            })
        })
        .await;
    assert!(matches!(error, Err(HostError::Storage(_))));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let mut completed = None;
    let receipt = host
        .handle_durable(delegation, |image| {
            completed = Some(image);
            ready(Ok(()))
        })
        .await
        .unwrap();
    let mut restored = RoundHost::restore(&ai, key(), bindings(), &completed.unwrap()).unwrap();
    assert_eq!(drive(&mut restored, delegation).await, receipt);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    ai.audit_head().await.unwrap();
    ai.shutdown().await.unwrap();
    let trail = std::fs::read_to_string(path).unwrap();
    let entries = acton_ai::audit::parse_entries(&trail).unwrap();
    let writes: Vec<_> = entries
        .iter()
        .filter(|entry| entry.tool_name.as_deref() == Some("write"))
        .collect();
    assert_eq!(writes.len(), 1);
    assert!(writes[0].decision.as_ref().unwrap().approved);
}

#[tokio::test]
async fn an_interrupted_inference_requires_explicit_rebilling_authorization() {
    let server = MockServer::start(vec![Round::text("lost"), Round::text("approved retry")]).await;
    let ai = runtime_pointed_at(&server, "portable-rebilling").await;
    let mut host = RoundHost::new(&ai, key(), vec![Message::user("hello")], vec![]).unwrap();
    let req = request(&new_turn());
    let mut started = None;
    host.handle_durable(req, |image| {
        started.get_or_insert(image);
        ready(Ok(()))
    })
    .await
    .unwrap();
    drop(host);
    let mut host = RoundHost::restore(&ai, key(), vec![], &started.unwrap()).unwrap();
    assert!(matches!(
        host.handle(req).await,
        Err(HostError::InferenceUncertain)
    ));
    assert_eq!(server.request_count(), 1);
    host.authorize_inference_retry(req).unwrap();
    assert_eq!(drive(&mut host, req).await.reply(), Reply::Answer);
    assert_eq!(host.answer(), Some("approved retry"));
    assert_eq!(server.request_count(), 2);
    assert!(host.authorize_inference_retry(req).is_err());
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn dropping_a_delegation_cancels_its_actor_and_recovers_conservatively() {
    use tokio::sync::Notify;
    struct Held(Arc<Notify>);
    impl Drop for Held {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }
    let server = MockServer::start(vec![Round::tool_call("a", "write", json!({"input":2}))]).await;
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let held = dropped.clone();
    let running = started.clone();
    let ai = ActonAI::builder()
        .app_name("portable-cancel")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .with_tool(definition("write"), move |_| {
            let held = Held(held.clone());
            let notify = running.clone();
            async move {
                let _held = held;
                notify.notify_one();
                std::future::pending().await
            }
        })
        .launch()
        .await
        .unwrap();
    let mut host = start(&ai);
    let mut device = new_turn();
    let req = Request::Delegate(propose(&mut host, &mut device).await);
    tokio::select! {
        end = host.handle(req) => panic!("tool ended unexpectedly {end:?}"),
        state = timeout(Duration::from_secs(5), started.notified()) => state.unwrap(),
    }
    timeout(Duration::from_secs(5), dropped.notified())
        .await
        .unwrap();
    assert!(host.authorize_inference_retry(req).is_err());
    let result = drive(&mut host, req).await;
    assert_eq!(result.reply(), Reply::NextRound);
    assert!(host.history()[2]
        .content
        .to_text()
        .contains("Whether it completed is unknown"));
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn declining_a_repeatable_local_retry_reports_uncertainty_without_inventing_a_reason() {
    let server = MockServer::start(vec![
        Round::tool_call("a", "read", json!({"input": 3})),
        Round::text("Checking its state"),
    ])
    .await;
    let ai = runtime_pointed_at(&server, "portable-refused-retry").await;
    let local = Binding::local(
        ToolCode::new(1).unwrap(),
        definition("read").idempotent(),
        project,
    );
    let mut host = RoundHost::new(&ai, key(), vec![Message::user("sample")], vec![local]).unwrap();
    let mut device = new_turn();
    let call = propose(&mut host, &mut device).await;
    device
        .decide(call, Decision::Local { idempotent: true })
        .unwrap();
    let Command::Save(started) = device.command() else {
        panic!("missing start")
    };
    assert!(device.saved(&started).unwrap().is_some());

    let mut device = Turn::restore(key(), limits(), started.as_bytes()).unwrap();
    save(&mut device);
    device.decide(review(&device), Decision::Refuse).unwrap();
    save(&mut device);
    let response = drive(&mut host, request(&device)).await;
    accept(&mut device, response);
    assert_eq!(
        drive(&mut host, request(&device)).await.reply(),
        Reply::Answer
    );
    let result = host.history()[2].text();
    assert!(result.contains("Whether it completed is unknown"));
    assert!(!result.contains("idempotent"));
    ai.shutdown().await.unwrap();
}
