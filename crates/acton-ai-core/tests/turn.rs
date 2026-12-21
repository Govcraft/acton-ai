use acton_ai_core::{
    next_round, Call, Checkpoint, Command, Decision, Error, Execution, Limits, Outcome, Reply,
    Request, Response, Stop, ToolCode, Turn, TurnKey,
};

fn key() -> TurnKey {
    TurnKey::new(45, [12; 10]).unwrap()
}

fn limits() -> Limits {
    Limits::new(3, 4).unwrap()
}

fn checkpoint(turn: &Turn) -> Checkpoint {
    match turn.command() {
        Command::Save(image) => image,
        other => panic!("expected Save, got {other:?}"),
    }
}

fn save(turn: &mut Turn) -> Checkpoint {
    let image = checkpoint(turn);
    assert!(turn.saved(&image).unwrap().is_none());
    image
}

fn request(turn: &Turn) -> Request {
    match turn.command() {
        Command::Request(req) => req,
        other => panic!("expected Request, got {other:?}"),
    }
}

fn propose(turn: &mut Turn, argument: i32) -> Response {
    let response = Response::new(
        request(turn),
        Reply::Tool {
            tool: ToolCode::new(9).unwrap(),
            argument,
        },
    )
    .unwrap();
    turn.accept(response).unwrap();
    response
}

fn review(turn: &Turn) -> Call {
    match turn.command() {
        Command::Review(call) => call,
        other => panic!("expected Review, got {other:?}"),
    }
}

fn start(idempotent: bool) -> (Turn, Checkpoint, Execution) {
    let mut turn = Turn::new(key(), limits());
    save(&mut turn);
    propose(&mut turn, 10);
    save(&mut turn);
    turn.decide(review(&turn), Decision::Local { idempotent })
        .unwrap();
    let started = checkpoint(&turn);
    let execution = turn.saved(&started).unwrap().unwrap();
    assert_eq!(turn.command(), Command::Waiting);
    (turn, started, execution)
}

fn resume(image: &Checkpoint) -> Turn {
    Turn::restore(key(), limits(), image.as_bytes()).unwrap()
}

#[test]
fn identity_is_the_host_turn_typeid_and_time_is_injected() {
    let id = key().to_string();
    assert!(id.starts_with("turn_"));
    assert_eq!(id.parse::<TurnKey>(), Ok(key()));
    assert_eq!(
        id.replace("turn_", "chat_").parse::<TurnKey>(),
        Err(Error::InvalidKey)
    );
    assert_eq!(TurnKey::new(u64::MAX, [0; 10]), Err(Error::InvalidKey));
    assert_eq!(ToolCode::new(0), Err(Error::InvalidTool));
    assert_eq!(Limits::new(0, 0), Err(Error::InvalidLimits));
    assert_eq!(next_round(usize::MAX, usize::MAX), None);
}

#[test]
fn only_the_exact_save_can_issue_an_execution_permit() {
    let mut turn = Turn::new(key(), limits());
    let first = save(&mut turn);
    let call = propose(&mut turn, -20).proposal().unwrap();
    let decision = Decision::Local { idempotent: false };
    assert_eq!(turn.decide(call, decision), Err(Error::UnexpectedEvent));
    let pending = save(&mut turn);
    assert_eq!(review(&resume(&pending)), call);
    turn.decide(call, decision).unwrap();
    let started = checkpoint(&turn);
    assert_eq!(turn.saved(&first).unwrap_err(), Error::UnexpectedSave);
    assert_eq!(turn.saved(&pending).unwrap_err(), Error::UnexpectedSave);
    assert_eq!(turn.command(), Command::Save(started));
    let permit = turn.saved(&started).unwrap().unwrap();
    assert_eq!(permit.call(), call);
    assert_eq!(turn.saved(&started).unwrap_err(), Error::UnexpectedSave);
    assert_eq!(turn.decide(call, decision), Err(Error::UnexpectedEvent));
    turn.complete(permit, Outcome::Value(42)).unwrap();
    let done = save(&mut turn);
    assert_eq!(
        request(&resume(&done)),
        Request::Report(call, Outcome::Value(42))
    );
}

#[test]
fn an_interrupted_non_idempotent_attempt_reports_uncertainty_without_another_permit() {
    let (_, started, permit) = start(false);
    let mut turn = resume(&started);
    let report = save(&mut turn);
    assert_eq!(
        request(&resume(&report)),
        Request::Report(permit.call(), Outcome::Uncertain)
    );
    assert_eq!(
        turn.complete(permit, Outcome::Value(2)),
        Err(Error::UnexpectedEvent)
    );
}

#[test]
fn retry_requires_renewed_local_authority_and_cannot_change_placement() {
    let (_, started, permit) = start(true);
    let mut turn = resume(&started);
    let pending_again = save(&mut turn);
    let mut recovered = resume(&pending_again);
    let call = review(&recovered);
    assert_eq!(call, permit.call());
    for decision in [Decision::Delegate, Decision::Local { idempotent: false }] {
        assert_eq!(recovered.decide(call, decision), Err(Error::UnsafeRetry));
    }
    recovered.decide(call, Decision::Refuse).unwrap();
    save(&mut recovered);
    assert_eq!(
        request(&recovered),
        Request::Report(call, Outcome::Uncertain)
    );
    turn.decide(call, Decision::Local { idempotent: true })
        .unwrap();
    let next = checkpoint(&turn);
    let permit = turn.saved(&next).unwrap().unwrap();
    turn.complete(permit, Outcome::Failed).unwrap();
    save(&mut turn);
    assert_eq!(request(&turn), Request::Report(call, Outcome::Failed));
}

#[test]
fn multiple_calls_are_ordered_and_delayed_replies_cannot_advance_another_step() {
    let mut turn = Turn::new(key(), limits());
    let mut other = Turn::new(TurnKey::new(44, [12; 10]).unwrap(), limits());
    save(&mut turn);
    save(&mut other);
    let foreign = Response::new(request(&other), Reply::Answer).unwrap();
    assert_eq!(turn.accept(foreign), Err(Error::UnexpectedEvent));
    let first = propose(&mut turn, 0);
    save(&mut turn);
    let one = review(&turn);
    assert_eq!(one.position(), 0);
    turn.decide(one, Decision::Refuse).unwrap();
    save(&mut turn);
    let wrong = Response::new(Request::Report(one, Outcome::Value(11)), Reply::NextRound).unwrap();
    assert_eq!(turn.accept(wrong), Err(Error::UnexpectedEvent));
    assert_eq!(request(&turn), Request::Report(one, Outcome::Refused));
    let second = propose(&mut turn, 0);
    assert_eq!(turn.accept(second), Err(Error::UnexpectedEvent));
    save(&mut turn);
    let two = review(&turn);
    assert_eq!(two.position(), 1);
    assert_eq!(
        turn.decide(one, Decision::Delegate),
        Err(Error::UnexpectedEvent)
    );
    turn.decide(two, Decision::Delegate).unwrap();
    let sent = save(&mut turn);
    let mut turn = resume(&sent);
    assert_eq!(request(&turn), Request::Delegate(two));
    turn.accept(Response::new(request(&turn), Reply::NextRound).unwrap())
        .unwrap();
    save(&mut turn);
    assert_eq!(request(&turn).round().number(), 2);
    assert_eq!(turn.accept(first), Err(Error::UnexpectedEvent));
    let answer = Response::new(request(&turn), Reply::Answer).unwrap();
    turn.accept(answer).unwrap();
    let done = save(&mut turn);
    assert_eq!(resume(&done).command(), Command::Finished(Stop::Answered));
}

#[test]
fn cancellation_is_terminal_even_with_a_late_completion_or_reply() {
    let (mut turn, started, permit) = start(true);
    turn.cancel();
    let cancelled = save(&mut turn);
    assert_eq!(
        turn.complete(permit, Outcome::Failed),
        Err(Error::UnexpectedEvent)
    );
    assert_eq!(turn.saved(&started).unwrap_err(), Error::UnexpectedSave);
    assert_eq!(
        resume(&cancelled).command(),
        Command::Finished(Stop::Cancelled)
    );
    let mut turn = Turn::new(key(), limits());
    save(&mut turn);
    let response = Response::new(request(&turn), Reply::Answer).unwrap();
    turn.cancel();
    assert_eq!(turn.accept(response), Err(Error::UnexpectedEvent));
    save(&mut turn);
    turn.cancel();
    assert_eq!(turn.command(), Command::Finished(Stop::Cancelled));
}

#[test]
fn device_caps_include_refused_calls_and_all_rounds() {
    for (rounds, calls, last_reply, stop) in [
        (1, 1, Reply::NextRound, Stop::RoundLimit),
        (
            2,
            1,
            Reply::Tool {
                tool: ToolCode::new(1).unwrap(),
                argument: 0,
            },
            Stop::CallLimit,
        ),
        (1, 0, Reply::Invalid, Stop::CallLimit),
        (1, 1, Reply::Invalid, Stop::InvalidProposal),
    ] {
        let limits = Limits::new(rounds, calls).unwrap();
        let mut turn = Turn::new(key(), limits);
        save(&mut turn);
        propose(&mut turn, 4);
        if calls != 0 {
            save(&mut turn);
            turn.decide(review(&turn), Decision::Refuse).unwrap();
            save(&mut turn);
            turn.accept(Response::new(request(&turn), last_reply).unwrap())
                .unwrap();
        }
        let image = save(&mut turn);
        let resumed = Turn::restore(key(), limits, image.as_bytes()).unwrap();
        assert_eq!(resumed.command(), Command::Finished(stop));
    }
}

#[test]
fn damaged_wrong_turn_or_mismatched_policy_checkpoints_fail_closed() {
    let (_, started, _) = start(false);
    let image = started.as_bytes();
    assert_eq!(image.len(), 44);
    assert!(Turn::restore(key(), limits(), &image[1..]).is_err());
    assert!(Turn::restore(key(), Limits::new(3, 5).unwrap(), image).is_err());
    assert!(Turn::restore(TurnKey::new(2, [0; 10]).unwrap(), limits(), image).is_err());
    for i in 0..image.len() * 8 {
        let mut flipped = *image;
        flipped[i / 8] ^= 1 << (i % 8);
        assert_eq!(
            Turn::restore(key(), limits(), &flipped).unwrap_err(),
            Error::InvalidCheckpoint
        );
    }
}

#[test]
fn codecs_are_canonical_bounded_and_strict_about_length_tags_and_padding() {
    let mut turn = Turn::new(key(), limits());
    save(&mut turn);
    let infer = request(&turn);
    let tool = propose(&mut turn, i32::MIN);
    let call = tool.proposal().unwrap();
    for req in [
        infer,
        Request::Delegate(call),
        Request::Report(call, Outcome::Refused),
        Request::Report(call, Outcome::Failed),
        Request::Report(call, Outcome::Value(i32::MAX)),
        Request::Report(call, Outcome::Uncertain),
    ] {
        let mut buf = [0xff; 64];
        assert_eq!(req.encode(&mut buf), Ok(33));
        assert_eq!(buf[33], 0xff);
        assert_eq!(Request::decode(&buf[..33]), Ok(req));
        assert!(Request::decode(&buf).is_err());
        for size in 0..33 {
            assert_eq!(req.encode(&mut buf[..size]), Err(Error::BufferTooSmall));
            assert!(Request::decode(&buf[..size]).is_err());
        }
        buf[0] += 1;
        assert!(Request::decode(&buf[..33]).is_err());
        if matches!(req, Request::Infer(_) | Request::Delegate(_)) {
            buf[0] = 1;
            buf[32] = 1;
            assert!(Request::decode(&buf[..33]).is_err());
        }
        for reply in [
            Reply::Answer,
            Reply::NextRound,
            Reply::Invalid,
            tool.reply(),
        ] {
            let response = Response::new(req, reply);
            if matches!(
                (req, reply),
                (Request::Infer(_), Reply::NextRound)
                    | (Request::Delegate(_) | Request::Report(..), Reply::Answer)
            ) {
                assert_eq!(response, Err(Error::InvalidFrame));
                continue;
            }
            let response = response.unwrap();
            assert_eq!(response.encode(&mut buf), Ok(40));
            assert_eq!(Response::decode(&buf[..40]), Ok(response));
            assert!(Response::decode(&buf).is_err());
            assert!(Request::decode(&buf[..33]).is_err());
            for size in 0..40 {
                assert_eq!(
                    response.encode(&mut buf[..size]),
                    Err(Error::BufferTooSmall)
                );
                assert!(Response::decode(&buf[..size]).is_err());
            }
            buf[0] = 0;
            assert!(Response::decode(&buf[..40]).is_err());
        }
    }
}
