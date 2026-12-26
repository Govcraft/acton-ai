//! `ActonAI::shutdown_with_usage`: the usage read as a runtime stops holds
//! every request the runtime sent, also one that was still running when
//! the call was made.

mod mock_llm;

use mock_llm::{runtime_pointed_at, MockServer, Round};
use std::time::Duration;

/// An answer that takes about `words * pause` to arrive.
fn slow_answer(words: usize, pause: Duration) -> Round {
    let text = vec!["word"; words].join(" ");
    Round::text_by_word(&text).paced(pause).with_usage(40, 9)
}

#[tokio::test]
async fn a_request_still_streaming_is_waited_for_and_counted() {
    let server = MockServer::start(vec![slow_answer(10, Duration::from_millis(40))]).await;
    let ai = runtime_pointed_at(&server, "final-usage-waits").await;

    let asking = ai.clone();
    let turn = tokio::spawn(async move { asking.prompt("go").collect().await });
    // The request is with the server before the runtime is asked to stop.
    while server.request_count() == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let last = ai
        .shutdown_with_usage(Duration::from_secs(20))
        .await
        .expect("clean shutdown");

    assert!(last.settled, "the request ended inside the limit");
    let usage = last.usage.expect("usage is tracked");
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.totals.input_tokens, 40);
    assert_eq!(usage.totals.output_tokens, 9);
    assert_eq!(usage.to_carry().providers.len(), 1);
    let answered = turn.await.expect("the task ran");
    assert!(answered.is_ok(), "the turn finished: {answered:?}");
}

#[tokio::test]
async fn a_request_whose_caller_left_is_waited_for_too() {
    // Not seen by a wait built on the stream's start and end: the caller is
    // gone, and the provider still has to let go of the request.
    let server = MockServer::start(vec![slow_answer(200, Duration::from_millis(20))]).await;
    let ai = runtime_pointed_at(&server, "final-usage-cancelled").await;

    let asking = ai.clone();
    let turn = tokio::spawn(async move { asking.prompt("go").collect().await });
    while server.request_count() == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    turn.abort();
    let _ = turn.await;

    let last = ai
        .shutdown_with_usage(Duration::from_secs(20))
        .await
        .expect("clean shutdown");

    assert!(last.settled, "the provider let go of it inside the limit");
    let usage = last.usage.expect("usage is tracked");
    assert_eq!(usage.requests, 1, "the request it sent is on the books");
}

#[tokio::test]
async fn when_the_limit_passes_the_usage_is_read_as_it_stands_and_says_so() {
    let server = MockServer::start(vec![slow_answer(400, Duration::from_millis(50))]).await;
    let ai = runtime_pointed_at(&server, "final-usage-limit").await;

    let asking = ai.clone();
    let turn = tokio::spawn(async move { asking.prompt("go").collect().await });
    while server.request_count() == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let last = ai
        .shutdown_with_usage(Duration::from_millis(100))
        .await
        .expect("clean shutdown");

    assert!(
        !last.settled,
        "twenty seconds of answer do not fit in 100 ms"
    );
    assert!(last.usage.is_some(), "the books are still read");
    let _ = turn.await;
}

#[tokio::test]
async fn with_nothing_running_it_answers_at_once_and_refuses_new_work() {
    let server = MockServer::start(vec![Round::text("done").with_usage(7, 2)]).await;
    let ai = runtime_pointed_at(&server, "final-usage-idle").await;
    ai.prompt("go").collect().await.expect("an answer");
    let other = ai.clone();

    let started = std::time::Instant::now();
    let last = ai
        .shutdown_with_usage(Duration::from_secs(20))
        .await
        .expect("clean shutdown");

    assert!(last.settled);
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(last.usage.expect("usage").totals.input_tokens, 7);
    assert!(
        other.prompt("more").collect().await.is_err(),
        "a stopped runtime takes no prompt"
    );
}
