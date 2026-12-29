//! Pins the wire format, which has to keep matching what real clients parse.

use super::*;

/// Pins the SSE shape this harness renders.
///
/// Every suite that uses the mock is really asserting against the parser in
/// `crates/acton-llm/src/openai.rs`. This test is the thing that notices when
/// the two drift.
#[test]
fn scripted_rounds_render_the_wire_shape_the_client_parses() {
    let body = Round::text("hello")
        .with_tool_call("call_1", "echo", json!({"value": "hi"}))
        .with_cached_usage(100, 5, 40)
        .sse_events()
        .concat();

    let chunks: Vec<Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("every chunk must be valid JSON"))
        .collect();

    // Tool-call arguments ride as a JSON-encoded *string*, not an object.
    let tool_call = &chunks[1]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(
        tool_call["function"]["arguments"],
        json!(r#"{"value":"hi"}"#)
    );

    // A round with tool calls must finish as `tool_calls`, or the client
    // never flushes the accumulated call.
    let finish = &chunks[2];
    assert_eq!(finish["choices"][0]["finish_reason"], json!("tool_calls"));

    // The usage chunk comes *after* the finish chunk and carries an EMPTY
    // `choices` array — the case the parser has to tolerate.
    let usage = chunks.last().expect("a usage chunk must be present");
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], json!(100));
    assert_eq!(usage["usage"]["completion_tokens"], json!(5));
    assert_eq!(
        usage["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(40)
    );

    // `Round::with_usage` is the same path with no cache split.
    let plain = Round::text("hi")
        .with_usage(7, 8)
        .with_reasoning("plan", 3)
        .sse_events()
        .concat();
    assert!(plain.contains(r#""reasoning_content":"plan""#), "{plain}");
    assert!(
        plain.contains(r#""completion_tokens_details":{"reasoning_tokens":3}"#),
        "{plain}"
    );
    assert!(plain.contains(r#""prompt_tokens":7"#), "{plain}");
    let repeated = Round::text("hi")
        .with_usage(7, 8)
        .with_usage_finish_reason("stop")
        .sse_events()
        .concat();
    assert_eq!(repeated.matches(r#""finish_reason":"stop""#).count(), 2);
    let truncated = Round::text("partial")
        .with_finish_reason("length")
        .sse_events()
        .concat();
    assert!(
        truncated.contains(r#""finish_reason":"length""#),
        "{truncated}"
    );
    assert!(
        plain.ends_with("data: [DONE]\n\n"),
        "the stream must terminate"
    );
}

/// Neither API's stream says that it is over, or that anything is wrong.
#[test]
fn a_round_that_breaks_off_ends_with_its_text() {
    let round = Round::breaks_off("The salt");
    let body = round.sse_events().concat();
    assert!(body.contains(r#""content":"The salt""#), "{body}");
    for word in ["[DONE]", "finish_reason", "error"] {
        assert!(!body.contains(word), "{word}: {body}");
    }
    let body = round.response_events().concat();
    assert!(body.contains("The salt"), "{body}");
    for word in ["response.completed", "response.failed"] {
        assert!(!body.contains(word), "{word}: {body}");
    }
}

/// Pins the shape of a stream that dies mid-flight.
///
/// The whole point of [`Round::mid_stream_error`] is what it does NOT send:
/// no finish chunk, no `[DONE]` sentinel — the in-band error event is the
/// last thing on the wire, exactly as a hosted provider's dropped stream
/// looks after the 200 headers have already gone out.
#[test]
fn a_mid_stream_error_round_dies_without_finishing() {
    let body = Round::mid_stream_error("partial ", "connection reset")
        .sse_events()
        .concat();

    assert!(body.contains(r#""content":"partial ""#), "{body}");
    assert!(
        body.contains(r#""message":"connection reset""#),
        "the error event must carry the scripted message: {body}"
    );
    assert!(
        !body.contains("[DONE]") && !body.contains("finish_reason"),
        "a dying stream must never look finished: {body}"
    );
}

#[test]
fn request_helpers_read_a_captured_body() {
    let request = json!({
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "call_1", "content": "42"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "echo", "parameters": {"type": "object"}}},
        ],
    });
    assert!(tool_named(&request, "echo").is_some());
    assert!(tool_named(&request, "missing").is_none());
    assert_eq!(tool_results(&request), ["42"]);
    assert!(tool_named(&json!({}), "echo").is_none());
    assert!(tool_results(&json!({})).is_empty());
}

/// Pins the failure shapes the harness serves, and that the client turns each
/// into the error the failover machinery keys off.
///
/// A 500 must be terminal and a 429 must carry its `retry-after`; if either
/// drifts, the circuit-breaker and degradation suites would still pass while
/// testing something else entirely.
#[tokio::test]
async fn scripted_failures_come_back_as_the_statuses_they_claim() {
    let server = MockServer::start(vec![
        Round::server_error(),
        Round::rate_limited(7),
        Round::text("recovered"),
    ])
    .await;
    let url = format!("{}/chat/completions", server.base_url());
    let client = reqwest::Client::new();
    let body = json!({"model": "mock-model", "messages": []});

    let first = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(first.status().as_u16(), 500);
    assert!(
        first.headers().get(header::RETRY_AFTER).is_none(),
        "a 500 must not look retriable"
    );

    let second = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(second.status().as_u16(), 429);
    assert_eq!(
        second
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("7"),
        "without this header the client has no rate limit to honour"
    );

    // A failure round consumes its slot, so the script advances past it.
    let third = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("the mock must answer");
    assert_eq!(third.status().as_u16(), 200);

    assert_eq!(
        server.models_requested(),
        vec![
            "mock-model".to_string(),
            "mock-model".to_string(),
            "mock-model".to_string()
        ],
        "every request, including the refused ones, is logged with its model"
    );
}

/// A request that does not ask for a stream has to see the same round.
#[tokio::test]
async fn a_whole_response_carries_everything_the_round_scripted() {
    let server = MockServer::start(vec![
        Round::text("hi")
            .with_reasoning("plan", 3)
            .with_cached_usage(100, 5, 40),
        Round::text("no usage"),
        Round::mid_stream_error("partial", "connection reset"),
    ])
    .await;
    let post = || async {
        reqwest::Client::new()
            .post(format!("{}/chat/completions", server.base_url()))
            .json(&json!({"model": "mock-model", "messages": []}))
            .send()
            .await
            .expect("the mock must answer")
    };

    let full: Value = post().await.json().await.expect("JSON");
    let message = &full["choices"][0]["message"];
    assert_eq!(message["content"], "hi");
    assert_eq!(message["reasoning_content"], "plan");
    let usage = &full["usage"];
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 40);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 3);

    let silent: Value = post().await.json().await.expect("JSON");
    assert_eq!(silent["usage"], Value::Null);
    assert_eq!(server.remaining_rounds(), 1);

    let broken = post().await;
    assert_eq!(broken.status().as_u16(), 500);
    let broken: Value = broken.json().await.expect("JSON");
    assert_eq!(broken["error"]["message"], "connection reset");
}

#[tokio::test]
async fn a_request_past_the_script_is_an_error_not_a_hang() {
    let server = MockServer::start(vec![]).await;
    let response = reqwest::Client::new()
        .post(format!("{}/chat/completions", server.base_url()))
        .json(&json!({"model": "mock-model", "messages": []}))
        .send()
        .await
        .expect("the mock must answer");

    assert_eq!(response.status().as_u16(), 500);
    let body = response.text().await.expect("a body");
    assert!(body.contains("no scripted round #0"), "{body}");
    assert_eq!(server.request_count(), 1);
    assert_eq!(server.remaining_rounds(), 0);
}

/// The text deltas of a rendered stream, in order.
fn deltas(sse: &str) -> Vec<String> {
    sse.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<Value>(data).expect("every chunk must be valid JSON"))
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect()
}

#[test]
fn a_chunked_answer_goes_out_one_event_a_piece() {
    let round = Round::text_chunks(["Hel", "lo, ", "world"]);

    assert_eq!(
        deltas(&round.sse_events().concat()),
        ["Hel", "lo, ", "world"]
    );
    // A request that asked for no stream still gets the whole answer.
    assert_eq!(
        round.to_completion()["choices"][0]["message"]["content"],
        json!("Hello, world")
    );
}

#[test]
fn an_answer_by_word_joins_back_into_the_text_it_was_given() {
    for text in [
        "one two  three\nfour",
        "  leading and trailing  ",
        "word",
        "naïve café\tτέλος",
        " ",
        "",
    ] {
        let pieces = words(text);
        assert_eq!(pieces.concat(), text, "{text:?}");
        assert!(pieces.iter().all(|piece| !piece.is_empty()), "{text:?}");
    }
    assert_eq!(words("one two  three"), ["one", " two", "  three"]);
    assert_eq!(
        deltas(&Round::text_by_word("a slow answer").sse_events().concat()),
        ["a", " slow", " answer"]
    );
}

async fn ask(server: &MockServer, stream: bool) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{}/chat/completions", server.base_url()))
        .json(&json!({"model": "mock-model", "stream": stream, "messages": []}))
        .send()
        .await
        .expect("the mock must answer")
}

#[tokio::test]
async fn a_paced_round_arrives_over_time_and_whole() {
    let pause = Duration::from_millis(40);
    // Three words, a finish and the end marker: four waits between them.
    let server = MockServer::start(vec![Round::text_by_word("one two three").paced(pause)]).await;

    let started = std::time::Instant::now();
    let mut response = ask(&server, true).await;
    let mut body = String::new();
    let mut first_piece_after = None;
    while let Some(piece) = response.chunk().await.expect("the stream must not break") {
        first_piece_after.get_or_insert_with(|| started.elapsed());
        body.push_str(std::str::from_utf8(&piece).expect("UTF-8"));
    }
    let whole = started.elapsed();

    assert_eq!(deltas(&body), ["one", " two", " three"]);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    assert!(whole >= pause * 4, "the stream took only {whole:?}");
    // The first word is not held back until the rest is ready.
    let first = first_piece_after.expect("at least one piece");
    assert!(
        whole - first >= pause * 3,
        "first {first:?}, whole {whole:?}"
    );
}

#[tokio::test]
async fn a_paced_round_does_not_slow_a_request_for_a_whole_response() {
    let server = MockServer::start(vec![
        Round::text_by_word("one two three").paced(Duration::from_secs(3600))
    ])
    .await;

    let whole: Value = tokio::time::timeout(Duration::from_secs(30), ask(&server, false))
        .await
        .expect("a whole response must not wait for the pace")
        .json()
        .await
        .expect("JSON");
    assert_eq!(whole["choices"][0]["message"]["content"], "one two three");
}

#[tokio::test]
async fn a_looping_server_starts_its_script_again() {
    let server = MockServer::start_looping(vec![Round::text("first"), Round::text("second")]).await;

    let mut answers = Vec::new();
    for _ in 0..5 {
        let response = ask(&server, true).await;
        assert_eq!(response.status().as_u16(), 200);
        answers.push(deltas(&response.text().await.expect("a body")).concat());
    }

    assert_eq!(answers, ["first", "second", "first", "second", "first"]);
    assert_eq!(server.request_count(), 5);
    assert_eq!(server.remaining_rounds(), 0);
}

#[tokio::test]
async fn a_looping_server_with_no_script_still_says_so() {
    let server = MockServer::start_looping(vec![]).await;
    assert_eq!(ask(&server, true).await.status().as_u16(), 500);
}

#[test]
fn a_round_says_the_same_over_both_apis() {
    let round = Round::tool_call("call_1", "add", json!({"a": 1}))
        .with_reasoning("Think.", 4)
        .with_cached_usage(10, 6, 3);
    let response = round.to_response();
    assert_eq!(response["status"], "completed");
    assert_eq!(response["output"][0]["type"], "reasoning");
    assert_eq!(response["output"][1]["call_id"], "call_1");
    assert_eq!(response["output"][1]["arguments"], "{\"a\":1}");
    assert_eq!(
        response["usage"]["input_tokens_details"]["cached_tokens"],
        3
    );

    let events = round.response_events();
    let last = events.last().expect("a stream has an end");
    assert!(last.starts_with("event: response.completed\n"), "{last}");
    let died = Round::mid_stream_error("partial", "connection reset").response_events();
    assert!(died.concat().contains("partial"));
    assert!(died
        .last()
        .is_some_and(|last| last.starts_with("event: response.failed\n")));
    let cut_off = Round::text("partial").with_finish_reason("length");
    assert_eq!(cut_off.to_response()["status"], "incomplete");
}

#[test]
fn a_field_of_chat_completions_is_refused_by_name() {
    let error = responses::objection(&json!({"input": [], "seed": 7})).expect("it is refused");
    assert_eq!(error["error"]["param"], "seed");
    assert_eq!(responses::objection(&json!({"input": []})), None);
}

#[test]
fn a_recorded_request_reads_the_same_over_both_apis() {
    let responses = json!({
        "tools": [{"type": "function", "name": "add"}],
        "input": [{"type": "function_call_output", "call_id": "call_1", "output": "3"}],
    });
    assert!(tool_named(&responses, "add").is_some());
    assert_eq!(tool_results(&responses), ["3"]);
}
