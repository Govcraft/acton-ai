#![cfg(feature = "transport")]

//! An answer in a fixed form, from Claude models that can be forced to call
//! a tool and from those that refuse it.

mod claude;

use acton_llm::{
    ClientRequest, LLMClient, LLMError, LLMStreamEvent, Message, ProviderConfig, ReasoningEffort,
    ResponseFormat, SamplingParams, StopReason, ToolCall, ToolChoice, ToolDefinition,
};
use claude::Claude;
use futures::StreamExt;
use serde_json::{json, Value};

fn tool(name: &str, field: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: format!("{name} it."),
        input_schema: json!({
            "type": "object",
            "properties": {field: {"type": "integer", "minimum": 1}},
            "required": [field],
        }),
        idempotent: false,
        parallel: false,
    }
}

/// The schema of `tool("…", field)` as Anthropic takes it.
fn accepted(field: &str) -> Value {
    json!({
        "type": "object",
        "properties": {field: {"type": "integer",
                               "description": "Must satisfy {\"minimum\":1}."}},
        "required": [field],
        "additionalProperties": false,
    })
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn thinking() -> Value {
    json!({"type": "thinking", "thinking": "One.", "signature": "c2lnbmVk"})
}

/// What a caller gets of a reply.
#[derive(Debug, PartialEq)]
struct Got {
    text: String,
    calls: Vec<(String, Value)>,
    stop_reason: StopReason,
    message: Message,
}

async fn ask(
    client: &dyn LLMClient,
    request: ClientRequest<'_>,
    streams: bool,
) -> Result<Got, LLMError> {
    let (mut text, mut calls, mut state) = (String::new(), Vec::<ToolCall>::new(), None);
    let mut ended = None;
    if streams {
        let mut stream = client.send_streaming_request(request).await?;
        while let Some(event) = stream.next().await {
            match event? {
                LLMStreamEvent::Token { text: more } => text.push_str(&more),
                LLMStreamEvent::ToolCall { tool_call } => calls.push(tool_call),
                LLMStreamEvent::ReasoningState { state: kept } => state = Some(kept),
                LLMStreamEvent::End { stop_reason, usage } => {
                    assert_eq!(usage.output_tokens, 2);
                    // The end of the connection reads as another end.
                    ended.get_or_insert(stop_reason);
                }
                _ => {}
            }
        }
    } else {
        let reply = client.send_request(request).await?;
        assert_eq!(reply.usage.output_tokens, 2);
        (text, calls, state) = (reply.content, reply.tool_calls, reply.reasoning_state);
        ended = Some(reply.stop_reason);
    }
    let named = calls
        .iter()
        .map(|call| (call.name.clone(), call.arguments.clone()))
        .collect();
    let mut message = Message::assistant_with_tools(text.clone(), calls);
    message.reasoning_state = state;
    Ok(Got {
        text,
        calls: named,
        stop_reason: ended.expect("the reply ended"),
        message,
    })
}

#[tokio::test]
async fn a_model_that_refuses_a_forced_call_gives_its_arguments_as_the_reply(
) -> Result<(), LLMError> {
    for streams in [false, true] {
        let mut claude =
            Claude::answering(|_| Ok(("end_turn", vec![thinking(), text(r#"{"n": 3}"#)]))).await;
        let client = claude.client("claude-opus-5-6");
        let tools = [tool("look", "at"), tool("record", "n")];
        let force = ToolChoice::Tool("record".to_string());
        let effort = SamplingParams::default().with_reasoning_effort(ReasoningEffort::Low);
        let mut messages = vec![Message::user("Count.")];
        let request = ClientRequest::new(&messages)
            .tools(&tools)
            .sampling(&effort)
            .tool_choice(&force);
        let got = ask(&*client, request, streams).await?;
        assert_eq!(got.calls, [("record".to_string(), json!({"n": 3}))]);
        assert_eq!(
            (got.text.as_str(), got.stop_reason),
            ("", StopReason::ToolUse)
        );

        let body = claude.received();
        assert_eq!(body["tool_choice"], json!({"type": "none"}));
        assert_eq!(body["tools"].as_array().map(Vec::len), Some(2));
        assert_eq!(
            body["output_config"],
            json!({"effort": "low",
                   "format": {"type": "json_schema", "schema": accepted("n")}})
        );

        // The reply goes back as the call it was read as, with what Claude
        // thought before it.
        let call = got.message.tool_calls.as_ref().unwrap()[0].id.clone();
        messages.push(got.message);
        messages.push(Message::tool(&call, "Too few."));
        let request = ClientRequest::new(&messages)
            .tools(&tools)
            .tool_choice(&force);
        ask(&*client, request, streams).await?;
        assert_eq!(
            claude.received()["messages"][1]["content"],
            json!([thinking(), {"type": "tool_use", "id": call, "name": "record",
                                "input": {"n": 3}}])
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_choice_between_tools_is_named_in_the_reply() -> Result<(), LLMError> {
    for streams in [false, true] {
        let mut claude = Claude::answering(|_| {
            let reply = r#"{"call": {"name": "stop", "arguments": {"after": 2}}}"#;
            Ok(("end_turn", vec![text(reply)]))
        })
        .await;
        let tools = [tool("go", "to"), tool("stop", "after")];
        let messages = [Message::user("Well?")];
        let request = ClientRequest::new(&messages)
            .tools(&tools)
            .tool_choice(&ToolChoice::Any);
        let got = ask(&*claude.client("claude-sonnet-5-5"), request, streams).await?;
        assert_eq!(got.calls, [("stop".to_string(), json!({"after": 2}))]);

        let body = claude.received();
        let branches = &body["output_config"]["format"]["schema"]["properties"]["call"]["anyOf"];
        assert_eq!(branches[0]["properties"]["name"]["enum"], json!(["go"]));
        assert_eq!(branches[1]["properties"]["arguments"], accepted("after"));
        assert_eq!(branches[1]["description"], "stop it.");
    }
    Ok(())
}

#[tokio::test]
async fn a_reply_that_is_no_answer_stays_text() -> Result<(), LLMError> {
    for (stop, said, read) in [
        ("refusal", "I can't help with that.", StopReason::EndTurn),
        ("max_tokens", r#"{"n": "#, StopReason::MaxTokens),
    ] {
        for streams in [false, true] {
            let claude = Claude::answering(move |_| Ok((stop, vec![text(said)]))).await;
            let tools = [tool("record", "n")];
            let messages = [Message::user("Count.")];
            let request = ClientRequest::new(&messages)
                .tools(&tools)
                .tool_choice(&ToolChoice::Any);
            let got = ask(&*claude.client("claude-fable-5-2"), request, streams).await?;
            assert_eq!((got.text.as_str(), got.stop_reason), (said, read));
            assert_eq!(got.calls, []);
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_reply_that_failed_its_schema_is_discarded() -> Result<(), LLMError> {
    for streams in [false, true] {
        let claude = Claude::answering(|_| {
            let blocks = vec![thinking(), text(r#"{"n": 3}"#)];
            Ok(("schema_enforcement_failed", blocks))
        })
        .await;
        let tools = [tool("record", "n")];
        let messages = [Message::user("Count.")];
        let request = ClientRequest::new(&messages)
            .tools(&tools)
            .tool_choice(&ToolChoice::Any);
        let got = ask(&*claude.client("claude-opus-5-6"), request, streams).await?;
        assert_eq!(got.stop_reason, StopReason::SchemaEnforcementFailed);
        assert_eq!((got.text.as_str(), got.calls), ("", Vec::new()));
        assert_eq!(got.message.reasoning_state, None);
    }
    Ok(())
}

/// The `tool_choice` and `output_config` sent for `choice` and `sampling`.
async fn sent(
    config: ProviderConfig,
    tools: &[ToolDefinition],
    choice: &ToolChoice,
    sampling: SamplingParams,
) -> Result<(Value, Value), LLMError> {
    let mut claude = Claude::answering(|_| Ok(("end_turn", vec![text("Hm.")]))).await;
    let messages = [Message::user("Count.")];
    let request = ClientRequest::new(&messages)
        .tools(tools)
        .sampling(&sampling)
        .tool_choice(choice);
    let client = acton_llm::build_client(&config.with_base_url(&claude.base))?;
    client.send_request(request).await?;
    let body = claude.received();
    Ok((body["tool_choice"].clone(), body["output_config"].clone()))
}

fn model(name: &str) -> ProviderConfig {
    ProviderConfig::anthropic("key").with_model(name)
}

#[tokio::test]
async fn a_model_that_takes_a_forced_call_is_still_forced() -> Result<(), LLMError> {
    let tools = [tool("record", "n")];
    let force = ToolChoice::Tool("record".to_string());
    for name in ["claude-opus-5", "claude-haiku-5-5", "claude-sonnet-4-6"] {
        let (choice, output) = sent(model(name), &tools, &force, SamplingParams::default()).await?;
        assert_eq!(choice, json!({"type": "tool", "name": "record"}), "{name}");
        assert_eq!(output, Value::Null, "{name}");
    }
    // And one that refuses is not asked to when nothing has to be called.
    let auto = &ToolChoice::Auto;
    let (choice, output) = sent(
        model("claude-opus-5-6"),
        &tools,
        auto,
        SamplingParams::default(),
    )
    .await?;
    assert_eq!((choice, output), (json!({"type": "auto"}), Value::Null));
    Ok(())
}

#[tokio::test]
async fn a_schema_with_no_accepted_form_leaves_the_call_to_claude() -> Result<(), LLMError> {
    let mut free = tool("record", "n");
    free.input_schema = json!({"type": "object", "additionalProperties": {"type": "string"}});
    let any = &ToolChoice::Any;
    let (choice, output) = sent(
        model("claude-opus-5-6"),
        &[free],
        any,
        SamplingParams::default(),
    )
    .await?;
    assert_eq!((choice, output), (json!({"type": "auto"}), Value::Null));
    Ok(())
}

const TOO_COMPLEX: &str = "Schema is too complex for compilation.";

#[tokio::test]
async fn a_schema_too_complex_for_the_service_leaves_the_call_to_claude() -> Result<(), LLMError> {
    for streams in [false, true] {
        let mut claude = Claude::answering(|body| {
            if body["output_config"]["format"].is_object() {
                return Err(TOO_COMPLEX);
            }
            let call = json!({"type": "tool_use", "id": "t", "name": "record", "input": {"n": 3}});
            Ok(("tool_use", vec![call]))
        })
        .await;
        let tools = [tool("record", "n")];
        let effort = SamplingParams::default().with_reasoning_effort(ReasoningEffort::Low);
        let messages = [Message::user("Count.")];
        let request = ClientRequest::new(&messages)
            .tools(&tools)
            .sampling(&effort)
            .tool_choice(&ToolChoice::Any);
        let got = ask(&*claude.client("claude-opus-5-6"), request, streams).await?;
        assert_eq!(got.calls, [("record".to_string(), json!({"n": 3}))]);

        assert_eq!(claude.received()["tool_choice"], json!({"type": "none"}));
        let again = claude.received();
        assert_eq!(again["tool_choice"], json!({"type": "auto"}));
        assert_eq!(again["output_config"], json!({"effort": "low"}));
        assert!(claude.bodies.try_recv().is_err(), "two requests, no more");
    }
    Ok(())
}

#[tokio::test]
async fn any_other_refusal_and_a_schema_of_the_callers_own_end_the_request() {
    let format = ResponseFormat::json_schema("count", tool("record", "n").input_schema);
    let own = SamplingParams::default().with_response_format(format);
    let force = ToolChoice::Any;
    for (refusal, sampling, choice) in [
        ("output_config: something else", None, Some(&force)),
        (TOO_COMPLEX, Some(&own), None),
    ] {
        let mut claude =
            Claude::answering(move |_| Err::<(&'static str, Vec<Value>), _>(refusal)).await;
        let tools = [tool("record", "n")];
        let messages = [Message::user("Count.")];
        let mut request = ClientRequest::new(&messages).tools(&tools);
        request.sampling = sampling;
        request.tool_choice = choice;
        let error = ask(&*claude.client("claude-opus-5-6"), request, false)
            .await
            .expect_err("it is refused");
        assert!(error.to_string().contains(refusal), "{error}");
        claude.received();
        assert!(claude.bodies.try_recv().is_err(), "one request, no more");
    }
}

#[tokio::test]
async fn a_response_format_holds_the_reply_to_its_schema() -> Result<(), LLMError> {
    let format = |schema| {
        SamplingParams::default().with_response_format(ResponseFormat::json_schema("count", schema))
    };
    let schema = tool("record", "n").input_schema;
    let auto = ToolChoice::Auto;
    let asked = |schema: Value| json!({"format": {"type": "json_schema", "schema": schema}});

    for name in ["claude-opus-5-6", "claude-haiku-4-5", "our-alias"] {
        let (_, output) = sent(model(name), &[], &auto, format(schema.clone())).await?;
        assert_eq!(output, asked(accepted("n")), "{name}");
    }
    let (_, output) = sent(
        model("claude-sonnet-4-5"),
        &[],
        &auto,
        format(schema.clone()),
    )
    .await?;
    assert_eq!(output, Value::Null);

    // A schema the service has to refuse goes out as it is.
    let map = json!({"type": "object", "additionalProperties": {"type": "string"}});
    let (_, output) = sent(model("claude-opus-5-6"), &[], &auto, format(map.clone())).await?;
    assert_eq!(output, asked(map));

    // What the caller wrote themselves stays.
    let own = json!({"output_config": {"effort": "low", "format": {"type": "text"}}});
    let config = model("claude-opus-5-6").with_extra_body(own.clone())?;
    let (_, output) = sent(config.clone(), &[], &auto, format(schema)).await?;
    assert_eq!(output, own["output_config"]);
    // But not in place of a call that has to be made.
    let tools = [tool("record", "n")];
    let (_, output) = sent(config, &tools, &ToolChoice::Any, SamplingParams::default()).await?;
    assert_eq!(output["effort"], "low");
    assert_eq!(output["format"]["schema"], accepted("n"));
    Ok(())
}
