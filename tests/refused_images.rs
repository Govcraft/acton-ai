//! A provider that does not take an image refuses the whole request. A turn
//! that is asked to is then answered without it, says so, and the chat goes
//! on.

mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::tools::ToolOutput;
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};

/// What llama.cpp says when it has no projector for its model.
const NO_IMAGES: &str = "image input is not supported - hint: if this is unexpected, you may \
                         need to provide the mmproj";

fn image(name: &str) -> Image {
    Image::from_bytes("image/png", name.as_bytes()).with_name(name)
}

fn provider(server: &MockServer) -> ProviderConfig {
    ProviderConfig::openai_compatible(server.base_url(), "blind")
}

async fn runtime(server: &MockServer) -> ActonAI {
    ActonAI::builder()
        .app_name("refused-images")
        .provider(provider(server))
        .launch()
        .await
        .expect("the runtime launches")
}

/// How a chat with a person in it sends a message.
fn going_on() -> TurnOptions {
    TurnOptions::new().leave_out_refused_images()
}

/// How many images each request held.
fn images_sent(server: &MockServer) -> Vec<usize> {
    let count = |request: &Value| {
        request["messages"]
            .to_string()
            .matches("\"image_url\":")
            .count()
    };
    server.requests().iter().map(count).collect()
}

fn names(left_out: &Option<acton_ai::prompt::ImagesLeftOut>) -> Vec<&str> {
    let images = left_out.iter().flat_map(|left_out| &left_out.images);
    images.filter_map(|image| image.name.as_deref()).collect()
}

#[tokio::test]
async fn a_chat_goes_on_without_images_its_model_does_not_take() {
    for streaming in [true, false] {
        let server = MockServer::start(vec![
            Round::refused(500, NO_IMAGES),
            Round::text("I was shown none"),
            Round::text("4"),
            Round::text("none again"),
        ])
        .await;
        let mut provider = provider(&server);
        provider.streaming = streaming;
        let ai = ActonAI::builder()
            .app_name("refused-images")
            .provider(provider)
            .launch()
            .await
            .expect("the runtime launches");
        let chat = ai.conversation().build().await;

        let asked = Content::from("Look at @shot.png").image(image("shot.png"));
        let first = chat.send_with(asked, going_on()).await.expect("an answer");
        let left_out = first.images_left_out.as_ref().expect("it says so");
        assert!(left_out.takes_none && !left_out.known_before);
        assert_eq!(names(&first.images_left_out), ["shot.png"]);
        let read = server.requests()[1]["messages"].to_string();
        assert!(
            read.contains("shot.png, image/png, 1 KB] (not shown"),
            "{read}"
        );
        assert!(
            chat.history()[0].content.has_images(),
            "the history keeps it"
        );

        let second = chat.send_with("2 + 2?", going_on()).await;
        let second = second.expect("the chat goes on");
        assert_eq!(second.text, "4");
        let left_out = second.images_left_out.expect("an earlier one");
        assert_eq!((left_out.images.len(), left_out.earlier), (0, 1));
        assert!(left_out.known_before);

        // It takes none, so a new one is not tried.
        let third = Content::from("And this?").image(image("other.png"));
        let third = chat.send_with(third, going_on()).await.expect("an answer");
        assert_eq!(names(&third.images_left_out), ["other.png"]);
        assert_eq!(images_sent(&server), [1, 0, 0, 0], "streaming: {streaming}");
        ai.shutdown().await.expect("shutdown");
    }
}

#[tokio::test]
async fn only_the_refused_images_are_left_out_when_others_may_be_taken() {
    let server = MockServer::start(vec![
        Round::refused(400, "Request body too large"),
        Round::text("without"),
        Round::text("I see it"),
    ])
    .await;
    let ai = runtime(&server).await;
    let chat = ai.conversation().build().await;

    let huge = Content::from("one").image(image("huge.png"));
    let first = chat.send_with(huge, going_on()).await.expect("an answer");
    assert!(!first.images_left_out.expect("left out").takes_none);
    let small = Content::from("two").image(image("small.png"));
    let second = chat.send_with(small, going_on()).await.expect("an answer");

    assert_eq!(images_sent(&server), [1, 0, 1]);
    assert!(names(&second.images_left_out).is_empty());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_request_refused_without_its_images_too_fails_with_the_first_reason() {
    let server = MockServer::start(vec![
        Round::refused(500, NO_IMAGES),
        Round::refused(400, "unknown field"),
    ])
    .await;
    let ai = runtime(&server).await;
    let chat = ai.conversation().build().await;

    let asked = Content::from("Look").image(image("shot.png"));
    let error = chat
        .send_with(asked, going_on())
        .await
        .expect_err("refused");
    assert!(error.to_string().contains("takes no images"), "{error}");
    assert_eq!(images_sent(&server), [1, 0]);
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn an_outage_a_rate_limit_and_a_turn_that_did_not_ask_keep_the_images() {
    let cases = [
        (Round::server_error(), going_on()),
        (
            Round::refused(403, "image generation is off for this key"),
            going_on(),
        ),
        (Round::refused(500, NO_IMAGES), TurnOptions::new()),
    ];
    for (failure, options) in cases {
        let server = MockServer::start(vec![failure, Round::text("I see it")]).await;
        let ai = runtime(&server).await;
        let chat = ai.conversation().build().await;

        let asked = Content::from("Look").image(image("shot.png"));
        let failed = chat.send_with(asked.clone(), options.clone()).await;
        failed.expect_err("the turn fails");
        let again = chat.send_with(asked, options.again()).await;
        assert_eq!(again.expect("an answer").images_left_out, None);
        assert_eq!(images_sent(&server), [1, 1]);
        ai.shutdown().await.expect("shutdown");
    }
}

#[tokio::test]
async fn an_image_from_a_tool_is_left_out_and_the_record_says_so() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "draw", json!({})),
        Round::refused(422, "bad content"),
        Round::text("drawn"),
    ])
    .await;
    let ai = runtime(&server).await;
    let draw = ToolDefinition::new("draw", "For this test", json!({"type": "object"}));
    let chat = ai
        .conversation()
        .with_tool(draw, |_args| async {
            Ok(ToolOutput::text("here").image(image("drawing.png")).into())
        })
        .expect("the name is free")
        .build()
        .await;

    let recorder = ai.record_run().await;
    let answer = chat.send_with("Draw", going_on().record(&recorder)).await;
    let answer = answer.expect("an answer");
    let of_this_turn = answer.images_left_out.expect("left out").images;
    assert_eq!(of_this_turn.len(), 1);
    let record = recorder.finish().await.expect("a record");
    let left_out: Vec<u64> = record.rounds.iter().map(|r| r.images_left_out).collect();
    assert_eq!(left_out, [0, 0, 1]);
    assert!(record.rounds[1].error.is_some());
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn another_model_is_shown_the_images_the_first_refused() {
    let blind = MockServer::start(vec![
        Round::refused(500, NO_IMAGES),
        Round::text("I was shown none"),
    ])
    .await;
    let seeing = MockServer::start(vec![Round::text("a cat")]).await;
    let ai = ActonAI::builder()
        .app_name("refused-images")
        .provider_named("blind", provider(&blind))
        .provider_named(
            "seeing",
            ProviderConfig::openai_compatible(seeing.base_url(), "seeing"),
        )
        .default_provider("blind")
        .launch()
        .await
        .expect("the runtime launches");
    let chat = ai.conversation().build().await;

    let asked = Content::from("Look").image(image("shot.png"));
    chat.send_with(asked, going_on()).await.expect("an answer");
    chat.set_provider("seeing").await.expect("it is there");
    let answer = chat.send_with("And now?", going_on()).await;
    assert_eq!(answer.expect("an answer").images_left_out, None);
    assert_eq!(images_sent(&seeing), [1]);
    ai.shutdown().await.expect("shutdown");
}
