//! The runtime owns a single collector for every provider dispatch.

mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Deserialize, JsonSchema)]
struct Answer {
    value: u32,
}

#[tokio::test]
async fn repeated_collect_and_extract_do_not_register_more_roots() {
    let rounds = [
        Round::text("same"),
        Round::tool_call("answer", STRUCTURED_OUTPUT_TOOL, json!({"value": 42})),
    ];
    let server = MockServer::start(rounds.into_iter().cycle().take(8).collect()).await;
    let ai = runtime_pointed_at(&server, "collector-roots").await;
    let baseline = ai.runtime().actor_count();

    for _ in 0..4 {
        let response = ai.prompt("same").collect().await.unwrap();
        assert_eq!(response.text, "same");
        let answer = ai.prompt("same").extract::<Answer>().await.unwrap();
        assert_eq!(answer.value, 42);
    }

    assert_eq!(server.request_count(), 8);
    let after = ai.runtime().actor_count();
    ai.shutdown().await.unwrap();
    assert_eq!(
        after, baseline,
        "a dispatch must not leave a root actor behind"
    );
}

#[tokio::test]
async fn concurrent_identical_prompts_keep_callbacks_and_replies_separate() {
    let server = MockServer::start(vec![Round::text("alpha"), Round::text("beta")]).await;
    let ai = runtime_pointed_at(&server, "collector-overlap").await;
    let turn = TurnId::new();
    let baseline = ai.runtime().actor_count();

    let collect = || async {
        let (start, started) = std::sync::mpsc::channel();
        let (token, tokens) = std::sync::mpsc::channel();
        let (end, ended) = std::sync::mpsc::channel();
        let response = ai
            .prompt("same")
            .turn_id(turn.clone())
            .on_start(move |ctx| start.send(ctx.clone()).unwrap())
            .on_token(move |text| token.send(text.to_owned()).unwrap())
            .on_end(move |ctx, _| end.send(ctx.clone()).unwrap())
            .collect()
            .await
            .unwrap();
        let context = started.try_recv().unwrap();
        assert_eq!(context.turn_id, turn);
        assert_eq!(context, ended.try_recv().unwrap());
        assert!(started.try_recv().is_err());
        assert!(ended.try_recv().is_err());
        let tokens = tokens.try_iter().collect::<Vec<_>>();
        assert_eq!(tokens.len(), response.token_count);
        assert_eq!(tokens.concat(), response.text);
        (context.correlation_id, response.text)
    };

    let ((first, a), (second, b)) =
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(collect(), collect())
        })
        .await
        .expect("both concurrent rounds must finish");
    assert_ne!(first, second);
    let mut texts = [a, b];
    texts.sort();
    assert_eq!(texts, ["alpha", "beta"]);
    assert_eq!(ai.runtime().actor_count(), baseline);
    ai.shutdown().await.unwrap();
}
