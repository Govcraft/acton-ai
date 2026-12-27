#![cfg(feature = "transport")]
//! Each built-in client asks its service for the list of models in that
//! service's own dialect, with the key it sends requests with.

use acton_llm::{build_client, LLMError, LLMErrorKind, ListedModel, OpenAiApi, ProviderConfig};
use axum::{
    http::{HeaderMap, StatusCode, Uri},
    routing::get,
    Json, Router,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;

/// Serves `router` on a free port and returns the address of its root.
async fn serve(router: Router) -> String {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await });
    root
}

async fn listed(config: &ProviderConfig) -> Result<Option<Vec<ListedModel>>, LLMError> {
    build_client(config).unwrap().available_models().await
}

#[tokio::test]
async fn anthropic_is_asked_for_a_whole_page() {
    let router = Router::new().route(
        "/v1/models",
        get(|headers: HeaderMap, uri: Uri| async move {
            assert_eq!(headers["x-api-key"], "sk-ant-test");
            assert!(headers.contains_key("anthropic-version"));
            assert_eq!(uri.query(), Some("limit=1000"));
            Json(json!({"has_more": false, "data": [
                {"type": "model", "id": "claude-opus-5-6", "display_name": "Claude Opus 5.6"},
                {"type": "model", "id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5"},
            ]}))
        }),
    );
    let root = serve(router).await;
    let config = ProviderConfig::anthropic("sk-ant-test").with_base_url(root);
    assert_eq!(
        listed(&config).await.unwrap().unwrap(),
        [
            ListedModel::named("claude-opus-5-6").with_label("Claude Opus 5.6"),
            ListedModel::named("claude-haiku-5-5").with_label("Claude Haiku 5.5"),
        ]
    );
}

#[tokio::test]
async fn a_server_that_speaks_openais_api_is_asked_with_the_key() {
    let router = Router::new().route(
        "/v1/models",
        get(|headers: HeaderMap| async move {
            assert_eq!(headers["authorization"], "Bearer sk-test");
            Json(json!({"object": "list", "data": [
                {"id": "gemma"}, {"id": "text-embedding-3"}, {"id": "llama-instruct"},
            ]}))
        }),
    );
    let root = serve(router).await;
    // Whichever of the two APIs a turn is sent through.
    for api in [OpenAiApi::ChatCompletions, OpenAiApi::Responses] {
        let config = ProviderConfig::openai_compatible(format!("{root}/v1"), "gemma")
            .with_api_key("sk-test")
            .with_api(api);
        assert_eq!(
            listed(&config).await.unwrap().unwrap(),
            [
                ListedModel::named("gemma"),
                ListedModel::named("llama-instruct")
            ]
        );
    }
}

#[tokio::test]
async fn ollama_lists_what_was_pulled() {
    let router = Router::new().route(
        "/api/tags",
        get(|| async {
            Json(json!({"models": [
                {"name": "qwen3:4b", "size": 2_600_000_000_u64},
                {"name": "nomic-embed-text:latest", "size": 274_302_450},
            ]}))
        }),
    );
    let root = serve(router).await;
    let config = ProviderConfig::ollama("qwen3:4b").with_base_url(root);
    assert_eq!(
        listed(&config).await.unwrap().unwrap(),
        [ListedModel::named("qwen3:4b").with_bytes(2_600_000_000)]
    );
}

/// A failure is an error, never a list with nothing in it.
#[tokio::test]
async fn a_service_that_gives_no_list_is_an_error() {
    async fn refusing(status: StatusCode, body: Value) -> String {
        let answer = move || async move { (status, Json(body)) };
        serve(Router::new().fallback(get(answer))).await
    }
    let refused = json!({"error": {"type": "authentication_error", "message": "no", "code": "x"}});
    let root = refusing(StatusCode::UNAUTHORIZED, refused).await;
    let not_a_list = refusing(StatusCode::OK, json!({"hello": "there"})).await;
    for config in [
        ProviderConfig::anthropic("bad"),
        ProviderConfig::openai_compatible("", "m").with_api_key("bad"),
        ProviderConfig::ollama("m"),
    ] {
        let error = listed(&config.clone().with_base_url(&root))
            .await
            .expect_err("refused");
        assert!(
            matches!(error.kind, LLMErrorKind::AuthenticationFailed { .. }),
            "{error:?}"
        );
        let error = listed(&config.with_base_url(&not_a_list))
            .await
            .expect_err("no list");
        assert!(
            matches!(error.kind, LLMErrorKind::ParseError { .. }),
            "{error:?}"
        );
    }
}
