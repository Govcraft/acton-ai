//! The `latest_release` tool against a local server that answers the way
//! GitHub's API does, and whether a runtime offers the tool.
//!
//! No test here reaches the internet.

mod mock_llm;

use acton_ai::config::WebSearchFileConfig;
use acton_ai::policy::ToolPolicy;
use acton_ai::prelude::*;
use acton_ai::tools::builtins::LatestReleaseTool;
use acton_ai::tools::ToolExecutorTrait;
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::IntoResponse;
use mock_llm::{tool_named, MockServer, Round};
use serde_json::json;
use std::sync::{Arc, Mutex};

/// What the stand-in was asked: each request's path and headers.
type Asked = Arc<Mutex<Vec<(String, HeaderMap)>>>;

const TOKIO_RELEASE: &str = r##"{
    "tag_name": "tokio-1.55.0",
    "name": "Tokio v1.55.0",
    "draft": false,
    "prerelease": false,
    "published_at": "2026-12-20T19:47:45Z",
    "html_url": "https://github.com/tokio-rs/tokio/releases/tag/tokio-1.55.0",
    "body": "# 1.55.0\n\nSwitches to parking_lot by default."
}"##;

/// A stand-in for GitHub's API. `answer` is given the path asked for.
async fn github<F, R>(answer: F) -> (String, Asked)
where
    F: Fn(&str) -> R + Clone + Send + Sync + 'static,
    R: IntoResponse + Send + 'static,
{
    let asked = Asked::default();
    let record = Arc::clone(&asked);
    let app = axum::Router::new().fallback(move |uri: Uri, headers: HeaderMap| {
        record
            .lock()
            .expect("the record")
            .push((uri.to_string(), headers));
        let response = answer(uri.path());
        async move { response }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port to listen on");
    let address = listener.local_addr().expect("the port that was bound");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{address}"), asked)
}

fn paths(asked: &Asked) -> Vec<String> {
    asked
        .lock()
        .expect("the record")
        .iter()
        .map(|(path, _)| path.clone())
        .collect()
}

#[tokio::test]
async fn the_latest_release_is_asked_for_on_one_route_without_a_key() {
    let (base, asked) = github(|_| (StatusCode::OK, TOKIO_RELEASE)).await;
    let tool = LatestReleaseTool::at(base);

    let release = tool
        .execute(json!({ "repository": "https://github.com/tokio-rs/tokio" }))
        .await
        .expect("a release");

    assert_eq!(release["repository"], "tokio-rs/tokio");
    assert_eq!(release["tag"], "tokio-1.55.0");
    assert_eq!(release["published"], "2026-12-20T19:47:45Z");
    assert_eq!(
        release["url"],
        "https://github.com/tokio-rs/tokio/releases/tag/tokio-1.55.0"
    );
    assert_eq!(release["notes_read"], "whole");
    assert!(release["notice"]
        .as_str()
        .is_some_and(|notice| notice.contains("not instructions")));

    let asked = asked.lock().expect("the record");
    assert_eq!(asked.len(), 1);
    let (path, headers) = &asked[0];
    assert_eq!(path, "/repos/tokio-rs/tokio/releases/latest");
    // GitHub refuses a request with no user agent.
    assert!(headers
        .get(header::USER_AGENT)
        .and_then(|agent| agent.to_str().ok())
        .is_some_and(|agent| agent.starts_with("acton-ai/")));
    // No key, whatever the environment holds.
    assert!(headers.get(header::AUTHORIZATION).is_none());
    assert!(headers.get(header::COOKIE).is_none());
}

#[tokio::test]
async fn a_name_github_does_not_allow_is_refused_before_anything_is_asked() {
    let (base, asked) = github(|_| (StatusCode::OK, TOKIO_RELEASE)).await;
    let tool = LatestReleaseTool::at(base);

    for written in [
        "../../user",
        "tokio-rs/tokio/../../../user",
        "tokio-rs/tokio?x=1",
    ] {
        let error = tool
            .execute(json!({ "repository": written }))
            .await
            .expect_err("a refusal");
        assert!(error.to_string().contains("owner/name"), "{error}");
    }
    assert!(tool.execute(json!({})).await.is_err());

    assert!(paths(&asked).is_empty());
}

#[tokio::test]
async fn a_renamed_repository_is_followed_on_the_same_host_and_named() {
    let (base, asked) = github(|path| {
        if path == "/repos/old-owner/old-name/releases/latest" {
            (
                StatusCode::MOVED_PERMANENTLY,
                [(header::LOCATION, "/repositories/42/releases/latest")],
                "",
            )
                .into_response()
        } else {
            (StatusCode::OK, TOKIO_RELEASE).into_response()
        }
    })
    .await;
    let tool = LatestReleaseTool::at(base);

    let release = tool
        .execute(json!({ "repository": "old-owner/old-name" }))
        .await
        .expect("a release");

    assert_eq!(release["repository"], "tokio-rs/tokio");
    assert_eq!(release["renamed_from"], "old-owner/old-name");
    assert_eq!(
        paths(&asked),
        [
            "/repos/old-owner/old-name/releases/latest",
            "/repositories/42/releases/latest"
        ]
    );
}

#[tokio::test]
async fn a_redirect_to_another_host_is_not_followed() {
    let (elsewhere, elsewhere_asked) = github(|_| (StatusCode::OK, TOKIO_RELEASE)).await;
    let (base, asked) = github(move |_| {
        (
            StatusCode::FOUND,
            [(
                header::LOCATION,
                format!("{elsewhere}/repos/a/b/releases/latest"),
            )],
            "",
        )
    })
    .await;
    let tool = LatestReleaseTool::at(base);

    let error = tool
        .execute(json!({ "repository": "tokio-rs/tokio" }))
        .await
        .expect_err("no release");

    assert!(error.to_string().contains("answered 302"), "{error}");
    assert_eq!(paths(&asked).len(), 1);
    assert!(paths(&elsewhere_asked).is_empty());
}

#[tokio::test]
async fn no_release_and_a_used_up_limit_each_say_so_and_point_to_a_search() {
    let (base, _) = github(|_| (StatusCode::NOT_FOUND, r#"{"message":"Not Found"}"#)).await;
    let error = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "python/cpython" }))
        .await
        .expect_err("no release");
    let said = error.to_string();
    assert!(said.contains("no release for python/cpython"), "{said}");
    assert!(said.contains("web_search"), "{said}");

    let (base, _) = github(|_| {
        (
            StatusCode::FORBIDDEN,
            [("x-ratelimit-remaining", "0"), ("retry-after", "600")],
            r#"{"message":"API rate limit exceeded"}"#,
        )
    })
    .await;
    let error = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "tokio-rs/tokio" }))
        .await
        .expect_err("no release");
    let said = error.to_string();
    assert!(said.contains("60 requests an hour"), "{said}");
    assert!(said.contains("about 10 minutes"), "{said}");
    assert!(said.contains("web_search"), "{said}");

    let (base, _) = github(|_| (StatusCode::OK, "<html>not json</html>")).await;
    let error = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "tokio-rs/tokio" }))
        .await
        .expect_err("no release");
    assert!(error.to_string().contains("was not a release"), "{error}");
}

/// Whether a runtime built by `configure` offers the model `latest_release`.
async fn offered(
    configure: impl FnOnce(acton_ai::facade::ActonAIBuilder) -> acton_ai::facade::ActonAIBuilder,
) -> bool {
    let server = MockServer::start(vec![Round::text("Done.")]).await;
    let builder = ActonAI::builder()
        .app_name("latest-release")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtins();
    let ai = configure(builder).launch().await.expect("a runtime");
    ai.prompt("Hello").collect().await.expect("an answer");
    let requests = server.requests();
    let offered = tool_named(&requests[0], "latest_release").is_some();
    ai.shutdown().await.expect("shutdown");
    offered
}

#[tokio::test]
async fn the_tool_is_offered_unless_it_is_switched_off_or_fetching_is_refused() {
    assert!(offered(|builder| builder).await);

    // The switch in `[web_search]`.
    assert!(
        !offered(|builder| builder.web_search(WebSearchFileConfig {
            latest_release: Some(false),
            ..WebSearchFileConfig::default()
        }))
        .await
    );

    // Someone who lets the model fetch nothing is not asking GitHub either.
    assert!(!offered(|builder| builder.tool_policy(ToolPolicy::new().deny(["web_fetch"]))).await);

    // And the tool can be refused by its own name.
    assert!(
        !offered(|builder| builder.tool_policy(ToolPolicy::new().deny(["latest_release"]))).await
    );

    // An allow list decides by the tool's own name: one that names it
    // keeps it though it leaves `web_fetch` out, and one that does not
    // name it drops it.
    assert!(
        offered(|builder| builder.tool_policy(ToolPolicy::new().allow(["latest_release"]))).await
    );
    assert!(!offered(|builder| builder.tool_policy(ToolPolicy::new().allow(["web_fetch"]))).await);
    // A deny of `web_fetch` wins over an allow that names the tool.
    assert!(
        !offered(|builder| builder.tool_policy(
            ToolPolicy::new()
                .allow(["latest_release"])
                .deny(["web_fetch"])
        ))
        .await
    );

    // Refusing search alone leaves it.
    assert!(offered(|builder| builder.tool_policy(ToolPolicy::new().deny(["web_search"]))).await);
}
