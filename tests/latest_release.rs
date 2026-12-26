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

/// A stand-in for GitHub's API. `answer` is given the path asked for,
/// with its query.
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
        let response = answer(
            uri.path_and_query()
                .map_or(uri.path(), |asked| asked.as_str()),
        );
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
    assert!(said.contains("no repository python/cpython"), "{said}");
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

/// A page of tags as GitHub lists them.
fn tag_page(names: impl IntoIterator<Item = String>) -> String {
    let tags: Vec<_> = names
        .into_iter()
        .map(|name| json!({ "name": name, "commit": { "sha": "0123abcd" } }))
        .collect();
    serde_json::to_string(&tags).expect("JSON")
}

/// A project that tags its versions and publishes no release: the tags
/// are read to the end, the highest stable version is found on a later
/// page, and its commit gives the date.
#[tokio::test]
async fn a_project_with_tags_only_gives_its_highest_stable_tag() {
    let (base, asked) = github(|path| match path {
        "/repos/python/cpython/releases/latest" => (
            StatusCode::NOT_FOUND,
            r#"{"message":"Not Found"}"#.to_string(),
        ),
        // A full page of old versions, in no useful order.
        "/repos/python/cpython/tags?per_page=100&page=1" => (
            StatusCode::OK,
            tag_page((0..100).map(|n| format!("v3.9.{n}"))),
        ),
        "/repos/python/cpython/tags?per_page=100&page=2" => (
            StatusCode::OK,
            tag_page(
                ["v3.14.11", "v3.16.0a1", "v3.15.3", "v3.15.0rc2"]
                    .into_iter()
                    .map(str::to_string),
            ),
        ),
        "/repos/python/cpython/git/commits/0123abcd" => (
            StatusCode::OK,
            r#"{"sha":"0123abcd","committer":{"date":"2026-12-02T10:00:00Z"}}"#.to_string(),
        ),
        other => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("unexpected {other}"),
        ),
    })
    .await;

    let found = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "python/cpython" }))
        .await
        .expect("a tag");

    assert_eq!(found["tag"], "v3.15.3");
    assert_eq!(found["kind"], "tag");
    assert_eq!(found["published"], "2026-12-02T10:00:00Z");
    let note = found["note"].as_str().expect("a note");
    assert!(note.contains("a tag, not a release"), "{note}");
    assert!(note.contains("among its 104 tags"), "{note}");
    assert_eq!(
        paths(&asked),
        [
            "/repos/python/cpython/releases/latest",
            "/repos/python/cpython/tags?per_page=100&page=1",
            "/repos/python/cpython/tags?per_page=100&page=2",
            "/repos/python/cpython/git/commits/0123abcd",
        ]
    );
}

/// Reading stops after ten pages and says so, and a date that cannot be
/// had does not cost the answer.
#[tokio::test]
async fn a_very_long_list_of_tags_is_cut_and_says_so() {
    let (base, asked) = github(|path| {
        if path.contains("/tags?") {
            let page: usize = path
                .rsplit("page=")
                .next()
                .and_then(|page| page.parse().ok())
                .unwrap_or(0);
            (
                StatusCode::OK,
                tag_page((0..100).map(move |n| format!("v{page}.{n}.0"))),
            )
        } else {
            (
                StatusCode::NOT_FOUND,
                r#"{"message":"Not Found"}"#.to_string(),
            )
        }
    })
    .await;

    let found = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "acme/many" }))
        .await
        .expect("a tag");

    assert_eq!(found["tag"], "v10.99.0");
    assert!(found.get("published").is_none());
    let note = found["note"].as_str().expect("a note");
    assert!(
        note.contains("Only the first 1000 tags were read"),
        "{note}"
    );
    // The release, ten pages of tags, the commit.
    assert_eq!(paths(&asked).len(), 12);
}

#[tokio::test]
async fn a_repository_with_neither_releases_nor_tags_says_so() {
    let (base, _) = github(|path| {
        if path.contains("/tags?") {
            (StatusCode::OK, "[]")
        } else {
            (StatusCode::NOT_FOUND, r#"{"message":"Not Found"}"#)
        }
    })
    .await;

    let error = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "acme/empty" }))
        .await
        .expect_err("nothing");

    let said = error.to_string();
    assert!(said.contains("no releases and no tags"), "{said}");
    assert!(said.contains("web_search"), "{said}");
}

/// A first page that is plainly newest first is enough: three requests
/// instead of one for every hundred tags.
#[tokio::test]
async fn a_first_page_that_is_newest_first_ends_the_reading() {
    let (base, asked) = github(|path| {
        if path.ends_with("/tags?per_page=100&page=1") {
            let names = ["v3.16.0a2".to_string(), "v3.16.0a1".to_string()]
                .into_iter()
                .chain(
                    (0..98)
                        .rev()
                        // v3.15.10 comes before v3.15.9: by version, not by letter.
                        .map(|n| format!("v3.{}.{}", n / 12 + 7, n % 12)),
                );
            (StatusCode::OK, tag_page(names))
        } else if path.contains("/git/commits/") {
            (
                StatusCode::OK,
                r#"{"committer":{"date":"2026-12-02T10:00:00Z"}}"#.to_string(),
            )
        } else {
            (
                StatusCode::NOT_FOUND,
                r#"{"message":"Not Found"}"#.to_string(),
            )
        }
    })
    .await;

    let found = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "python/cpython" }))
        .await
        .expect("a tag");

    assert_eq!(found["tag"], "v3.15.1");
    let note = found["note"].as_str().expect("a note");
    assert!(note.contains("among its newest 100 tags"), "{note}");
    assert!(note.contains("older ones were not read"), "{note}");
    assert_eq!(
        paths(&asked),
        [
            "/repos/python/cpython/releases/latest",
            "/repos/python/cpython/tags?per_page=100&page=1",
            "/repos/python/cpython/git/commits/0123abcd",
        ]
    );
}

/// A list in reverse alphabetical order falls for a whole page too, with
/// v10 and v11 after it. Nothing on the first page shows it is sorted by
/// version, so every page is read and the right version is found.
#[tokio::test]
async fn a_first_page_in_reverse_alphabetical_order_does_not_end_the_reading() {
    let (base, asked) = github(|path| {
        if path.ends_with("/tags?per_page=100&page=1") {
            let names = (0..100).rev().map(|n| format!("v{}.{}.0", n / 10, n % 10));
            (StatusCode::OK, tag_page(names))
        } else if path.ends_with("/tags?per_page=100&page=2") {
            let names = ["v11.2.0", "v11.1.0", "v11.0.0", "v10.1.0", "v10.0.0"]
                .into_iter()
                .map(str::to_string);
            (StatusCode::OK, tag_page(names))
        } else {
            (
                StatusCode::NOT_FOUND,
                r#"{"message":"Not Found"}"#.to_string(),
            )
        }
    })
    .await;

    let found = LatestReleaseTool::at(base)
        .execute(json!({ "repository": "acme/thing" }))
        .await
        .expect("a tag");

    assert_eq!(found["tag"], "v11.2.0");
    let note = found["note"].as_str().expect("a note");
    assert!(note.contains("among its 105 tags"), "{note}");
    assert!(!note.contains("not read"), "{note}");
    assert!(paths(&asked).contains(&"/repos/acme/thing/tags?per_page=100&page=2".to_string()));
}
