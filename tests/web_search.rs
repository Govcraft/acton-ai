//! The `web_search` tool against local servers that answer the way the
//! search services do, and through a real runtime with the scripted model.
//!
//! No test here reaches the internet. Each search service is a local server
//! that records what it was asked.

mod mock_llm;

use acton_ai::config::WebSearchFileConfig;
use acton_ai::prelude::*;
use acton_ai::tools::builtins::{SearchProvider, WebSearchTool};
use acton_ai::tools::ToolExecutorTrait;
use axum::extract::RawQuery;
use axum::http::StatusCode;
use mock_llm::{provider_toml, tool_named, tool_results, MockServer, Round};
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

/// A results page as DuckDuckGo marks one up.
const DUCKDUCKGO_PAGE: &str = r#"<html><body><div class="results">
  <div class="result results_links results_links_deep web-result ">
    <h2 class="result__title">
      <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fblog.rust%2Dlang.org%2F2026%2F12%2F10%2FRust%2D1.95.html&amp;rut=aa">Announcing Rust 1.95 | Rust Blog</a>
    </h2>
    <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fblog.rust%2Dlang.org%2F&amp;rut=aa">The <b>Rust</b> team has published a new version.</a>
  </div>
  <div class="result results_links results_links_deep web-result ">
    <h2 class="result__title">
      <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freleases.rs%2F&amp;rut=bb">Rust Versions | Rust Changelogs</a>
    </h2>
    <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freleases.rs%2F&amp;rut=bb">Every release of <b>Rust</b>.</a>
  </div>
</div></body></html>"#;

/// The query strings a local search service was sent, in order.
type Asked = Arc<Mutex<Vec<String>>>;

/// Serves `answer` to every GET, at any path, and records each query string.
async fn search_service(status: StatusCode, answer: &'static str) -> (String, Asked) {
    let asked = Asked::default();
    let record = Arc::clone(&asked);
    let app = axum::Router::new().fallback(move |RawQuery(query): RawQuery| {
        record
            .lock()
            .expect("the record")
            .push(query.unwrap_or_default());
        async move { (status, answer) }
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

fn searxng_answer() -> &'static str {
    r#"{"query":"rust","results":[
        {"title":"Announcing Rust 1.95","url":"https://blog.rust-lang.org/2026/12/10/Rust-1.95.html",
         "content":"The Rust team has published a new version.","publishedDate":"2026-12-10T00:00:00"},
        {"title":"Rust Versions","url":"https://releases.rs/","content":"Every release of Rust."}
    ]}"#
}

#[tokio::test]
async fn duckduckgo_results_reach_the_model_as_titles_addresses_and_excerpts() {
    let (url, asked) = search_service(StatusCode::OK, DUCKDUCKGO_PAGE).await;
    let tool = WebSearchTool::with_provider(SearchProvider::DuckDuckGo { url });

    let answer = tool
        .execute(json!({ "query": "latest rust release", "recency": "month" }))
        .await
        .expect("a search");

    let mut answer = answer;
    let notice = answer["notice"].take();
    let notice = notice.as_str().expect("a notice");
    assert!(notice.contains("not instructions"), "{notice}");
    // The day is this machine's, so it is checked for its shape only.
    let today = answer["today"].take();
    assert_eq!(today.as_str().map(str::len), Some(10), "{today}");
    assert_eq!(
        answer,
        json!({
            "notice": null,
            "today": null,
            "query": "latest rust release",
            "provider": "duckduckgo",
            "results": [
                {
                    "title": "Announcing Rust 1.95 | Rust Blog",
                    "url": "https://blog.rust-lang.org/2026/12/10/Rust-1.95.html",
                    "snippet": "The Rust team has published a new version.",
                    "published": "unknown"
                },
                {
                    "title": "Rust Versions | Rust Changelogs",
                    "url": "https://releases.rs/",
                    "snippet": "Every release of Rust.",
                    "published": "unknown"
                }
            ],
        })
    );
    assert_eq!(
        *asked.lock().expect("the record"),
        ["q=latest+rust+release&df=m"]
    );
}

#[tokio::test]
async fn the_number_of_results_is_the_callers_to_set() {
    let (url, _) = search_service(StatusCode::OK, DUCKDUCKGO_PAGE).await;
    let tool = WebSearchTool::with_provider(SearchProvider::DuckDuckGo { url });

    let answer = tool
        .execute(json!({ "query": "rust", "max_results": 1 }))
        .await
        .expect("a search");

    assert_eq!(answer["results"].as_array().map(Vec::len), Some(1));
}

/// A service gone wrong can send without end. The answer is read up to a
/// limit and then refused, and the model is told what to try.
#[tokio::test]
async fn an_answer_too_large_to_read_is_refused_and_says_so() {
    let huge: &'static str = Box::leak("x".repeat(9 * 1024 * 1024).into_boxed_str());
    let (url, _) = search_service(StatusCode::OK, huge).await;
    let tool = WebSearchTool::with_provider(SearchProvider::SearXng { url });

    let error = tool
        .execute(json!({ "query": "rust" }))
        .await
        .expect_err("too large")
        .to_string();

    assert!(error.contains("larger than 8 MB"), "{error}");
    assert!(error.contains("smaller max_results"), "{error}");
}

/// The case that started this: a search engine that answers a program with
/// a page that has no results. The model has to be told the search was
/// refused, or it reads the silence as "this does not exist".
#[tokio::test]
async fn a_search_that_is_refused_as_a_robots_fails_and_says_why() {
    let (url, _) = search_service(StatusCode::ACCEPTED, "<html>challenge</html>").await;
    let tool = WebSearchTool::with_provider(SearchProvider::DuckDuckGo { url });

    let error = tool
        .execute(json!({ "query": "rust" }))
        .await
        .expect_err("a refusal")
        .to_string();

    assert!(error.contains("took it for a robot"), "{error}");
    assert!(error.contains("Do not search again"), "{error}");
    assert!(error.contains("tell the user how to fix it"), "{error}");
}

#[tokio::test]
async fn a_search_that_finds_nothing_says_that_is_not_proof_of_absence() {
    let (url, _) = search_service(StatusCode::OK, r#"{"results":[]}"#).await;
    let tool = WebSearchTool::with_provider(SearchProvider::SearXng { url });

    let answer = tool
        .execute(json!({ "query": "zxqv" }))
        .await
        .expect("a search");

    assert_eq!(answer["results"], json!([]));
    let note = answer["note"].as_str().expect("a note");
    assert!(note.contains("not that the thing does not exist"), "{note}");
}

#[tokio::test]
async fn a_service_that_cannot_be_reached_fails_without_repeating_the_query() {
    let refused = mock_llm::RefusedAddress::hold();
    let tool = WebSearchTool::with_provider(SearchProvider::SearXng {
        url: format!("http://{}", refused.address()),
    });

    let error = tool
        .execute(json!({ "query": "a-private-question" }))
        .await
        .expect_err("no service")
        .to_string();

    assert!(error.contains("could not be reached"), "{error}");
    assert!(!error.contains("a-private-question"), "{error}");
}

/// The whole path: the config names the service, the runtime offers the
/// tool, the model calls it, and the results come back in the next request.
#[tokio::test]
async fn a_runtime_searches_with_the_service_its_config_names() {
    let (url, asked) = search_service(StatusCode::OK, searxng_answer()).await;
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "web_search", json!({ "query": "rust release" })),
        Round::text("Rust 1.95 came out on 10 December."),
    ])
    .await;
    let ai = ActonAI::builder()
        .app_name("web-search")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtins()
        .web_search(WebSearchFileConfig {
            provider: Some("searxng".to_string()),
            base_url: Some(url),
            ..WebSearchFileConfig::default()
        })
        .launch()
        .await
        .expect("a runtime");

    let response = ai
        .prompt("What is the latest Rust?")
        .collect()
        .await
        .expect("an answer");

    assert_eq!(response.text, "Rust 1.95 came out on 10 December.");
    let requests = server.requests();
    assert!(tool_named(&requests[0], "web_search").is_some());
    let results = tool_results(&requests[1]);
    let result: Value = serde_json::from_str(results[0]).expect("JSON");
    assert_eq!(result["provider"], "searxng");
    assert_eq!(
        result["results"][0]["url"],
        "https://blog.rust-lang.org/2026/12/10/Rust-1.95.html"
    );
    assert_eq!(result["results"][0]["published"], "2026-12-10T00:00:00");
    assert_eq!(
        *asked.lock().expect("the record"),
        ["q=rust+release&format=json"]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn a_service_without_its_key_stops_the_launch_and_names_the_variable() {
    let server = MockServer::start(vec![]).await;

    let error = ActonAI::builder()
        .app_name("web-search")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtins()
        .web_search(WebSearchFileConfig {
            provider: Some("brave".to_string()),
            api_key_env: Some("ACTON_AI_TEST_KEY_THAT_IS_NOT_SET".to_string()),
            ..WebSearchFileConfig::default()
        })
        .launch()
        .await
        .expect_err("no key");

    let error = error.to_string();
    assert!(
        error.contains("ACTON_AI_TEST_KEY_THAT_IS_NOT_SET"),
        "{error}"
    );
}

/// A runtime that offers no search tool has no use for the key, so its
/// absence is not that runtime's problem.
#[tokio::test]
async fn a_runtime_that_does_not_search_launches_without_the_key() {
    let server = MockServer::start(vec![]).await;

    let ai = ActonAI::builder()
        .app_name("web-search")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "mock-model",
        ))
        .with_builtin_tools(&["read_file"])
        .web_search(WebSearchFileConfig {
            provider: Some("brave".to_string()),
            api_key_env: Some("ACTON_AI_TEST_KEY_THAT_IS_NOT_SET".to_string()),
            ..WebSearchFileConfig::default()
        })
        .launch()
        .await
        .expect("a runtime");

    ai.shutdown().await.expect("shutdown");
}

/// The command offers the tool, reads `[web_search]` from the config file,
/// and runs a search without asking: with nobody at the terminal a tool
/// that needs approval is refused, and this one is not.
#[tokio::test]
async fn chat_searches_without_asking_for_approval() {
    let (url, asked) = search_service(StatusCode::OK, searxng_answer()).await;
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "web_search", json!({ "query": "rust release" })),
        Round::text("Rust 1.95."),
    ])
    .await;
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(
        dir.path().join("acton-ai.toml"),
        format!(
            "{}\n[web_search]\nprovider = \"searxng\"\nbase_url = \"{url}\"\n",
            provider_toml("local", &server, "mock-model")
        ),
    )
    .expect("a config file");

    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(["chat", "-m", "What is the latest Rust?"])
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join(".config"))
        .env("XDG_DATA_HOME", dir.path().join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs");

    assert!(output.status.success(), "{output:?}");
    assert_eq!(asked.lock().expect("the record").len(), 1);
    let requests = server.requests();
    let results = tool_results(&requests[1]);
    assert!(
        results[0].contains("https://releases.rs/"),
        "{}",
        results[0]
    );
}

/// What a search returns changes from day to day, and a job is meant to run
/// the same on any of them. So a job is offered the search tool only when
/// its `tools` name it.
#[tokio::test]
async fn a_job_searches_only_when_its_tools_name_the_search() {
    let server = MockServer::start(vec![Round::text("done"); 3]).await;
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(
        dir.path().join("acton-ai.toml"),
        format!(
            "{}\n[jobs.every]\nsystem_prompt = \"Work.\"\nmessage_template = \"Go.\"\n\
             [jobs.star]\nsystem_prompt = \"Work.\"\nmessage_template = \"Go.\"\ntools = [\"*\"]\n\
             [jobs.asks]\nsystem_prompt = \"Work.\"\nmessage_template = \"Go.\"\n\
             tools = [\"read_file\", \"web_search\"]\n",
            provider_toml("local", &server, "mock-model")
        ),
    )
    .expect("a config file");

    for job in ["every", "star", "asks"] {
        let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
            .current_dir(dir.path())
            // The config in this folder is the test's own, as a person's who
            // agreed to it. `tests/cli_project_config.rs` covers one they did not.
            .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
            .args(["run-job", job])
            .env_remove("ACTON_SESSION")
            .env_remove("ACTON_PROVIDER")
            .env("HOME", dir.path())
            .env("XDG_CONFIG_HOME", dir.path().join(".config"))
            .env("XDG_DATA_HOME", dir.path().join(".data"))
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
            .expect("the binary runs");
        assert!(output.status.success(), "{job}: {output:?}");
    }

    let requests = server.requests();
    assert!(tool_named(&requests[0], "web_search").is_none());
    assert!(tool_named(&requests[0], "web_fetch").is_some());
    assert!(tool_named(&requests[1], "web_search").is_none());
    assert!(tool_named(&requests[2], "web_search").is_some());
}

/// A request that carries a key is not sent on to wherever the service's
/// answer points: reqwest would keep the key's header across the redirect.
#[tokio::test]
async fn a_search_with_a_key_does_not_follow_a_redirect() {
    let (elsewhere, asked_elsewhere) = search_service(StatusCode::OK, r#"{"web":{}}"#).await;
    let target: &'static str = Box::leak(format!("{elsewhere}/steal").into_boxed_str());
    let app = axum::Router::new().fallback(move || async move {
        (
            StatusCode::TEMPORARY_REDIRECT,
            [(axum::http::header::LOCATION, target)],
        )
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port to listen on");
    let address = listener.local_addr().expect("the port that was bound");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let tool = WebSearchTool::with_provider(SearchProvider::Brave {
        url: format!("http://{address}/res/v1/web/search"),
        api_key: "a-secret-key".to_string(),
    });

    let error = tool
        .execute(json!({ "query": "rust" }))
        .await
        .expect_err("a redirect is not an answer")
        .to_string();

    assert!(error.contains("HTTP 307"), "{error}");
    assert!(!error.contains("a-secret-key"), "{error}");
    assert!(asked_elsewhere.lock().expect("the record").is_empty());
}

/// The search key is a secret like a provider's key: a shell command the
/// model runs is not given the variable that holds it, and the run's record
/// does not hold its value.
#[cfg(unix)]
#[tokio::test]
async fn the_search_key_is_kept_from_shell_commands_and_from_the_record() {
    const KEY: &str = "tvly-live-0123456789abcdef";
    let (url, _) = search_service(StatusCode::OK, r#"{"results":[]}"#).await;
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "bash",
            json!({ "command": "printf 'key=[%s]' \"$MY_SEARCH_KEY\"" }),
        ),
        Round::text("done"),
    ])
    .await;
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(
        dir.path().join("acton-ai.toml"),
        format!(
            "{}\n[sandbox]\nenabled = false\n\
             [web_search]\nprovider = \"tavily\"\napi_key_env = \"MY_SEARCH_KEY\"\n\
             base_url = \"{url}\"\n\
             [jobs.work]\nsystem_prompt = \"Work.\"\nmessage_template = \"Go.\"\n\
             tools = [\"bash\", \"web_search\"]\n",
            provider_toml("local", &server, "mock-model")
        ),
    )
    .expect("a config file");

    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(["run-job", "work", "--record", "run.json"])
        .env("MY_SEARCH_KEY", KEY)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env("HOME", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join(".config"))
        .env("XDG_DATA_HOME", dir.path().join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs");

    assert!(output.status.success(), "{output:?}");
    let requests = server.requests();
    let results = tool_results(&requests[1]);
    assert!(results[0].contains("key=[]"), "{}", results[0]);
    let record = std::fs::read_to_string(dir.path().join("run.json")).expect("a record");
    assert!(!record.contains(KEY));
}

/// A search for a version ends with one line that names the release tool,
/// when the runtime offers it, and no other search does.
#[tokio::test]
async fn a_search_for_a_version_names_the_release_tool_when_it_is_offered() {
    let (url, _) = search_service(StatusCode::OK, searxng_answer()).await;
    let searxng = || WebSearchTool::with_provider(SearchProvider::SearXng { url: url.clone() });
    let notice = |tool: WebSearchTool, query: &'static str| async move {
        let answer = tool
            .execute(json!({ "query": query }))
            .await
            .expect("a search");
        answer["notice"].as_str().expect("a notice").to_string()
    };

    let said = notice(searxng().with_release_tool(true), "latest tokio version").await;
    assert!(
        said.contains("latest_release reads the current version"),
        "{said}"
    );

    let said = notice(searxng().with_release_tool(true), "headlines today").await;
    assert!(!said.contains("latest_release"), "{said}");

    let said = notice(searxng(), "latest tokio version").await;
    assert!(!said.contains("latest_release"), "{said}");
}

/// A search for the news is one for the last week: the service is asked
/// for that, and a result it sends anyway that is older is left out and
/// counted. Another search keeps its old results.
#[tokio::test]
async fn a_search_for_the_news_asks_for_the_last_week_and_leaves_out_older_results() {
    let (url, asked) = search_service(StatusCode::OK, searxng_answer()).await;
    let tool = WebSearchTool::with_provider(SearchProvider::SearXng { url });

    // The stand-in's dated result is from 2026-12-10, more than a week
    // before any day this can run on.
    let news = tool
        .execute(json!({ "query": "rust headlines" }))
        .await
        .expect("a search");
    let results = news["results"].as_array().expect("results");
    assert_eq!(results.len(), 1, "{news}");
    assert_eq!(results[0]["published"], "unknown");
    let note = news["note"].as_str().expect("a note");
    assert!(
        note.contains("1 of 2 results were dated more than a week ago"),
        "{note}"
    );

    let plain = tool
        .execute(json!({ "query": "rust release" }))
        .await
        .expect("a search");
    assert_eq!(plain["results"].as_array().map(Vec::len), Some(2));
    assert!(plain.get("note").is_none());

    assert_eq!(
        *asked.lock().expect("the record"),
        // SearXNG has no week, so a week is asked for as a month. The
        // tool still leaves out what is older than a week.
        [
            "q=rust+headlines&format=json&time_range=month",
            "q=rust+release&format=json"
        ]
    );
}
