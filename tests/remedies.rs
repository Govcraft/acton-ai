//! What each provider really answers, and the step a person is offered.
//!
//! The bodies are those the providers document, or send where their
//! documentation does not show one.

use acton_ai::prelude::*;
use axum::http::StatusCode;

const KEY: &str = "sk-never-shown";
const MODEL: &str = "model-one";

/// Serves `status` and `body` for every request, and says where.
async fn refusing(status: u16, body: &str) -> String {
    let status = StatusCode::from_u16(status).expect("a status");
    let body = body.to_owned();
    let app = axum::Router::new()
        // What tells Ollama from another server, asked when it starts.
        .route(
            "/api/version",
            axum::routing::get(|| async { r#"{"version":"0.40.26"}"# }),
        )
        .fallback(move || {
            let body = body.clone();
            async move { (status, body) }
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port to listen on");
    let address = listener.local_addr().expect("the port that was bound");
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{address}")
}

/// Asks a provider that answers everything with `status` and `body`.
async fn remedies(config: fn(&str) -> ProviderConfig, status: u16, body: &str) -> Vec<Remedy> {
    let address = refusing(status, body).await;
    let ai = ActonAI::builder()
        .app_name("remedies")
        .provider_named("main", config(&address))
        .launch()
        .await
        .expect("the runtime starts");
    let error = ai
        .prompt("hello")
        .collect()
        .await
        .expect_err("the request is refused");
    assert!(!error.to_string().contains(KEY), "{error}");
    ai.shutdown().await.expect("the runtime stops");
    error.remedies()
}

/// A model that joined while running is reached with its provider's key, so
/// the key to add is that provider's.
#[tokio::test]
async fn an_added_models_refused_key_names_its_provider() {
    let refused =
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#;
    let address = refusing(401, refused).await;
    let ai = ActonAI::builder()
        .app_name("remedies-added")
        .provider_named("main", anthropic(&address))
        .launch()
        .await
        .expect("the runtime starts");
    let added = ai.add_model("main", "model-two").await.expect("it joins");
    assert_eq!(added.name, "main/model-two");
    let error = ai
        .prompt("hello")
        .provider(&added.name)
        .collect()
        .await
        .expect_err("the request is refused");
    assert_eq!(error.remedies(), [add_key()], "{error}");
    ai.shutdown().await.expect("the runtime stops");
}

fn openai(address: &str) -> ProviderConfig {
    ProviderConfig::openai(KEY)
        .with_api(OpenAiApi::ChatCompletions)
        .with_model(MODEL)
        .with_base_url(format!("{address}/v1"))
}

fn openai_responses(address: &str) -> ProviderConfig {
    openai(address).with_api(OpenAiApi::Responses)
}

fn anthropic(address: &str) -> ProviderConfig {
    ProviderConfig::anthropic(KEY)
        .with_model(MODEL)
        .with_base_url(address)
}

fn ollama(address: &str) -> ProviderConfig {
    ProviderConfig::ollama(MODEL).with_base_url(address)
}

/// llama.cpp, OpenRouter and other servers that speak OpenAI's API.
fn compatible(address: &str) -> ProviderConfig {
    ProviderConfig::openai_compatible(format!("{address}/v1"), MODEL).with_api_key(KEY)
}

fn main() -> String {
    "main".to_owned()
}

fn add_key() -> Remedy {
    Remedy::AddKey { provider: main() }
}

fn add_credit() -> Remedy {
    Remedy::AddCredit { provider: main() }
}

fn pick_model(because: ModelUnfit) -> Remedy {
    Remedy::PickModel {
        provider: main(),
        model: MODEL.to_owned(),
        because,
    }
}

#[tokio::test]
async fn what_openai_answers() {
    for config in [openai, openai_responses] {
        let refused = r#"{"error":{"message":"Incorrect API key provided: sk-never-shown. You can find your API key at https://platform.openai.com/account/api-keys.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#;
        assert_eq!(remedies(config, 401, refused).await, [add_key()]);

        for code in ["insufficient_quota", "credit_balance_exhausted"] {
            let empty = format!(
                r#"{{"error":{{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"{code}"}}}}"#
            );
            assert_eq!(remedies(config, 429, &empty).await, [add_credit()]);
        }

        let no_model = r#"{"error":{"message":"The model `model-one` does not exist or you do not have access to it.","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#;
        assert_eq!(
            remedies(config, 404, no_model).await,
            [pick_model(ModelUnfit::NotFound)]
        );
        let closed = r#"{"error":{"message":"Project `proj_1` does not have access to model `model-one`","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#;
        assert_eq!(
            remedies(config, 403, closed).await,
            [pick_model(ModelUnfit::NotAllowed)]
        );

        let too_long = r#"{"error":{"message":"Your input exceeds the context window of this model. Please adjust your input and try again.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#;
        assert_eq!(remedies(config, 400, too_long).await, [Remedy::Shorten]);

        // Not about the model, and nothing here puts it right.
        let country = r#"{"error":{"message":"Country, region, or territory not supported","type":"request_forbidden","param":null,"code":"unsupported_country_region_territory"}}"#;
        assert_eq!(remedies(config, 403, country).await, []);
        let invalid = r#"{"error":{"message":"Unknown parameter: 'foo'.","type":"invalid_request_error","param":"foo","code":"unknown_parameter"}}"#;
        assert_eq!(remedies(config, 400, invalid).await, []);
    }
}

#[tokio::test]
async fn what_anthropic_answers() {
    let body = |kind: &str, message: &str| {
        format!(r#"{{"type":"error","error":{{"type":"{kind}","message":"{message}"}}}}"#)
    };

    let refused = body("authentication_error", "invalid x-api-key");
    assert_eq!(remedies(anthropic, 401, &refused).await, [add_key()]);

    let billing = body("billing_error", "Check your payment details.");
    assert_eq!(remedies(anthropic, 402, &billing).await, [add_credit()]);
    let no_credit = body(
        "invalid_request_error",
        "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.",
    );
    assert_eq!(remedies(anthropic, 400, &no_credit).await, [add_credit()]);
    let cap = r#"{"type":"error","error":{"type":"rate_limit_error","message":"You have reached your API usage limits: your organization has crossed its monthly API usage threshold.","details":{"error_code":"enforced_spend_limit_reached"}}}"#;
    assert_eq!(remedies(anthropic, 429, cap).await, [add_credit()]);

    let no_model = body("not_found_error", "model: model-one");
    assert_eq!(
        remedies(anthropic, 404, &no_model).await,
        [pick_model(ModelUnfit::NotFound)]
    );
    let elsewhere = body(
        "not_found_error",
        "The requested resource could not be found.",
    );
    assert_eq!(remedies(anthropic, 404, &elsewhere).await, []);

    let too_long = body(
        "invalid_request_error",
        "prompt is too long: 210000 tokens > 200000 maximum",
    );
    assert_eq!(remedies(anthropic, 400, &too_long).await, [Remedy::Shorten]);
    let forbidden = body(
        "permission_error",
        "Your API key does not have permission to use the specified resource.",
    );
    assert_eq!(remedies(anthropic, 403, &forbidden).await, []);
}

#[tokio::test]
async fn what_ollama_answers() {
    assert_eq!(
        remedies(ollama, 404, r#"{"error":"model 'model-one' not found"}"#).await,
        [pick_model(ModelUnfit::NotFound)]
    );
    assert_eq!(
        remedies(ollama, 401, r#"{"error":"unauthorized"}"#).await,
        [add_key()]
    );
    assert_eq!(
        remedies(ollama, 402, r#"{"error":"payment required"}"#).await,
        [add_credit()]
    );
}

#[tokio::test]
async fn what_servers_with_openais_api_answer() {
    // llama.cpp
    let refused =
        r#"{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}"#;
    assert_eq!(remedies(compatible, 401, refused).await, [add_key()]);
    let too_long = r#"{"error":{"code":400,"message":"request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}"#;
    assert_eq!(remedies(compatible, 400, too_long).await, [Remedy::Shorten]);
    let grammar = r#"{"error":{"code":400,"message":"Failed to parse grammar","type":"invalid_request_error"}}"#;
    assert_eq!(remedies(compatible, 400, grammar).await, []);

    // OpenRouter and DeepSeek
    let empty = r#"{"error":{"code":402,"message":"Insufficient credits"}}"#;
    assert_eq!(remedies(compatible, 402, empty).await, [add_credit()]);

    // A server with nothing at that address
    assert_eq!(remedies(compatible, 404, "404 page not found").await, []);
}

#[tokio::test]
async fn a_server_that_is_not_there_is_to_be_looked_at() {
    // Bound and let go, so nothing listens on it.
    let address = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port");
    let mut config = compatible(&format!("http://{address}"));
    config.retry.max_retries = 0;
    let ai = ActonAI::builder()
        .app_name("remedies")
        .provider_named("main", config)
        .launch()
        .await
        .expect("the runtime starts");

    let error = ai.prompt("hello").collect().await.expect_err("no server");

    assert_eq!(
        error.remedies(),
        [Remedy::CheckProvider { provider: main() }],
        "{error}"
    );
    ai.shutdown().await.expect("the runtime stops");
}

#[tokio::test]
async fn a_further_model_is_put_right_at_the_entry_it_belongs_to() {
    let ask = |status, body: &'static str| async move {
        let address = refusing(status, body).await;
        let config = acton_ai::config::from_str(&format!(
            r#"
            [providers.main]
            type = "openai-compatible"
            base_url = "{address}/v1"
            api_key = "{KEY}"
            model = "model-zero"
            context_window_tokens = 32000

            [providers.main.models."model-one"]
            context_window_tokens = 32000
            "#
        ))
        .expect("a valid configuration");
        let ai = ActonAI::builder()
            .app_name("remedies")
            .apply_config(config)
            .expect("the configuration is taken")
            .launch()
            .await
            .expect("the runtime starts");
        let error = ai
            .prompt("hello")
            .provider("main/model-one")
            .collect()
            .await
            .expect_err("the request is refused");
        ai.shutdown().await.expect("the runtime stops");
        error.remedies()
    };

    let refused = r#"{"error":{"message":"Invalid API Key","type":"authentication_error"}}"#;
    assert_eq!(ask(401, refused).await, [add_key()]);
    let no_model = r#"{"error":{"message":"The model `model-one` does not exist.","type":"NotFoundError","code":404}}"#;
    assert_eq!(ask(404, no_model).await, [pick_model(ModelUnfit::NotFound)]);
}
