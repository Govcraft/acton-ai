//! The `openai` provider over OpenAI's Responses API, through the runtime
//! and the real binary: what a turn sends, what its record says, a saved
//! chat that changes from one API to the other, and a setting the API has
//! no field for, refused before there is anything to lose.
#![cfg(unix)]

mod mock_llm;

use acton_ai::memory::{
    CreateSession, InitMemoryStore, LoadConversationHistory, MemoryStore, PersistenceConfig,
    SaveSessionTurn, SessionTurn,
};
use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// A missing reply is a bug, not a slow database.
const REPLY_DEADLINE: Duration = Duration::from_secs(5);

const RESPONSES: &str = "responses";
const CHAT_COMPLETIONS: &str = "chat-completions";

/// Writes the config of a project whose one provider asks `server` over
/// `api`. `more` goes in the provider's section.
fn configure(dir: &Path, server: &MockServer, api: &str, more: &str) {
    let config = format!(
        r#"
        [providers.openai]
        type = "openai"
        model = "gpt-scripted"
        base_url = "{}"
        api_key = "sk-test"
        api = "{api}"
        context_window_tokens = 100000
        {more}

        [jobs.sums]
        system_prompt = "Do the sum."
        tools = ["calculate"]
        "#,
        server.base_url()
    );
    std::fs::write(dir.join("acton-ai.toml"), config).expect("config is written");
}

async fn acton(dir: &Path, args: &[&str], typed: &str) -> Output {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["--config", "acton-ai.toml"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("the binary runs");
    let mut stdin = child.stdin.take().expect("it is piped");
    // A command that is refused may end before it reads anything.
    let _ = stdin.write_all(typed.as_bytes()).await;
    drop(stdin);
    child.wait_with_output().await.expect("the binary ends")
}

fn a_sum_then(answer: &str) -> Vec<Round> {
    vec![
        Round::tool_call("call_sum", "calculate", json!({"expression": "2 + 2"}))
            .with_reasoning("I add them.", 5),
        Round::text(answer),
    ]
}

/// The calls and results a request carries, whichever API it is for, as
/// `(kind, call id)` in order.
fn tool_work(request: &Value) -> Vec<(&'static str, String)> {
    let id = |value: &Value| value.as_str().unwrap_or_default().to_string();
    let list = |name: &str| request[name].as_array().cloned().unwrap_or_default();
    let mut work = Vec::new();
    for message in list("messages") {
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            work.push(("call", id(&call["id"])));
        }
        if message["role"] == "tool" {
            work.push(("result", id(&message["tool_call_id"])));
        }
    }
    for item in list("input") {
        match item["type"].as_str() {
            Some("function_call") => work.push(("call", id(&item["call_id"]))),
            Some("function_call_output") => work.push(("result", id(&item["call_id"]))),
            _ => {}
        }
    }
    work
}

/// A chat with a tool call is saved over one API, read back from the
/// session store as an application does it, and goes on over the other.
/// Both directions.
#[tokio::test]
async fn a_saved_chat_with_tool_calls_goes_on_over_the_other_api() {
    let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
    let store = MemoryStore::spawn(&mut runtime).await;
    store
        .send(InitMemoryStore {
            config: PersistenceConfig::in_memory(),
        })
        .await;

    for (before, after) in [
        (OpenAiApi::ChatCompletions, OpenAiApi::Responses),
        (OpenAiApi::Responses, OpenAiApi::ChatCompletions),
    ] {
        let first = MockServer::start(a_sum_then("It is 4.")).await;
        let ai = launched(provider(&first, before))
            .await
            .expect("it launches");
        let chat = ai.conversation().build().await;
        chat.send("What is 2 + 2?").await.expect("an answer");
        chat.sync().await.expect("the turn is in the history");
        let mut asked = chat.history();
        let answered = asked.split_off(1);

        let session = format!("sums over {before}");
        let conversation_id = store
            .ask_with_timeout(
                CreateSession::named(&session, AgentId::new()),
                REPLY_DEADLINE,
            )
            .await
            .expect("the store answers")
            .result
            .expect("the session is created");
        store
            .ask_with_timeout(
                SaveSessionTurn {
                    turn: SessionTurn::new(&session, conversation_id.clone(), asked, answered),
                },
                REPLY_DEADLINE,
            )
            .await
            .expect("the store answers")
            .result
            .expect("the turn is saved");
        let saved = store
            .ask_with_timeout(LoadConversationHistory { conversation_id }, REPLY_DEADLINE)
            .await
            .expect("the store answers")
            .result
            .expect("the history loads");

        let second = MockServer::start(vec![Round::text("Four, as I said.")]).await;
        let ai = launched(provider(&second, after))
            .await
            .expect("it launches");
        let chat = ai.conversation().restore(saved).build().await;
        let reply = chat.send("Say it again.").await.expect("an answer");
        assert_eq!(reply.text, "Four, as I said.");

        let request = &second.requests()[0];
        assert_eq!(
            request.get("input").is_some(),
            after == OpenAiApi::Responses
        );
        let work = tool_work(request);
        assert_eq!(work.len(), 2, "{before} to {after}: {request}");
        assert_eq!((work[0].0, work[1].0), ("call", "result"));
        assert_eq!(work[0].1, work[1].1, "a result names its call");
        // What a model reasoned is sealed for the API it came from.
        assert!(!request.to_string().contains("sealed"), "{request}");
    }
}

fn provider(server: &MockServer, api: OpenAiApi) -> ProviderConfig {
    ProviderConfig::openai("sk-test")
        .with_model("gpt-scripted")
        .with_base_url(server.base_url())
        .with_api(api)
}

async fn launched(provider: ProviderConfig) -> Result<ActonAI, ActonAIError> {
    ActonAI::builder()
        .app_name("openai-responses")
        .provider_named("openai", provider)
        .default_provider("openai")
        .with_builtin_tools(&["calculate"])
        .launch()
        .await
}

#[tokio::test]
async fn a_turn_hands_its_reasoning_back_streamed_and_whole() {
    for streamed in [true, false] {
        let server = MockServer::start(a_sum_then("It is 4.")).await;
        let mut provider = provider(&server, OpenAiApi::Responses);
        if !streamed {
            provider = provider.without_streaming();
        }
        let ai = launched(provider).await.expect("it launches");
        let reply = ai
            .prompt("What is 2 + 2?")
            .collect()
            .await
            .expect("an answer");
        assert_eq!(reply.text, "It is 4.");

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests.iter().all(|sent| sent["store"] == false));
        assert!(requests.iter().all(|sent| sent["stream"] == streamed));
        let input = requests[1]["input"].as_array().expect("a history");
        let at = |kind: &str| input.iter().position(|item| item["type"] == kind);
        let reasoning = at("reasoning").expect("the reasoning goes back");
        assert!(input[reasoning]["encrypted_content"].is_string());
        assert!(Some(reasoning) < at("function_call"));
        assert!(at("function_call") < at("function_call_output"));
    }
}

#[tokio::test]
async fn a_setting_with_no_field_is_refused_at_launch_and_when_asked() {
    let server = MockServer::start(vec![]).await;
    let seeded = SamplingParams::new().with_seed(7);
    let error = launched(provider(&server, OpenAiApi::Responses).with_sampling(seeded.clone()))
        .await
        .expect_err("a seed has no field")
        .to_string();
    assert!(error.contains("providers.openai.seed"), "{error}");
    assert!(error.contains("api = \"chat-completions\""), "{error}");

    let ai = launched(provider(&server, OpenAiApi::Responses))
        .await
        .expect("it launches");
    let error = ai.check_sampling("openai", &seeded).expect_err("the same");
    assert!(error.to_string().contains("`seed`"), "{error}");
    assert!(error.to_string().contains("'openai'"), "{error}");

    let ai = launched(provider(&server, OpenAiApi::ChatCompletions).with_sampling(seeded.clone()))
        .await
        .expect("Chat Completions has it");
    ai.check_sampling("openai", &seeded).expect("it is sent");
    assert_eq!(server.request_count(), 0);
}

/// A provider that may take over is checked too: the setting would be sent
/// to it when it does.
#[tokio::test]
async fn a_setting_is_checked_against_the_providers_that_may_take_over() {
    let server = MockServer::start(vec![]).await;
    let ai = ActonAI::builder()
        .app_name("openai-responses-failover")
        .provider_named(
            "local",
            ProviderConfig::openai_compatible(server.base_url(), "m").with_failover(["openai"]),
        )
        .provider_named("openai", provider(&server, OpenAiApi::Responses))
        .default_provider("local")
        .launch()
        .await
        .expect("it launches");
    let error = ai
        .check_sampling("local", &SamplingParams::new().with_seed(7))
        .expect_err("the second one cannot be sent it");
    assert!(error.to_string().contains("'openai'"), "{error}");
}

#[tokio::test]
async fn eval_and_run_job_refuse_such_a_setting_before_any_request() {
    let server = MockServer::start(vec![]).await;
    let dir = tempfile::tempdir().expect("a folder");
    std::fs::write(
        dir.path().join("cases.jsonl"),
        json!({"id": "one", "input": "2 + 2", "expect": {"contains": "4"}}).to_string(),
    )
    .expect("the dataset is written");
    configure(dir.path(), &server, RESPONSES, "");
    let eval = ["eval", "sums", "--dataset", "cases.jsonl"];
    let job = ["run-job", "sums"];

    for command in [&eval[..], &job[..]] {
        let args = [command, &["--seed", "7"]].concat();
        let output = acton(dir.path(), &args, "2 + 2").await;
        assert!(!output.status.success(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("`seed`"), "{stderr}");
        assert!(stderr.contains("api = \"chat-completions\""), "{stderr}");
    }
    // Set in the provider's own section it is refused as well.
    configure(dir.path(), &server, RESPONSES, "seed = 7");
    let output = acton(dir.path(), &job, "2 + 2").await;
    assert!(!output.status.success(), "{output:?}");
    assert_eq!(server.request_count(), 0);
}

/// The record names the API, and so does the setup two runs are compared
/// by.
#[tokio::test]
async fn a_record_says_which_api_was_used() {
    let mut said = Vec::new();
    for api in [RESPONSES, CHAT_COMPLETIONS] {
        let server = MockServer::start(a_sum_then("It is 4.")).await;
        let dir = tempfile::tempdir().expect("a folder");
        configure(dir.path(), &server, api, "");
        let output = acton(
            dir.path(),
            &["run-job", "sums", "--record", "run.json"],
            "2 + 2",
        )
        .await;
        assert!(output.status.success(), "{output:?}");
        let record = std::fs::read(dir.path().join("run.json")).expect("a record");
        let record: Value = serde_json::from_slice(&record).expect("JSON");
        let rounds = record["rounds"].as_array().expect("rounds");
        assert!(rounds.iter().all(|round| round["api"] == api), "{record}");
        let provider = &record["meta"]["setup"]["parts"]["provider"];
        said.push(provider.as_str().expect("a word").to_string());
    }
    assert!(said[0].starts_with("openai over responses at "), "{said:?}");
    assert!(said[1].starts_with("openai at "), "{said:?}");
}
