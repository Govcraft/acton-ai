//! Telling the model what day it is, through a real runtime and the
//! scripted model.
//!
//! A model takes the end of its training data for the present. One line at
//! the end of the system message names the day. The line is read from the
//! runtime's time source, so these tests drive the time and read the line
//! back from what the model was sent. Nothing sleeps.

mod mock_llm;

use acton_ai::clock::{EventTime, TimeSource};
use acton_ai::prelude::*;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::Value;
use std::path::Path;
use std::process::{Output, Stdio};

fn at(text: &str) -> EventTime {
    EventTime::parse_rfc3339(text).expect("a time")
}

/// The line the model is told on the day `at` falls on, on this machine.
fn line_for(at: EventTime) -> String {
    let day = at.as_utc().with_timezone(&chrono::Local);
    format!("Today's date is {}.", day.format("%A, %Y-%m-%d"))
}

async fn runtime(server: &MockServer, time: &TimeSource, date: Option<bool>) -> ActonAI {
    let mut builder = ActonAI::builder()
        .app_name("date-in-prompt")
        .provider(ProviderConfig::openai_compatible(
            server.base_url(),
            "mock-model",
        ))
        .time_source(time.clone());
    if let Some(date) = date {
        builder = builder.date_in_prompt(date);
    }
    builder.launch().await.expect("a runtime")
}

fn first_message(request: &Value) -> (&str, &str) {
    let message = &request["messages"][0];
    (
        message["role"].as_str().expect("a role"),
        message["content"].as_str().expect("text"),
    )
}

#[tokio::test]
async fn a_prompt_is_sent_as_written_unless_the_date_is_asked_for() {
    let server = MockServer::start(vec![Round::text("ok"), Round::text("ok")]).await;
    let time = TimeSource::driven(at("2026-12-26T12:00:00Z"));
    let ai = runtime(&server, &time, None).await;

    ai.prompt("hello").collect().await.expect("an answer");
    ai.prompt("hello")
        .system("Be brief.")
        .collect()
        .await
        .expect("an answer");

    let requests = server.requests();
    assert_eq!(first_message(&requests[0]).0, "user");
    assert_eq!(first_message(&requests[1]), ("system", "Be brief."));
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn the_date_follows_the_system_prompt() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let now = at("2026-12-26T12:00:00Z");
    let ai = runtime(&server, &TimeSource::driven(now), Some(true)).await;

    ai.prompt("hello")
        .system("Be brief.")
        .collect()
        .await
        .expect("an answer");

    let requests = server.requests();
    let (role, system) = first_message(&requests[0]);
    assert_eq!(role, "system");
    assert!(
        system.starts_with(&format!("Be brief.\n\n{}", line_for(now))),
        "{system}"
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn without_a_system_prompt_the_date_is_the_system_message() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let now = at("2026-12-26T12:00:00Z");
    let ai = runtime(&server, &TimeSource::driven(now), Some(true)).await;

    ai.prompt("hello").collect().await.expect("an answer");

    let requests = server.requests();
    let (role, system) = first_message(&requests[0]);
    assert_eq!(role, "system");
    assert!(system.starts_with(&line_for(now)), "{system}");
    assert_eq!(requests[0]["messages"][1]["role"], "user");
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn one_prompt_can_go_without_the_date() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let time = TimeSource::driven(at("2026-12-26T12:00:00Z"));
    let ai = runtime(&server, &time, Some(true)).await;

    ai.prompt("hello")
        .system("Be brief.")
        .date_in_prompt(false)
        .collect()
        .await
        .expect("an answer");

    assert_eq!(
        first_message(&server.requests()[0]),
        ("system", "Be brief.")
    );
    ai.shutdown().await.expect("shutdown");
}

/// Every turn of a day sends the same system message, which is what a
/// provider's prompt cache needs, and a chat that runs past midnight is told
/// the new day on its next turn.
#[tokio::test]
async fn a_conversation_keeps_the_line_for_a_day_and_learns_the_next_day() {
    let server = MockServer::start(vec![Round::text("ok"); 3]).await;
    let morning = at("2026-12-26T09:00:00Z");
    let afternoon = at("2026-12-26T15:00:00Z");
    let two_days_on = at("2026-12-28T15:00:00Z");
    let time = TimeSource::driven(morning);
    let ai = runtime(&server, &time, Some(true)).await;
    let conversation = ai.conversation().system("Be brief.").build().await;

    conversation.send("one").await.expect("an answer");
    time.advance_to(afternoon).expect("time moves forward");
    conversation.send("two").await.expect("an answer");
    time.advance_to(two_days_on).expect("time moves forward");
    conversation.send("three").await.expect("an answer");

    let requests = server.requests();
    let systems: Vec<&str> = requests
        .iter()
        .map(|request| first_message(request).1)
        .collect();
    // Six hours apart can straddle midnight in some time zone, so the claim
    // is made for whichever case this machine is in.
    if line_for(morning) == line_for(afternoon) {
        assert_eq!(systems[0], systems[1]);
    }
    assert!(systems[1].contains(&line_for(afternoon)), "{}", systems[1]);
    assert!(
        systems[2].contains(&line_for(two_days_on)),
        "{}",
        systems[2]
    );
    assert_ne!(systems[1], systems[2]);
    // The history holds what was said, never the line: one system message,
    // and it is the first.
    let roles: Vec<&str> = requests[2]["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|message| message["role"].as_str().expect("a role"))
        .collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "user", "assistant", "user"]
    );
    ai.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn the_config_file_turns_it_on() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("acton-ai.toml");
    std::fs::write(
        &path,
        format!(
            "{}\n[defaults]\ndate_in_prompt = true\n",
            provider_toml("local", &server, "mock-model")
        ),
    )
    .expect("a config file");
    let now = at("2026-12-26T12:00:00Z");
    let ai = ActonAI::builder()
        .app_name("date-in-prompt")
        .from_config_file(&path)
        .expect("a config")
        .time_source(TimeSource::driven(now))
        .launch()
        .await
        .expect("a runtime");

    assert!(ai.default_date_in_prompt());
    ai.prompt("hello").collect().await.expect("an answer");

    let requests = server.requests();
    assert!(
        first_message(&requests[0]).1.starts_with(&line_for(now)),
        "{:?}",
        requests[0]["messages"][0]
    );
    ai.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------

fn project(server: &MockServer, extra: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(
        dir.path().join("acton-ai.toml"),
        format!(
            "{}\n{extra}\n[jobs.work]\nsystem_prompt = \"Do the work.\"\n\
             message_template = \"Go.\"\ntools = []\n",
            provider_toml("local", server, "mock-model")
        ),
    )
    .expect("a config file");
    dir
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs");
    assert!(output.status.success(), "{output:?}");
    output
}

fn system_sent(server: &MockServer) -> String {
    let requests = server.requests();
    first_message(&requests[0]).1.to_string()
}

#[tokio::test]
async fn chat_is_told_the_date() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let dir = project(&server, "");

    acton(dir.path(), &["chat", "-m", "what day is it?"]).await;

    let system = system_sent(&server);
    assert!(system.contains("Today's date is "), "{system}");
}

#[tokio::test]
async fn chat_is_not_told_the_date_when_the_config_says_no() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let dir = project(&server, "[defaults]\ndate_in_prompt = false\n");

    acton(dir.path(), &["chat", "-m", "what day is it?"]).await;

    let system = system_sent(&server);
    assert!(!system.contains("Today's date is "), "{system}");
}

/// A job is sent the same prompt whatever day it runs, and whatever the
/// config says for chats, unless the run asks for the date.
#[tokio::test]
async fn a_job_is_told_the_date_only_when_the_run_asks() {
    let server = MockServer::start(vec![Round::text("ok"), Round::text("ok")]).await;
    let dir = project(&server, "[defaults]\ndate_in_prompt = true\n");

    acton(dir.path(), &["run-job", "work"]).await;
    acton(dir.path(), &["run-job", "work", "--date"]).await;

    let requests = server.requests();
    assert_eq!(first_message(&requests[0]), ("system", "Do the work."));
    let told = first_message(&requests[1]).1;
    assert!(
        told.starts_with("Do the work.\n\nToday's date is "),
        "{told}"
    );
}
