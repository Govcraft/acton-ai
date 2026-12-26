//! An MCP server this runtime starts is not given the environment
//! variables that hold the runtime's own keys, unless its configuration
//! asks for one with `inherit_env`.
//!
//! The "server" here is a shell script that writes down what it was given
//! and exits, so the launch fails after the script has run. That failure
//! is part of the test: it is where a person looks, and it has to say what
//! was kept back.
#![cfg(unix)]

use acton_ai::config::McpServerConfig;
use acton_ai::launch::LaunchEvent;
use acton_ai::prelude::*;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// A variable this test process has, and its value. A provider configured
/// with that value as its key makes the variable one that holds a key,
/// without this test changing the process's environment.
fn a_variable() -> (String, String) {
    std::env::vars()
        .filter(|(name, value)| name != "PATH" && value.len() > 3)
        .min()
        .expect("the test process has an environment")
}

/// A server that writes the value it has for `variable`, or `unset`, into
/// `seen`, and then exits without speaking MCP.
fn server(variable: &str, seen: &Path) -> McpServerConfig {
    McpServerConfig::stdio("/bin/sh")
        .with_args([
            "-c".to_string(),
            format!("printf '%s' \"${{{variable}-unset}}\" > \"$SEEN\""),
        ])
        .with_env_var("SEEN", seen.to_string_lossy())
}

/// Launches a runtime whose provider key is `key` with `server` as its one
/// MCP server, and returns the launch's error and its MCP notices.
async fn launch(key: &str, server: McpServerConfig) -> (String, Vec<String>) {
    let notices = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&notices);
    let launched = ActonAI::builder()
        .app_name("mcp-env")
        .provider(
            ProviderConfig::openai_compatible("http://127.0.0.1:9/v1", "mock-model")
                .with_api_key(key),
        )
        .with_mcp_server("notes", server)
        .launch_reporter(move |event| {
            if let LaunchEvent::McpNotice { server, text } = event {
                assert_eq!(server, "notes");
                heard.lock().unwrap().push(text);
            }
        })
        .launch()
        .await;
    let Err(error) = launched else {
        panic!("a script that speaks no MCP cannot be a server");
    };
    let error = error.to_string();
    let notices = notices.lock().unwrap().clone();
    (error, notices)
}

#[tokio::test]
async fn a_server_is_started_without_a_variable_that_holds_a_key() {
    let (variable, key) = a_variable();
    let dir = tempfile::tempdir().unwrap();
    let seen = dir.path().join("seen");

    let (error, notices) = launch(&key, server(&variable, &seen)).await;

    assert_eq!(std::fs::read_to_string(&seen).unwrap(), "unset");
    // Said once at launch, and again with the failure.
    assert_eq!(notices.len(), 1, "{notices:?}");
    let line = format!("`inherit_env = [\"{variable}\"");
    assert!(notices[0].contains("MCP server 'notes'"), "{notices:?}");
    assert!(notices[0].contains(&line), "{notices:?}");
    assert!(error.contains(&notices[0]), "{error}");
    assert!(!error.contains(&key), "{error}");
}

#[tokio::test]
async fn a_server_that_asks_for_the_variable_is_given_it() {
    let (variable, key) = a_variable();
    let dir = tempfile::tempdir().unwrap();
    let seen = dir.path().join("seen");
    let asking = server(&variable, &seen).with_inherit_env([variable.clone()]);

    let (error, notices) = launch(&key, asking).await;

    assert_eq!(std::fs::read_to_string(&seen).unwrap(), key);
    assert!(notices.is_empty(), "{notices:?}");
    assert!(!error.contains("inherit_env"), "{error}");
}

#[tokio::test]
async fn a_variable_the_server_config_sets_keeps_the_value_set_there() {
    let (variable, key) = a_variable();
    let dir = tempfile::tempdir().unwrap();
    let seen = dir.path().join("seen");
    let setting = server(&variable, &seen).with_env_var(variable.clone(), "its own");

    let (error, notices) = launch(&key, setting).await;

    assert_eq!(std::fs::read_to_string(&seen).unwrap(), "its own");
    assert!(notices.is_empty(), "{notices:?}");
    assert!(!error.contains("inherit_env"), "{error}");
}

#[tokio::test]
async fn a_variable_that_holds_no_key_reaches_the_server() {
    let (variable, value) = a_variable();
    let dir = tempfile::tempdir().unwrap();
    let seen = dir.path().join("seen");

    let (error, notices) = launch("a-key-no-variable-holds", server(&variable, &seen)).await;

    assert_eq!(std::fs::read_to_string(&seen).unwrap(), value);
    assert!(notices.is_empty(), "{notices:?}");
    assert!(!error.contains("inherit_env"), "{error}");
}
