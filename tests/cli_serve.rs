//! `acton-ai serve`, end to end, as the real binary: it starts, a tick sent
//! the moment its socket appears runs the heartbeat entry that was due, and a
//! drain makes it exit cleanly.
#![cfg(all(feature = "ipc", unix))]
mod mock_llm;

use acton_ai::clock::{read_journal, EventTime};
use acton_ai::memory::persistence::{
    create_heartbeat_entry, create_session, initialize_schema, open_database,
};
use acton_ai::memory::PersistenceConfig;
use acton_ai::types::AgentId;
use mock_llm::{MockServer, Round};
use serde_json::Value;
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

const WAIT: Duration = Duration::from_secs(30);

fn acton(dir: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        .args(["--config", "acton-ai.toml"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .env("XDG_RUNTIME_DIR", dir.join(".run"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

async fn run(dir: &Path, args: &[&str]) -> Output {
    tokio::time::timeout(WAIT, acton(dir, args).output())
        .await
        .expect("the command finishes")
        .expect("the binary runs")
}

/// A project with one heartbeat entry due, and a model that answers once.
async fn project(server: &MockServer) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-test"

        [persistence]
        db_path = "{}"

        [introspection]
        socket_path = "{}"
        "#,
        server.base_url(),
        dir.path().join("acton-ai.db").display(),
        dir.path().join("control.sock").display(),
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");

    let db_path = dir.path().join("acton-ai.db");
    let database = open_database(&PersistenceConfig::new(db_path.to_string_lossy()))
        .await
        .expect("the database opens");
    let conn = database.connect().expect("a connection");
    initialize_schema(&conn).await.expect("the schema");
    create_session(&conn, "main", &AgentId::new(), None, None)
        .await
        .expect("a session");
    create_heartbeat_entry(
        &conn,
        "main",
        "Check the disk",
        Some("once"),
        None,
        EventTime::parse_rfc3339("2026-01-01T00:00:00Z").expect("a time"),
    )
    .await
    .expect("an entry");
    dir
}

#[tokio::test]
async fn serve_runs_what_is_due_on_a_tick_and_exits_on_a_drain() {
    let server = MockServer::start(vec![Round::text("The disk is fine.")]).await;
    let dir = project(&server).await;
    let socket = dir.path().join("control.sock");

    let mut serve = acton(dir.path(), &["serve", "--tick-journal", "ticks.jsonl"])
        .spawn()
        .expect("serve starts");
    let mut reports = BufReader::new(serve.stdout.take().expect("stdout is piped")).lines();

    // Tick as soon as the socket is there, without waiting for serve to say
    // it is ready: a tick the process acknowledges must start a pass.
    tokio::time::timeout(WAIT, async {
        while !socket.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("serve opens its socket");
    let tick = run(dir.path(), &["tick"]).await;
    assert!(
        tick.status.success(),
        "tick failed: {}",
        String::from_utf8_lossy(&tick.stderr)
    );

    let line = tokio::time::timeout(WAIT, reports.next_line())
        .await
        .expect("serve reports the pass")
        .expect("stdout is readable")
        .expect("serve printed a report");
    let report: Value = serde_json::from_str(&line).expect("the report is JSON");
    assert_eq!(report["tick"], 1, "{report}");
    assert_eq!(report["entries_processed"], 1, "{report}");
    assert_eq!(report["results"][0]["status"], "ok", "{report}");
    assert_eq!(
        report["results"][0]["response_text"], "The disk is fine.",
        "{report}"
    );
    assert_eq!(server.request_count(), 1);

    // A second process must not write the same journal.
    let second = run(dir.path(), &["serve", "--tick-journal", "ticks.jsonl"]).await;
    assert!(!second.status.success());
    assert!(
        String::from_utf8_lossy(&second.stderr).contains("already writing the tick journal"),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );

    let drain = run(dir.path(), &["drain"]).await;
    assert!(drain.status.success());
    let status = tokio::time::timeout(WAIT, serve.wait())
        .await
        .expect("serve exits after a drain")
        .expect("serve can be waited for");
    assert!(status.success(), "serve exited with {status}");

    let journal = read_journal(&dir.path().join("ticks.jsonl")).expect("the journal reads back");
    assert_eq!(journal.len(), 1);
    assert_eq!(report["timestamp"], journal[0].at.to_rfc3339());
}

#[tokio::test]
async fn a_sigterm_as_soon_as_the_socket_appears_drains_instead_of_killing() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server).await;
    let socket = dir.path().join("control.sock");

    let mut serve = acton(dir.path(), &["serve"]).spawn().expect("serve starts");
    tokio::time::timeout(WAIT, async {
        while !socket.exists() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("serve opens its socket");

    let pid = serve.id().expect("serve is running").to_string();
    let kill = std::process::Command::new("kill")
        .args(["-TERM", &pid])
        .status()
        .expect("kill runs");
    assert!(kill.success());

    // Killed by the signal, the status has no exit code; drained, it is 0.
    let status = tokio::time::timeout(WAIT, serve.wait())
        .await
        .expect("serve exits after SIGTERM")
        .expect("serve can be waited for");
    assert_eq!(status.code(), Some(0), "serve exited with {status}");
    assert_eq!(server.request_count(), 0);
}
