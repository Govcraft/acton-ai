//! Check per-invocation settings at the CLI, HTTP and persistence boundaries.
pub mod mock_llm;

use acton_ai::cli::Cli;
use clap::Parser;
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};

async fn invoke(root: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(root)
        .args(["--config", "settings/model.toml", "--json"])
        .args(args)
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_SESSION")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

fn fixture(settings: &str) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("settings")).unwrap();
    std::fs::write(root.path().join("settings/model.toml"), settings).unwrap();
    root
}

fn result(output: &Output) -> Value {
    assert!(output.status.success(), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn repeated_flags_survive_subcommand_boundaries_and_debug_hides_values() {
    let cli = Cli::try_parse_from([
        "acton-ai",
        "--set",
        "providers.local.api_key=sensitive-test-key",
        "--unset",
        "jobs.write.tools",
        "config",
        "--set=defaults.max_tool_rounds=3",
        "--unset",
        "providers.local.seed",
    ])
    .unwrap();
    assert!(!format!("{cli:?}").contains("sensitive-test-key"));
    assert_eq!(
        cli.overrides.set,
        [
            "providers.local.api_key=sensitive-test-key",
            "defaults.max_tool_rounds=3"
        ]
    );
    assert_eq!(
        cli.overrides.unset,
        ["jobs.write.tools", "providers.local.seed"]
    );
}

#[test]
fn command_help_describes_only_applicable_edits() {
    for subcommand in ["status", "pause", "audit"] {
        let help = Cli::try_parse_from(["acton-ai", subcommand, "--help"])
            .unwrap_err()
            .to_string();
        assert!(!help.contains("--set"), "{help}");
    }
    let help = Cli::try_parse_from(["acton-ai", "session", "list", "--help"])
        .unwrap_err()
        .to_string();
    assert!(help.contains("persistence.db_path"), "{help}");
}

#[tokio::test]
async fn no_file_is_required_to_configure_a_named_provider_with_a_quoted_key() {
    let dir = tempfile::tempdir().unwrap();
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path())
        .env("XDG_DATA_HOME", dir.path())
        .env_remove("ACTON_PROVIDER")
        .args([
            "--json",
            "--set",
            "providers.'local.dev'.type=openai",
            "config",
            "--set",
            "providers.'local.dev'.model='001'",
            "--set",
            r#"providers.'local.dev'.extra_body."adapter=\"v1\""=a=b"#,
        ])
        .output()
        .await
        .unwrap();
    let report = result(&output);
    assert!(report["config_path"].is_null());
    assert_eq!(report["config"]["providers"]["local.dev"]["model"], "001");
    assert_eq!(
        report["config"]["providers"]["local.dev"]["extra_body"]["adapter=\"v1\""],
        "a=b"
    );
    assert_eq!(report["default_provider"]["effective"], "local.dev");
    assert!(!dir.path().join("acton-ai.toml").exists());
}

#[tokio::test]
async fn unsetting_the_default_reports_the_same_fallback_used_for_completion_limits() {
    let server = MockServer::start(vec![Round::text("ok")]).await;
    let dir = fixture(&format!(
        r#"default_provider = "other"
        {}
        {}
        [jobs.write]
        system_prompt = "Write."
        message_template = "Draft"
        tools = []
        "#,
        provider_toml("default", &server, "fallback"),
        provider_toml("other", &server, "original"),
    ));
    let root = dir.path();
    let flags = ["--unset", "default_provider"];
    let report = result(&invoke(root, &[flags[0], flags[1], "config"]).await);
    assert_eq!(report["default_provider"]["effective"], "default");
    assert_eq!(report["default_provider"]["source"], "inferred-named");
    result(
        &invoke(
            root,
            &[flags[0], flags[1], "run-job", "write", "--max-tokens", "77"],
        )
        .await,
    );
    assert_eq!(server.requests()[0]["model"], "fallback");
    assert_eq!(server.requests()[0]["max_tokens"], 77);
    let original = result(&invoke(root, &["config"]).await);
    assert_eq!(original["default_provider"]["effective"], "other");
}

#[tokio::test]
async fn nonfinite_sampling_cannot_become_a_null_request_field() {
    for (path, raw) in [
        ("jobs.write.temperature", "nan"),
        ("providers.local.top_p", "inf"),
        ("jobs.write.frequency_penalty", "+inf"),
        ("providers.local.presence_penalty", "-inf"),
    ] {
        let assignment = format!("{path}={raw}");
        let config = "providers.local.type='ollama'\nproviders.local.model='test'\njobs.write.system_prompt='Write.'\n";
        let file = fixture(&format!("{config}{assignment}"));
        let clean = fixture(config);
        for output in [
            invoke(file.path(), &["config"]).await,
            invoke(clean.path(), &["config", "--set", &assignment]).await,
        ] {
            let diagnostic = String::from_utf8_lossy(&output.stderr);
            assert!(
                !output.status.success() && mock_llm::only_an_error(&output.stdout),
                "{output:?}"
            );
            assert!(
                diagnostic.contains(path) && diagnostic.contains("finite"),
                "{diagnostic}"
            );
        }
    }
}

#[tokio::test]
async fn overrides_reach_model_and_job_but_never_the_next_call_or_file() {
    let server = MockServer::start(vec![Round::text("done"); 2]).await;
    let config = format!(
        r#"{}
        seed = 42
        extra_body = {{ option = {{ a = true }} }}
        [jobs.write]
        system_prompt = "Original"
        message_template = "First"
        tools = ["calculate"]
        "#,
        provider_toml("local", &server, "original")
    );
    let dir = fixture(&config);
    std::fs::write(dir.path().join("settings/editor.md"), "File prompt.").unwrap();
    let command = ["run-job", "write"];
    let options = [
        "--set",
        "providers.local.model=changed",
        "--set",
        "providers.local.seed=43",
        "--set",
        "providers.local.extra_body.option.b=[1, 2]",
        "--set",
        "jobs.write.message_template=Rewrite this x=y",
        "--set",
        "jobs.write.tools=[]",
        "--set",
        "jobs.write.system_prompt_file=editor.md",
        "--unset",
        "jobs.write.system_prompt",
    ];
    result(&invoke(dir.path(), &[&command[..], &options].concat()).await);
    result(&invoke(dir.path(), &command).await);

    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["model"], "changed");
    assert_eq!(requests[0]["seed"], 43);
    assert_eq!(requests[0]["option"], json!({"a":true,"b":[1,2]}));
    assert_eq!(requests[0]["messages"][0]["content"], "File prompt.");
    assert_eq!(requests[0]["messages"][1]["content"], "Rewrite this x=y");
    assert!(requests[0].get("tools").is_none());
    assert_eq!(requests[1]["model"], "original");
    assert_eq!(requests[1]["seed"], 42);
    assert_eq!(requests[1]["option"], json!({"a":true}));
    assert_eq!(requests[1]["messages"][0]["content"], "Original");
    assert_eq!(requests[1]["tools"][0]["function"]["name"], "calculate");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("settings/model.toml")).unwrap(),
        config
    );
}

#[tokio::test]
async fn every_config_section_accepts_the_same_values_from_file_and_flags() {
    // Use dotted assignments as both valid TOML and command arguments.
    // Inspection must not launch providers, MCP processes or local services.
    let settings = r#"default_provider="local"
providers.local.type="openai-compatible"
providers.local.model="test"
providers.local.rate_limit={ requests_per_minute = 10, tokens_per_minute = 5000 }
jobs.write.system_prompt="Write."
jobs.write.seed=43
cli.default_session="editor"
defaults.max_tool_rounds=4
persistence.db_path="review.db"
skills.paths=["skills"]
context.reserved_for_response=800
sandbox.limits.max_memory_mb=256
budget.providers.local=1.5
telemetry.service_name="writer"
introspection.enabled=true
audit.durability="strict"
checkpoint.policy="resume_on_request"
tool_policy.per_turn_caps.read_file=2
mcp_servers.docs.command="unused"
mcp_servers.docs.enabled_tools=["search"]"#;
    let dir = fixture(settings);
    let path = dir.path().join("settings/model.toml");
    let from_file = result(&invoke(dir.path(), &["config"]).await);
    std::fs::write(&path, "").unwrap();
    let mut args = vec!["config"];
    for assignment in settings.lines() {
        args.extend(["--set", assignment]);
    }
    let from_flags = result(&invoke(dir.path(), &args).await);
    assert_eq!(from_flags, from_file);
    assert!(std::fs::read_to_string(&path).unwrap().is_empty());
    assert!(!path.with_file_name("review.db").exists());
}

#[tokio::test]
async fn config_checks_types_and_redacts_secrets_after_applying_settings() {
    let dir = fixture(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "original"
        [sandbox]
        retired_unrelated_key = "ignored"
        "#,
    );
    let out = invoke(
        dir.path(),
        &[
            "--set",
            "providers.local.api_key=sensitive-test-key",
            "--set",
            "telemetry.headers.Authorization=Bearer sensitive-test-key",
            "--set",
            "mcp_servers.files.env.API_KEY=sensitive-test-key",
            "--set",
            "defaults.max_tool_rounds=2",
            "--set",
            "defaults.max_tool_rounds=9",
            "--set",
            "providers.local.context_window_tokens=4096",
            "--set",
            "providers.local.extra_body={ nested = { active = false } }",
            "--set",
            "sandbox.paths.read_exec=['/a', '/b']",
            "--set",
            "default_provider=local",
            "config",
        ],
    )
    .await;
    assert!(!String::from_utf8_lossy(&out.stdout).contains("sensitive-test-key"));
    assert!(!String::from_utf8_lossy(&out.stderr).contains("sensitive-test-key"));
    let report = result(&out);
    assert_eq!(report["default_provider"]["effective"], "local");
    let config = &report["config"];
    assert_eq!(config["defaults"]["max_tool_rounds"], 9);
    assert_eq!(config["providers"]["local"]["context_window_tokens"], 4096);
    assert_eq!(
        config["providers"]["local"]["extra_body"]["nested"]["active"],
        false
    );
    assert_eq!(config["sandbox"]["paths"]["read_exec"], json!(["/a", "/b"]));
    assert_eq!(config["providers"]["local"]["api_key"], "[redacted]");
    assert_eq!(
        config["mcp_servers"]["files"]["env"]["API_KEY"],
        "[redacted]"
    );
    assert_eq!(
        config["telemetry"]["headers"]["Authorization"],
        "[redacted]"
    );
}

#[tokio::test]
async fn bad_overrides_fail_before_dispatch_and_do_not_echo_the_value() {
    let server = MockServer::start(vec![]).await;
    let dir = fixture(&format!(
        r#"{}
        [jobs.write]
        system_prompt = "Original"
        message_template = "First"
        tools = []
    "#,
        provider_toml("local", &server, "original")
    ));
    for (flag, assignment, key) in [
        (
            "--set",
            "jobs.write.sead=sensitive-test-key",
            "jobs.write.sead",
        ),
        (
            "--set",
            "providers.local.api_kye=sensitive-test-key",
            "providers.local.api_kye",
        ),
        (
            "--set",
            "defaults.unknown=sensitive-test-key",
            "defaults.unknown",
        ),
        ("--set", "defaults={ rounds = 7 }", "defaults.rounds"),
        (
            "--set",
            "providers.local.seed=bad, expected sensitive-test-key",
            "providers.local.seed",
        ),
        (
            "--set",
            "providers.local.rate_limit.typo=2",
            "providers.local.rate_limit.typo",
        ),
        (
            "--set",
            "providers.local.extra_body.model=sensitive-test-key",
            "reserved request field",
        ),
        (
            "--set",
            "jobs.write.system_prompt_file=sensitive-test-key",
            "must set exactly one",
        ),
        ("--set", "jobs.write.tools=[", "jobs.write.tools"),
        (
            "--set",
            "providers.local.model.typo=new",
            "providers.local.model.typo",
        ),
        ("--set", "no.such.path=5", "no.such.path"),
        ("--unset", "jobs.write.typo", "jobs.write.typo"),
    ] {
        let out = invoke(dir.path(), &["run-job", "write", flag, assignment]).await;
        assert!(!out.status.success(), "{flag} {assignment}");
        let diagnostic = String::from_utf8_lossy(&out.stderr);
        assert!(mock_llm::only_an_error(&out.stdout), "{out:?}");
        assert!(diagnostic.contains(key), "{diagnostic}");
        assert!(!diagnostic.contains("sensitive-test-key"), "{diagnostic}");
    }
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn chat_and_session_share_config_relative_storage_and_consistent_defaults() {
    let server = MockServer::start(vec![Round::text("done"); 2]).await;
    let dir = fixture(&format!(
        r#"{}
        [cli]
        default_session = "editor"
        default_system_prompt = "File default"
        memory = false
        [defaults]
        date_in_prompt = false
        [persistence]
        db_path = "file.db"
    "#,
        provider_toml("local", &server, "original")
    ));
    let root = dir.path();
    let configured = result(&invoke(root, &["chat", "-m", "hello"]).await);
    assert_eq!(configured["session"], "editor");
    assert!(root.join("settings/file.db").is_file());
    let flags = ["--set", "persistence.db_path=temp.db"];
    let overridden = result(
        &invoke(
            root,
            &[
                flags[0],
                flags[1],
                "--set",
                "cli.default_session=name-from-config",
                "--set",
                "cli.default_system_prompt=Run default",
                "chat",
                "--session",
                "temporary",
                "--create",
                "--system",
                "Direct flag",
                "-m",
                "hello",
            ],
        )
        .await,
    );
    assert_eq!(overridden["session"], "temporary");
    assert!(root.join("settings/temp.db").is_file());
    assert_eq!(
        server.requests()[0]["messages"][0]["content"],
        "File default"
    );
    assert_eq!(
        server.requests()[1]["messages"][0]["content"],
        "Direct flag"
    );
    let report = result(&invoke(root, &[flags[0], flags[1], "config"]).await);
    assert!(Path::new(report["db_path"].as_str().unwrap()).ends_with("settings/temp.db"));
    let temporary =
        result(&invoke(root, &["session", "show", "temporary", flags[0], flags[1]]).await);
    assert_eq!(temporary["recent_messages"][1]["content"], "done");
    assert!(!invoke(root, &["session", "show", "temporary"])
        .await
        .status
        .success());
    assert!(!root.join("settings/acton-ai.db").exists());
}

#[tokio::test]
async fn unrelated_commands_reject_settings_that_would_have_no_effect() {
    let dir = fixture("");
    for args in [&["status"][..], &["session", "list"], &["audit", "verify"]] {
        let changes = &["--set", "defaults.max_tool_rounds=2"][..];
        for command in [[args, changes], [changes, args]] {
            let output = invoke(dir.path(), &command.concat()).await;
            assert!(!output.status.success(), "{command:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("--set"),
                "{output:?}"
            );
        }
    }
}

#[tokio::test]
async fn heartbeat_and_session_resolve_the_same_db_even_with_a_broken_provider() {
    let server = MockServer::start(vec![]).await;
    let dir = fixture(&provider_toml("local", &server, "mock"));
    let root = dir.path();
    let report = result(
        &invoke(
            root,
            &["heartbeat", "--set", "persistence.db_path=tasks.db"],
        )
        .await,
    );
    assert_eq!(report["entries_processed"], 0);
    assert!(root.join("settings/tasks.db").is_file());
    assert_eq!(server.request_count(), 0);
    std::fs::write(
        root.join("settings/model.toml"),
        "providers.local.model=42\npersistence.db_path='tasks.db'\n",
    )
    .unwrap();
    assert!(invoke(root, &["session", "list"]).await.status.success());
    assert!(!root.join("settings/acton-ai.db").exists());
    assert!(
        invoke(root, &["session", "--unset", "persistence.db_path", "list"])
            .await
            .status
            .success()
    );
    assert!(root.join("settings/acton-ai.db").is_file());
}
