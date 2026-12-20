//! Verify how jobs resolve prompts before sending them to a provider.
mod mock_llm;

use mock_llm::{provider_toml, MockServer, Round};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use tokio::process::Command;

fn cli(cwd: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    cmd.current_dir(cwd)
        .env_remove("ACTON_SESSION")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    cmd
}

fn write_config(path: &Path, server: &MockServer, prompt: &str) {
    let provider = provider_toml("local", server, "mock-model");
    fs::write(
        path,
        format!(
            r#"{provider}
            [jobs.narrate]
            {prompt}
            message_template = "Tell the story."
            tools = []

            [jobs.unused]
            system_prompt_file = "does-not-exist.md"
        "#
        ),
    )
    .unwrap();
}

#[tokio::test]
async fn reads_the_selected_prompt_relative_to_config_on_every_invocation() {
    let server = MockServer::start(vec![Round::text("done"); 2]).await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("config");
    let file = base.join("prompts/narrator.md");
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    let config = base.join("roles.toml");
    write_config(
        &config,
        &server,
        r#"system_prompt_file = "prompts/narrator.md""#,
    );

    let prompts = ["  Keep {{input}} literal.\n", "Revised prompt.\n第二行\n"];
    for (i, prompt) in prompts.iter().enumerate() {
        fs::write(&file, prompt).unwrap();
        let mut command = cli(dir.path());
        command
            .arg("--config")
            .arg(&config)
            .args(["run-job", "narrate"]);
        if i == 0 {
            command.args(["--session", "first"]);
        }
        let output = command.output().await.unwrap();
        assert!(output.status.success(), "{output:?}");
    }

    let requests = server.requests();
    assert_eq!(requests.len(), prompts.len());
    for (request, prompt) in requests.iter().zip(prompts) {
        assert_eq!(request["messages"][0]["role"], "system");
        assert_eq!(request["messages"][0]["content"], prompt);
    }
    let output = cli(dir.path())
        .arg("--config")
        .arg(config)
        .args(["--json", "session", "show", "first"])
        .output()
        .await
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let session: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(session["system_prompt"], prompts[0]);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn resolves_relative_to_a_discovered_xdg_config() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = tempfile::tempdir().unwrap();
    let config_home = dir.path().join("xdg");
    let base = config_home.join("acton-ai");
    fs::create_dir_all(&base).unwrap();
    fs::write(base.join("role.md"), "XDG prompt").unwrap();
    fs::write(dir.path().join("role.md"), "wrong directory").unwrap();
    write_config(
        &base.join("config.toml"),
        &server,
        r#"system_prompt_file = "role.md""#,
    );
    let output = cli(dir.path())
        .env("XDG_CONFIG_HOME", config_home)
        .args(["run-job", "narrate"])
        .output()
        .await
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(server.requests()[0]["messages"][0]["content"], "XDG prompt");
}

#[tokio::test]
async fn accepts_absolute_paths_and_inline_literals_in_a_local_config() {
    let server = MockServer::start(vec![Round::text("done"); 3]).await;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("acton-ai.toml");
    let file = dir.path().join("role.md");
    fs::write(&file, "from disk").unwrap();
    let path = serde_json::to_string(&file).unwrap();
    for source in [
        format!("system_prompt_file = {path}"),
        r#"system_prompt = "role.md""#.into(),
    ] {
        write_config(&config, &server, &source);
        let output = cli(dir.path())
            .args(["run-job", "narrate"])
            .output()
            .await
            .unwrap();
        assert!(output.status.success(), "{output:?}");
    }
    // Loading from a file must produce the same request as setting the
    // identical text through the library's system prompt API.
    let ai = mock_llm::runtime_pointed_at(&server, "job-system-file").await;
    ai.prompt("Tell the story.")
        .system("from disk")
        .collect()
        .await
        .unwrap();
    ai.shutdown().await.unwrap();
    let requests = server.requests();
    assert_eq!(requests[0], requests[2]);
    assert_eq!(requests[1]["messages"][0]["content"], "role.md");
}

#[tokio::test]
async fn unreadable_prompt_fails_with_job_and_path_before_any_provider_request() {
    let server = MockServer::start(vec![Round::text("unexpected")]).await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("config");
    fs::create_dir(&base).unwrap();
    let config = base.join("roles.toml");
    let file = base.join("role.md");
    write_config(&config, &server, r#"system_prompt_file = "role.md""#);
    for data in [None, Some(&[0xff, 0xfe])] {
        if let Some(bytes) = data {
            fs::write(&file, bytes).unwrap();
        }
        let output = cli(dir.path())
            .arg("--config")
            .arg(&config)
            .args(["run-job", "narrate"])
            .output()
            .await
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        for expected in ["narrate", "system_prompt_file", &file.display().to_string()] {
            assert!(error.contains(expected), "{error}");
        }
    }
    assert_eq!(server.request_count(), 0);
}

#[test]
fn job_prompt_requires_exactly_one_source_including_empty_literals() {
    for source in [
        "",
        "system_prompt = \"literal\"\nsystem_prompt_file = \"file.md\"",
        "system_prompt = \"\"\nsystem_prompt_file = \"file.md\"",
    ] {
        let error = acton_ai::config::from_str(&format!("[jobs.narrate]\n{source}"))
            .unwrap_err()
            .to_string();
        for expected in ["narrate", "system_prompt", "system_prompt_file"] {
            assert!(error.contains(expected), "{error}");
        }
    }
    for source in ["system_prompt = \"\"", "system_prompt_file = \"role.md\""] {
        let config = acton_ai::config::from_str(&format!("[jobs.narrate]\n{source}")).unwrap();
        let text = toml::to_string(&config).unwrap();
        let serialized: toml::Value = toml::from_str(&text).unwrap();
        assert_eq!(
            serialized["jobs"]["narrate"],
            toml::from_str::<toml::Value>(source).unwrap()
        );
        acton_ai::config::from_str(&text).unwrap();
    }
}
