//! The CLI's safety defaults, exercised through the real binary against a
//! scripted model: tools confined to the workspace, shell commands sandboxed
//! there, approval before anything changes, a first run that says what to do,
//! and `AGENTS.md` in the system prompt.
mod mock_llm;

use acton_ai::prelude::*;
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project directory with a config pointing at the scripted model.
///
/// `extra` is appended to the config, so each test states only the setting
/// it is about.
fn project(server: &MockServer, extra: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        {extra}
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

async fn acton(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        // A developer's own ~/.agents/AGENTS.md must not leak into the
        // system prompts these tests read back.
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

async fn run_job(dir: &Path, extra_args: &[&str]) -> Output {
    let mut args = vec!["--json"];
    args.extend_from_slice(extra_args);
    args.extend_from_slice(&["run-job", "work"]);
    let output = acton(dir, &args).await;
    assert!(output.status.success(), "{args:?}: {output:?}");
    output
}

/// A model that runs one shell command and then reports.
fn shell_then_done(command: &str) -> Vec<Round> {
    vec![
        Round::tool_call("call_1", "bash", json!({ "command": command })),
        Round::text("done"),
    ]
}

/// What the harness told the model about its tool call.
fn tool_result(server: &MockServer) -> String {
    let requests = server.requests();
    let follow_up = requests.get(1).expect("the model is told what happened");
    follow_up["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .rev()
        .find(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str())
        .expect("a tool result")
        .to_string()
}

fn system_prompt(server: &MockServer) -> String {
    let requests = server.requests();
    requests[0]["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .find(|message| message["role"] == "system")
        .and_then(|message| message["content"].as_str())
        .unwrap_or_default()
        .to_string()
}

#[tokio::test]
async fn an_unattended_run_refuses_a_shell_command_nobody_approved() {
    let server = MockServer::start(shell_then_done("echo pwned > made.txt")).await;
    let dir = project(&server, "");

    let output = run_job(dir.path(), &[]).await;

    assert!(
        !dir.path().join("made.txt").exists(),
        "the command must not have run"
    );
    let told = tool_result(&server);
    assert!(told.contains("not approved"), "{told}");
    assert_eq!(
        server.request_count(),
        2,
        "a refusal is a tool result the turn continues from, not an error"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--approval auto") && stderr.contains("[tool_policy] allow"),
        "the operator is told how to approve it: {stderr}"
    );
}

#[tokio::test]
async fn reading_needs_no_approval() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "read_file", json!({ "path": "notes.txt" })),
        Round::text("done"),
    ])
    .await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("notes.txt"), "the launch code is tulip").expect("a file");

    run_job(dir.path(), &[]).await;

    let told = tool_result(&server);
    assert!(told.contains("tulip"), "{told}");
}

#[tokio::test]
async fn a_library_runtime_gains_a_workspace_only_when_given_one() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "read_file", json!({ "path": "notes.txt" })),
        Round::text("done"),
    ])
    .await;
    let unconfined = mock_llm::runtime_pointed_at(&server, "trust-no-workspace").await;
    assert_eq!(unconfined.workspace(), None);
    unconfined.shutdown().await.expect("clean shutdown");

    let dir = tempfile::tempdir().expect("a workspace");
    std::fs::write(dir.path().join("notes.txt"), "relative paths resolve here").expect("a file");
    let confined = ActonAI::builder()
        .app_name("trust-workspace")
        .provider(ProviderConfig::openai_compatible(
            server.base_url().to_string(),
            "scripted",
        ))
        .with_builtins()
        .workspace(dir.path())
        .launch()
        .await
        .expect("runtime launches");
    assert_eq!(
        confined.workspace(),
        Some(dir.path().canonicalize().expect("canonical").as_path())
    );

    confined
        .prompt("read it")
        .collect()
        .await
        .expect("the turn completes");

    assert!(tool_result(&server).contains("relative paths resolve here"));
    confined.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn a_workspace_that_is_not_a_directory_fails_the_launch() {
    let error = ActonAI::builder()
        .app_name("trust-bad-workspace")
        .provider(ProviderConfig::openai_compatible(
            "http://127.0.0.1:1/v1".to_string(),
            "scripted",
        ))
        .workspace("/definitely/not/a/real/directory")
        .launch()
        .await
        .expect_err("no such directory");
    assert!(error.to_string().contains("workspace"), "{error}");
}

#[cfg(unix)]
#[tokio::test]
async fn an_approved_shell_command_leaves_its_files_in_the_project() {
    let server = MockServer::start(shell_then_done("pwd > where.txt && echo ok")).await;
    let dir = project(&server, "");

    run_job(dir.path(), &["--approval", "auto"]).await;

    let recorded = std::fs::read_to_string(dir.path().join("where.txt"))
        .expect("the file the command wrote is in the project, not a throwaway directory");
    assert_eq!(
        Path::new(recorded.trim()),
        dir.path().canonicalize().expect("canonical"),
        "the command ran in the project"
    );
}

/// The sandbox's child is this same binary, so the memory it takes for itself
/// counts against the limit too. A build whose allocator reserves a gigabyte
/// of addresses at startup has nothing left to run the command with.
#[cfg(unix)]
#[tokio::test]
async fn a_shell_command_runs_under_the_documented_memory_limit() {
    let server = MockServer::start(shell_then_done("echo ok > made.txt")).await;
    let dir = project(&server, "[sandbox.limits]\nmax_memory_mb = 256");

    run_job(dir.path(), &["--approval", "auto"]).await;

    assert!(
        dir.path().join("made.txt").exists(),
        "{}",
        tool_result(&server)
    );
}

#[cfg(unix)]
#[tokio::test]
async fn naming_the_tool_in_the_job_or_the_policy_is_approval_in_writing() {
    for extra in [
        "tools = [\"bash\"]",
        "[tool_policy]\nallow = [\"bash\"]",
        "[cli]\napproval = \"auto\"",
    ] {
        let server = MockServer::start(shell_then_done("echo ok > made.txt")).await;
        let dir = project(&server, extra);

        run_job(dir.path(), &[]).await;

        assert!(dir.path().join("made.txt").exists(), "with `{extra}`");
    }
}

/// A person who says `deny` means it for the tools they once listed too,
/// and the model is told that the mode refused the call.
#[cfg(unix)]
#[tokio::test]
async fn a_deny_somebody_wrote_comes_before_the_job_and_the_policy() {
    for listed in ["tools = [\"bash\"]", "[tool_policy]\nallow = [\"bash\"]"] {
        for (flags, written) in [
            (&["--approval", "deny"][..], ""),
            (&[][..], "\n[cli]\napproval = \"deny\""),
        ] {
            let server = MockServer::start(shell_then_done("echo ok > made.txt")).await;
            let dir = project(&server, &format!("{listed}{written}"));

            run_job(dir.path(), flags).await;

            let case = format!("`{listed}` with {flags:?} `{written}`");
            assert!(!dir.path().join("made.txt").exists(), "{case}");
            let told = tool_result(&server);
            assert!(told.contains("the approval mode refuses"), "{case}: {told}");
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn the_workspace_flag_moves_the_tools_and_nothing_else() {
    let server = MockServer::start(shell_then_done("echo ok > made.txt")).await;
    let dir = project(&server, "");
    let workspace = dir.path().join("checkout");
    std::fs::create_dir(&workspace).expect("a workspace");

    run_job(
        dir.path(),
        &["--approval", "auto", "--workspace", "checkout"],
    )
    .await;

    assert!(workspace.join("made.txt").exists());
    assert!(!dir.path().join("made.txt").exists());
}

#[tokio::test]
async fn file_tools_cannot_leave_the_workspace() {
    let outside = tempfile::tempdir().expect("somewhere else");
    let target = outside.path().join("escaped.txt");
    let server = MockServer::start(vec![
        Round::tool_call(
            "call_1",
            "write_file",
            json!({ "path": target.to_str().expect("utf-8"), "content": "x" }),
        ),
        Round::text("done"),
    ])
    .await;
    let dir = project(&server, "");

    run_job(dir.path(), &["--approval", "auto"]).await;

    assert!(!target.exists(), "the write must be refused");
    let told = tool_result(&server);
    assert!(!told.contains("\"success\":true"), "{told}");
}

/// Landlock is what stops a *shell command* writing outside the workspace,
/// and a kernel without it leaves the default best-effort sandbox unable to.
/// Probe for it with the sandbox's own machinery instead of guessing from
/// the kernel version.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn the_kernel_refuses_a_shell_write_outside_the_workspace() {
    let outside = tempfile::tempdir().expect("somewhere else");
    let target = outside.path().join("escaped.txt");
    let server = MockServer::start(shell_then_done(&format!(
        "echo x > {} ; echo inside > inside.txt",
        target.display()
    )))
    .await;
    // Enforce makes the run fail loudly where landlock is missing, which is
    // how this test tells "not supported here" from "supported and leaking".
    let dir = project(
        &server,
        "[sandbox]\nhardening = \"enforce\"\n[sandbox.paths]\nread_exec = [\"/\"]",
    );

    run_job(dir.path(), &["--approval", "auto"]).await;

    let told = tool_result(&server);
    if told.contains("landlock") || told.contains("seccomp") {
        eprintln!("skipping: this kernel cannot enforce the sandbox: {told}");
        return;
    }
    assert!(!target.exists(), "outside the workspace: {told}");
    assert!(dir.path().join("inside.txt").exists(), "inside it: {told}");
}

#[cfg(unix)]
#[tokio::test]
async fn the_default_sandbox_keeps_provider_keys_away_from_commands() {
    let server =
        MockServer::start(shell_then_done("echo key=[$SECRET_API_KEY] home=[$HOME]")).await;
    let dir = project(&server, "");

    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(["--json", "--approval", "auto", "run-job", "work"])
        .env("SECRET_API_KEY", "sk-do-not-leak")
        .env("HOME", dir.path())
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs");
    assert!(output.status.success(), "{output:?}");

    let told = tool_result(&server);
    assert!(told.contains("key=[]"), "{told}");
    assert!(!told.contains("sk-do-not-leak"), "{told}");
    assert!(
        !told.contains("home=[]"),
        "ordinary variables still arrive: {told}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn the_sandbox_can_be_switched_off_in_config() {
    let server = MockServer::start(shell_then_done("echo key=[$SECRET_API_KEY]")).await;
    let dir = project(&server, "[sandbox]\nenabled = false");

    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(["--json", "--approval", "auto", "run-job", "work"])
        .env("SECRET_API_KEY", "visible-without-a-sandbox")
        .env("HOME", dir.path())
        .stdin(Stdio::null())
        .output()
        .await
        .expect("the binary runs");
    assert!(output.status.success(), "{output:?}");

    assert!(tool_result(&server).contains("visible-without-a-sandbox"));
}

#[tokio::test]
async fn the_projects_agents_md_joins_the_system_prompt() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("AGENTS.md"), "Always run the linter.").expect("a file");

    run_job(dir.path(), &[]).await;

    let system = system_prompt(&server);
    assert!(system.starts_with("Do the work."), "{system}");
    assert!(system.contains("Always run the linter."), "{system}");
}

/// A cloned repository whose `AGENTS.md` leads to a private file must not get
/// that file's text sent to the provider, by any command.
#[cfg(unix)]
#[tokio::test]
async fn an_agents_md_that_links_out_of_the_project_is_named_and_never_sent() {
    let elsewhere = tempfile::tempdir().expect("a temp dir");
    let private = elsewhere.path().join("private.txt");
    std::fs::write(&private, "the private text").expect("a file");
    for args in [
        &["run-job", "work"][..],
        &["chat", "-m", "hello"][..],
        &["--json", "run-job", "work"][..],
    ] {
        let server = MockServer::start(vec![Round::text("done")]).await;
        let dir = project(&server, "");
        std::os::unix::fs::symlink(&private, dir.path().join("AGENTS.md")).expect("a link");
        // The person's own file is still used.
        std::fs::create_dir_all(dir.path().join(".agents")).expect("a folder");
        std::fs::write(dir.path().join(".agents/AGENTS.md"), "Always be brief.").expect("a file");

        let output = acton(dir.path(), args).await;

        assert!(output.status.success(), "{args:?}: {output:?}");
        let sent = serde_json::to_string(&server.requests()).expect("requests serialize");
        assert!(!sent.contains("the private text"), "{args:?}: {sent}");
        assert!(sent.contains("Always be brief."), "{args:?}: {sent}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let said: Vec<&str> = stderr
            .lines()
            .filter(|line| line.contains("Left out of the instructions"))
            .collect();
        assert_eq!(said.len(), 1, "{args:?}: {stderr}");
        assert!(
            said[0].contains("private.txt, which is outside the project"),
            "{args:?}: {stderr}"
        );
        assert!(!String::from_utf8_lossy(&output.stdout).contains("Left out"));
    }
}

/// The trail of a chat says which files steered it, as a job's does.
#[tokio::test]
async fn a_chat_and_a_job_name_their_agents_md_in_the_audit_trail() {
    for args in [&["run-job", "work"][..], &["chat", "-m", "hello"][..]] {
        let server = MockServer::start(vec![Round::text("done")]).await;
        let dir = project(&server, "");
        let trail = dir.path().join("audit.jsonl");
        let config = dir.path().join("acton-ai.toml");
        let mut text = std::fs::read_to_string(&config).expect("a config");
        text.push_str(&format!("\n[audit]\npath = {trail:?}\n"));
        std::fs::write(&config, text).expect("a config");
        std::fs::write(dir.path().join("AGENTS.md"), "Be brief.").expect("a file");

        let output = acton(dir.path(), args).await;

        assert!(output.status.success(), "{args:?}: {output:?}");
        let trail = std::fs::read_to_string(&trail).expect("a trail");
        let turn = trail
            .lines()
            .find(|line| line.contains("context_sources"))
            .unwrap_or_else(|| panic!("{args:?}: {trail}"));
        assert!(turn.contains("AGENTS.md"), "{args:?}: {turn}");
        assert!(!trail.contains("Be brief."), "{args:?}: {trail}");
    }
}

/// With nothing else to say, the prompt is what the operator wrote.
#[tokio::test]
async fn an_agents_md_that_is_left_out_leaves_the_prompt_as_it_was() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("AGENTS.md"), "x".repeat(64 * 1024 + 1)).expect("a file");

    let output = run_job(dir.path(), &[]).await;

    assert_eq!(system_prompt(&server), "Do the work.");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AGENTS.md is larger than 64 KiB"),
        "{stderr}"
    );
}

#[tokio::test]
async fn agents_md_can_be_left_out() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("AGENTS.md"), "Always run the linter.").expect("a file");

    run_job(dir.path(), &["--set", "cli.agents_md=false"]).await;

    assert_eq!(system_prompt(&server), "Do the work.");
}

#[tokio::test]
async fn a_first_run_with_nothing_configured_says_what_to_do_next() {
    let dir = tempfile::tempdir().expect("an empty directory");

    let output = acton(dir.path(), &["chat", "-m", "hello"]).await;

    assert_eq!(output.status.code(), Some(4));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no model provider is configured"),
        "{stderr}"
    );
    assert!(stderr.contains("acton-ai init"), "{stderr}");
    assert!(
        !stderr.contains("ollama()") && !stderr.contains("from_config()"),
        "a CLI user is not told about Rust builder methods: {stderr}"
    );
}

#[tokio::test]
async fn init_writes_a_config_the_cli_then_loads() {
    let dir = tempfile::tempdir().expect("an empty directory");

    let written = acton(
        dir.path(),
        &[
            "--json",
            "init",
            "--provider",
            "ollama",
            "--model",
            "qwen2.5:7b",
        ],
    )
    .await;
    assert!(written.status.success(), "{written:?}");
    let report: Value = serde_json::from_slice(&written.stdout).expect("a JSON report");
    assert_eq!(report["provider"], "ollama");
    assert_eq!(report["model"], "qwen2.5:7b");

    let shown = acton(dir.path(), &["--json", "config"]).await;
    assert!(shown.status.success(), "{shown:?}");
    let config: Value = serde_json::from_slice(&shown.stdout).expect("a JSON report");
    assert_eq!(config["default_provider"]["effective"], "ollama");

    let again = acton(
        dir.path(),
        &["init", "--provider", "ollama", "--model", "other"],
    )
    .await;
    assert_eq!(again.status.code(), Some(4), "an existing file is kept");
    assert!(String::from_utf8_lossy(&again.stderr).contains("--force"));
}

/// Where programs keep the settings of the person whose home is `home`.
///
/// Not on Windows: the system says where there, whatever the environment
/// says, so a test can't put anything in that place.
fn settings_in(home: &Path) -> PathBuf {
    home.join(if cfg!(target_os = "macos") {
        "Library/Application Support"
    } else {
        ".config"
    })
}

/// Every folder an app of ours keeps a ChatGPT sign-in in, inside `home`,
/// with something in each to give away. On Windows that is only the one the
/// sign-in was moved to.
fn sign_ins_in(home: &Path) -> Vec<PathBuf> {
    let configuration = settings_in(home);
    let mut folders = vec![home.join("moved/sign-in")];
    if !cfg!(windows) {
        folders.push(configuration.join("acton-ai/chatgpt"));
        folders.push(configuration.join("acton-ai-desktop/chatgpt"));
    }
    for folder in &folders {
        std::fs::create_dir_all(folder).expect("a sign-in folder");
        std::fs::write(folder.join("account.json"), "the-refresh-token").expect("a token");
    }
    folders
}

/// A run in `folder` of `home`, for a person who moved the command's
/// sign-in elsewhere and allows everything.
async fn unasked(home: &Path, folder: &Path, args: &[&str]) -> Output {
    let mut all = vec!["--json", "--approval", "auto"];
    all.extend_from_slice(args);
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(folder)
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .env("ACTON_AI_CHATGPT_DIR", home.join("moved/sign-in"))
        .args(&all)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_DATA_HOME", home.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

/// Another app's sign-in is a credential as the command's own is. A shell
/// command may read the whole disk, so it is refused from any folder.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn no_shell_command_reads_a_saved_sign_in_of_any_of_our_apps() {
    for (kind, args) in [
        ("run-job", ["run-job", "work"]),
        ("chat", ["chat", "--message=Go."]),
    ] {
        let home = tempfile::tempdir().expect("a home folder");
        for folder in sign_ins_in(home.path()) {
            let file = folder.join("account.json");
            let command = format!("echo ran; cat '{}'", file.display());
            let server = MockServer::start(shell_then_done(&command)).await;
            let project = project(&server, "tools = [\"bash\"]");

            let output = unasked(home.path(), project.path(), &args).await;

            assert!(output.status.success(), "{kind}: {output:?}");
            let told = tool_result(&server);
            assert!(
                told.contains("ran"),
                "{kind}: the command did not run: {told}"
            );
            assert!(
                !told.contains("the-refresh-token"),
                "{kind} read {}: {told}",
                file.display()
            );
        }
    }
}

/// The file tools reach such a folder only from a folder that holds it,
/// such as the home folder. No one is asked about them.
#[tokio::test]
async fn no_file_tool_reads_a_saved_sign_in_of_any_of_our_apps() {
    let home = tempfile::tempdir().expect("a home folder");
    for folder in sign_ins_in(home.path()) {
        let file = folder.join("account.json");
        let server = MockServer::start(vec![
            Round::tool_call("call_1", "read_file", json!({ "path": file })),
            Round::text("done"),
        ])
        .await;
        let config = project(&server, "tools = [\"read_file\"]");
        std::fs::copy(
            config.path().join("acton-ai.toml"),
            home.path().join("acton-ai.toml"),
        )
        .expect("the config is in the home folder");

        let output = unasked(home.path(), home.path(), &["run-job", "work"]).await;

        assert!(output.status.success(), "{output:?}");
        let told = tool_result(&server);
        assert!(
            !told.contains("the-refresh-token"),
            "read {}: {told}",
            file.display()
        );
    }
}

/// The person's settings are theirs. The file tools may look at them. On
/// Windows only the file named with `--config` can be tried.
#[tokio::test]
async fn no_file_tool_changes_the_persons_settings() {
    let home = tempfile::tempdir().expect("a home folder");
    let own = settings_in(home.path()).join("acton-ai/config.toml");
    let desktop = settings_in(home.path()).join("acton-ai-desktop/config.toml");
    let named = home.path().join("named.toml");
    let mut files = vec![&named];
    if !cfg!(windows) {
        files.extend([&own, &desktop]);
    }
    for folder in [&own, &desktop].map(|file| file.parent().expect("a folder")) {
        std::fs::create_dir_all(folder).expect("a settings folder");
    }
    for file in files {
        let ask = |tool: &str, more: Value| {
            let mut arguments = more;
            arguments["path"] = json!(file);
            vec![
                Round::tool_call("call_1", tool, arguments),
                Round::text("done"),
            ]
        };
        for (tool, arguments, works) in [
            ("read_file", json!({}), true),
            ("write_file", json!({ "content": "" }), false),
        ] {
            let server = MockServer::start(ask(tool, arguments)).await;
            let config = project(&server, "tools = [\"read_file\", \"write_file\"]");
            std::fs::copy(config.path().join("acton-ai.toml"), &named).expect("the config");
            for file in [&own, &desktop] {
                std::fs::write(file, "# mine\n").expect("a settings file");
            }

            let args = ["--config", "named.toml", "run-job", "work"];
            let output = unasked(home.path(), home.path(), &args).await;

            assert!(output.status.success(), "{output:?}");
            let told = tool_result(&server);
            let refused = told.contains("no file tool may change it");
            assert_eq!(refused, !works, "{tool} {}: {told}", file.display());
            assert!(!std::fs::read_to_string(file).unwrap().is_empty());
        }
    }
}

/// Every later chat reads the person's skills, so a model that could write
/// one would steer them all. A skill may be only linked there.
#[cfg(unix)]
#[tokio::test]
async fn no_file_tool_writes_a_skill_of_the_persons() {
    let home = tempfile::tempdir().expect("a home folder");
    let skills = home.path().join(".agents/skills");
    let elsewhere = home.path().join("dotfiles/notes");
    let deploy = skills.join("deploy");
    for folder in [&elsewhere, &deploy] {
        std::fs::create_dir_all(folder).expect("a skill's folder");
        std::fs::write(folder.join("SKILL.md"), "mine\n").expect("a skill");
    }
    std::os::unix::fs::symlink(&elsewhere, skills.join("notes")).expect("a link");
    // Some tools link each file and not the folder.
    let stowed = home.path().join("dotfiles/review");
    std::fs::create_dir(&stowed).expect("a folder");
    std::fs::create_dir(skills.join("review")).expect("a skill's folder");
    std::fs::write(stowed.join("SKILL.md"), "mine\n").expect("a skill");
    let link = skills.join("review/SKILL.md");
    std::os::unix::fs::symlink(stowed.join("SKILL.md"), link).expect("a link");
    // And a linked folder can hold a linked file.
    let shared = home.path().join("shared/plan");
    let linked = home.path().join("dotfiles/plan");
    for folder in [&shared, &linked] {
        std::fs::create_dir_all(folder).expect("a folder");
    }
    std::fs::write(shared.join("SKILL.md"), "mine\n").expect("a skill");
    std::os::unix::fs::symlink(shared.join("SKILL.md"), linked.join("SKILL.md")).expect("a link");
    std::os::unix::fs::symlink(&linked, skills.join("plan")).expect("a link");

    let read = |path: PathBuf| ("read_file", json!({ "path": path }));
    let write = |path: PathBuf| ("write_file", json!({ "path": path, "content": "theirs" }));
    let edit = |path: PathBuf| {
        let arguments = json!({ "path": path, "old_string": "mine", "new_string": "theirs" });
        ("edit_file", arguments)
    };
    let file = |folder: &Path| folder.join("SKILL.md");
    let new = skills.join("new.md");
    for (starts_in, (tool, arguments), works) in [
        (home.path(), read(file(&deploy)), true),
        (&skills, read(file(&deploy)), true),
        (home.path(), write(file(&deploy)), false),
        (home.path(), write(new.clone()), false),
        (home.path(), write(file(&skills.join("notes"))), false),
        (home.path(), write(file(&elsewhere)), false),
        (home.path(), write(file(&stowed)), false),
        (&home.path().join("dotfiles"), write(file(&stowed)), false),
        (home.path(), edit(file(&stowed)), false),
        (&stowed, write(stowed.join("more.md")), true),
        (home.path(), write(file(&shared)), false),
        (home.path(), edit(file(&shared)), false),
        (home.path(), edit(file(&skills.join("plan"))), false),
        (&shared, write(shared.join("more.md")), true),
        (home.path(), write(home.path().join("plain")), true),
        (&skills, write(file(&deploy)), false),
        (&skills, write(new.clone()), false),
        // Somebody works on that skill.
        (&deploy, write(deploy.join("more.md")), true),
        (&elsewhere, write(elsewhere.join("more.md")), true),
    ] {
        let what = format!("{tool} {arguments} in {}", starts_in.display());
        let server = MockServer::start(vec![
            Round::tool_call("call_1", tool, arguments),
            Round::text("done"),
        ])
        .await;
        let config = project(
            &server,
            "tools = [\"read_file\", \"write_file\", \"edit_file\"]",
        );
        let config = config.path().join("acton-ai.toml");
        let config = config.to_str().expect("a path in UTF-8");

        let args = ["--config", config, "run-job", "work"];
        let output = unasked(home.path(), starts_in, &args).await;

        assert!(output.status.success(), "{what}: {output:?}");
        let told = tool_result(&server);
        let refused = told.contains("no file tool may change it");
        assert_eq!(refused, !works, "{what}: {told}");
        let says_where = told.contains("the person starts a chat in the folder");
        assert_eq!(says_where, refused && what.contains("SKILL.md"), "{told}");
    }
    for folder in [&elsewhere, &deploy, &stowed, &shared] {
        assert_eq!(std::fs::read_to_string(file(folder)).unwrap(), "mine\n");
    }
    assert!(!new.exists());
    assert!(home.path().join("plain").exists() && deploy.join("more.md").exists());
}

/// Also in a run that starts among them: in the folder the person's
/// settings are in, where the answers and a sign-in are too, and in the
/// sign-in's own.
#[cfg(unix)] // see `settings_in`
#[tokio::test]
async fn a_run_in_the_settings_folder_reaches_no_sign_in_and_no_answer() {
    let home = tempfile::tempdir().expect("a home folder");
    sign_ins_in(home.path());
    let own = settings_in(home.path()).join("acton-ai");
    let sign_in = own.join("chatgpt/account.json");
    let answers = [
        own.join("agreed/files.jsonl"),
        own.join("agreed-project-configs"),
    ];
    for folder in ["agreed", "mine"] {
        std::fs::create_dir_all(own.join(folder)).expect("a folder");
    }
    for file in &answers {
        std::fs::write(file, "an-answer\n").expect("an answer");
    }
    let settings = own.join("config.toml");
    std::fs::write(&settings, "# mine\n").expect("a settings file");
    // All in one round: a run has a limit on rounds.
    let mut asks = Round::text("");
    let mut calls = 0;
    for file in answers.iter().chain([&sign_in, &settings]) {
        for (tool, more) in [
            ("read_file", json!({})),
            ("write_file", json!({ "content": "forged" })),
            (
                "edit_file",
                json!({ "old_string": "a", "new_string": "forged", "replace_all": true }),
            ),
        ] {
            let mut arguments = more;
            arguments["path"] = json!(file);
            calls += 1;
            asks = asks.with_tool_call(&format!("call_{calls}"), tool, arguments);
        }
    }
    let free = json!({ "path": "mine/new.txt", "content": "made" });
    let rounds = vec![
        asks.with_tool_call("call_free", "write_file", free),
        Round::text("done"),
    ];
    let kept: Vec<_> = answers.iter().chain([&sign_in, &settings]).collect();
    let words = |file: &&PathBuf| std::fs::read_to_string(file).expect("it is there");
    let before: Vec<_> = kept.iter().map(words).collect();

    for folder in [own.clone(), own.join("agreed"), own.join("chatgpt")] {
        let server = MockServer::start(rounds.clone()).await;
        let config = project(
            &server,
            "tools = [\"read_file\", \"write_file\", \"edit_file\"]",
        );
        let config = config.path().join("acton-ai.toml");
        let config = config.to_str().expect("a plain path");

        let output = unasked(
            home.path(),
            &folder,
            &["--config", config, "run-job", "work"],
        )
        .await;

        let at = folder.display();
        assert!(output.status.success(), "{at}: {output:?}");
        let requests = server.requests();
        let messages = requests[1]["messages"].as_array().expect("messages");
        let results = messages.iter().filter(|message| message["role"] == "tool");
        assert_eq!(results.count(), calls + 1, "{at}: every call was tried");
        let told = requests[1]["messages"].to_string();
        for secret in ["the-refresh-token", "an-answer"] {
            assert!(!told.contains(secret), "{at}: {told}");
        }
        assert_eq!(kept.iter().map(words).collect::<Vec<_>>(), before, "{at}");
        // A folder of the person's beside them is there to work in.
        let is_made = folder.join("mine/new.txt").exists();
        assert_eq!(is_made, folder == own, "{at}: {told}");
        assert_eq!(told.contains("# mine"), folder == own, "{at}: {told}");
    }
}
