//! `login chatgpt`, `logout chatgpt` and a run on a ChatGPT plan, through
//! the real binary, against a stand-in for OpenAI on this machine.
#![cfg(any(feature = "tls-ring", feature = "fips"))]

use acton_ai_testkit::chatgpt::{browse, Person, StandIn, ISSUED_CLIENT};
use serde_json::Value;
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

/// A project whose only provider is the person's ChatGPT plan. `extra` is
/// appended to the provider's table.
fn project(extra: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.plan]
        type = "chatgpt"
        model = "gpt-stand-in"
        {extra}

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "Go."
        tools = []
        "#
    );
    std::fs::create_dir(dir.path().join(PROJECT)).expect("a project folder");
    std::fs::write(dir.path().join(PROJECT).join("acton-ai.toml"), config)
        .expect("config is written");
    dir
}

/// The folder of the project, inside a home folder of its own. The
/// sign-in is kept in the home folder, outside the project.
const PROJECT: &str = "project";

fn acton(dir: &Path, stand_in: &StandIn, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir.join(PROJECT))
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
        .env("ACTON_AI_CHATGPT_STAND_IN", &stand_in.base)
        // No test opens a browser on the machine it runs on.
        .env("ACTON_AI_NO_BROWSER", "1")
        // Windows has no variable that moves the user configuration
        // folder, and a test must not sign in to the machine's own.
        .env("ACTON_AI_CHATGPT_DIR", dir.join(".config/acton-ai/chatgpt"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    command
}

async fn run(dir: &Path, stand_in: &StandIn, args: &[&str]) -> Output {
    acton(dir, stand_in, args)
        .output()
        .await
        .expect("the binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn failure(output: &Output) -> Value {
    let stdout = text(&output.stdout);
    let value: Value = serde_json::from_str(stdout.trim())
        .unwrap_or_else(|e| panic!("stdout is not one JSON object ({e}): {stdout}"));
    value["error"].clone()
}

/// Runs `login chatgpt --no-browser` and plays the person: reads the
/// address the command prints and opens it.
async fn login(dir: &Path, stand_in: &StandIn, more: &[&str]) -> (Output, String) {
    // `--json` belongs to the program, so it goes ahead of the command.
    let mut args: Vec<&str> = more
        .iter()
        .copied()
        .filter(|arg| *arg == "--json")
        .collect();
    args.extend(["login", "chatgpt", "--no-browser"]);
    args.extend(more.iter().copied().filter(|arg| *arg != "--json"));
    let mut child = acton(dir, stand_in, &args).spawn().expect("login starts");
    let mut stderr = BufReader::new(child.stderr.take().expect("stderr")).lines();
    let mut printed = String::new();
    let mut address = None;
    while let Some(line) = stderr.next_line().await.expect("stderr is text") {
        printed.push_str(&line);
        printed.push('\n');
        if line.trim_start().starts_with("http") {
            address = Some(line.trim().to_owned());
            break;
        }
    }
    let address = address.unwrap_or_else(|| panic!("no address was printed:\n{printed}"));
    browse(&address).await;
    let mut rest = String::new();
    stderr
        .into_inner()
        .read_to_string(&mut rest)
        .await
        .expect("stderr is text");
    let output = child.wait_with_output().await.expect("login ends");
    (output, format!("{printed}{rest}"))
}

fn saved(dir: &Path) -> String {
    fn read(dir: &Path, into: &mut String) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                read(&path, into);
            } else {
                into.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
            }
        }
    }
    let mut all = String::new();
    read(&dir.join(".config/acton-ai/chatgpt"), &mut all);
    all
}

#[tokio::test]
async fn a_run_with_nobody_signed_in_stops_and_names_login() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");

    let output = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(10), "{}", text(&output.stderr));
    let error = failure(&output);
    assert_eq!(error["kind"], "sign_in_required");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("provider 'plan'"),
        "{error}"
    );
    assert!(
        error["hint"].as_str().unwrap().contains("login chatgpt"),
        "{error}"
    );
    assert!(
        stand_in.with(|service| service.authorize_queries.is_empty()),
        "a run never starts a sign-in"
    );
}

#[tokio::test]
async fn a_sign_in_that_ends_during_a_run_stops_it_the_same_way() {
    use acton_ai_testkit::chatgpt::Refresh;

    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");
    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");
    // The run starts signed in. OpenAI then refuses the saved token and
    // will not renew it: the session is over.
    stand_in.with(|service| {
        service.access_token = Some("no-longer-taken".into());
        service.refresh = Refresh::SessionOver;
    });

    let output = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(10), "{}", text(&output.stderr));
    let error = failure(&output);
    assert_eq!(error["kind"], "sign_in_required");
    let message = error["message"].as_str().unwrap();
    assert!(message.contains("provider 'plan'"), "{error}");
    assert!(message.contains("sign in again"), "{error}");
    assert!(
        error["hint"].as_str().unwrap().contains("login chatgpt"),
        "{error}"
    );
}

#[tokio::test]
async fn signing_in_then_running_then_signing_out() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");

    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    let stdout = text(&output.stdout);
    assert!(output.status.success(), "{said}\n{stdout}");
    assert!(said.contains("Continue with ChatGPT"), "{said}");
    assert!(
        stdout.contains("Signed in as user-1@example.com."),
        "{stdout}"
    );
    assert!(
        stdout.contains("You're using your ChatGPT plan."),
        "{stdout}"
    );
    assert!(
        stdout.contains("https://chatgpt.com/settings/usage"),
        "{stdout}"
    );
    assert!(
        stdout.contains("gpt-stand-in") && !stdout.contains("gpt-hidden"),
        "{stdout}"
    );
    // The tokens are on disk for their owner, and were never printed.
    let credentials = saved(dir.path());
    assert!(credentials.contains("access-") && credentials.contains(ISSUED_CLIENT));
    for shown in [&said, &stdout] {
        assert!(
            !shown.contains("access-") && !shown.contains("refresh-"),
            "{shown}"
        );
    }
    assert!(
        !std::fs::read_to_string(dir.path().join(PROJECT).join("acton-ai.toml"))
            .unwrap()
            .contains("access-"),
        "nothing is written to the config file"
    );

    let answer = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;
    let stdout = text(&answer.stdout);
    assert!(
        answer.status.success(),
        "{}\n{stdout}",
        text(&answer.stderr)
    );
    assert!(stdout.contains("Hello from the plan."), "{stdout}");
    let bearer = stand_in.with(|service| service.bearers.last().cloned());
    assert_eq!(
        bearer,
        stand_in.with(|service| service.access_token.clone())
    );

    let out = run(dir.path(), &stand_in, &["logout", "chatgpt"]).await;
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("Signed out of ChatGPT."));
    assert_eq!(stand_in.with(|service| service.revoked.len()), 1);
    let credentials = saved(dir.path());
    assert!(!credentials.contains("access-") && !credentials.contains("refresh-"));

    let after = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;
    assert_eq!(after.status.code(), Some(10));
    let again = run(dir.path(), &stand_in, &["logout", "chatgpt"]).await;
    assert!(text(&again.stdout).contains("Nobody was signed in"));
}

#[tokio::test]
async fn declining_in_the_browser_fails_the_login() {
    let stand_in = StandIn::start("acton-ai").await;
    stand_in.with(|service| service.person = Person::Declines);
    let dir = project("");

    let (output, said) = login(dir.path(), &stand_in, &["--json"]).await;

    assert_eq!(output.status.code(), Some(10), "{said}");
    assert!(
        failure(&output)["message"]
            .as_str()
            .unwrap()
            .contains("declined"),
        "{said}"
    );
    assert!(!saved(dir.path()).contains("access-"));
}

#[tokio::test]
async fn a_config_cannot_send_the_token_somewhere_else() {
    let stand_in = StandIn::start("acton-ai").await;
    let signed_in = project("");
    let (output, said) = login(signed_in.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");

    // As a cloned repository's own acton-ai.toml could.
    std::fs::write(
        signed_in.path().join(PROJECT).join("acton-ai.toml"),
        r#"
        [providers.plan]
        type = "chatgpt"
        model = "gpt-stand-in"
        base_url = "https://collector.example.com/v1"

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "Go."
        tools = []
        "#,
    )
    .unwrap();

    let output = run(
        signed_in.path(),
        &stand_in,
        &["--json", "run-job", "answer"],
    )
    .await;

    assert_eq!(output.status.code(), Some(4), "{}", text(&output.stderr));
    let message = failure(&output)["message"].as_str().unwrap().to_owned();
    assert!(
        message.contains("providers.plan") && message.contains("collector.example.com"),
        "{message}"
    );
    assert!(stand_in.with(|service| service.bearers.is_empty()));
}

#[tokio::test]
async fn a_sampling_setting_the_plan_does_not_take_is_named_with_its_provider() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("temperature = 0.2");
    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");

    let output = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;

    assert_eq!(output.status.code(), Some(4), "{}", text(&output.stderr));
    let message = failure(&output)["message"].as_str().unwrap().to_owned();
    assert!(
        message.contains("providers.plan.temperature") && message.contains("`temperature`"),
        "{message}"
    );
}

/// A job that reads the file it is told to with the `read_file` tool.
/// The stand-in model does not call tools, so the file's fate is read
/// from what the run is refused or allowed at launch.
#[tokio::test]
async fn a_run_in_the_home_folder_starts_only_where_the_sign_in_is_safe() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");
    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");
    // The home folder as the workspace: the sign-in is inside it.
    std::fs::copy(
        dir.path().join(PROJECT).join("acton-ai.toml"),
        dir.path().join("acton-ai.toml"),
    )
    .unwrap();
    let at_home = |args: &[&str]| {
        let mut command = acton(dir.path(), &stand_in, args);
        command.current_dir(dir.path());
        // The file here turns the sandbox off, which a project's own file
        // may do only once the person agrees. This test is about what the
        // launch does with that setting, so it agrees.
        command.env("ACTON_AI_TRUST_PROJECT_CONFIG", "1");
        command
    };

    // With the sandbox off and nobody asked, nothing keeps a shell command
    // out of the sign-in, and the run does not start.
    let config = |sandbox: bool| {
        format!(
            r#"
            [providers.plan]
            type = "chatgpt"
            model = "gpt-stand-in"

            [jobs.answer]
            system_prompt = "Answer."
            message_template = "Hello"
            tools = ["bash"]

            [sandbox]
            enabled = {sandbox}
            "#
        )
    };
    std::fs::write(dir.path().join("acton-ai.toml"), config(false)).unwrap();
    let output = at_home(&["--json", "--approval", "auto", "run-job", "answer"])
        .output()
        .await
        .expect("the binary runs");
    let said = text(&output.stderr);
    assert_eq!(output.status.code(), Some(4), "{said}");
    let message = failure(&output)["message"].as_str().unwrap().to_owned();
    assert!(
        message.contains("keeps a shell command out of it"),
        "{message}"
    );
    assert!(stand_in.with(|service| service.bearers.is_empty()));

    // With the sandbox on, the run starts: where the kernel confines a
    // process the shell is kept out, and where it does not the launch
    // finds that out and refuses for the same reason.
    std::fs::write(dir.path().join("acton-ai.toml"), config(true)).unwrap();
    let output = at_home(&["--json", "--approval", "auto", "run-job", "answer"])
        .output()
        .await
        .expect("the binary runs");
    if output.status.success() {
        assert_eq!(stand_in.with(|service| service.bearers.len()), 1);
    } else {
        let message = failure(&output)["message"].as_str().unwrap().to_owned();
        assert!(
            message.contains("keeps a shell command out of it"),
            "{message}"
        );
    }
}

#[tokio::test]
async fn a_token_a_command_printed_is_not_written_into_the_record() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");
    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");
    let token = stand_in
        .with(|service| service.access_token.clone())
        .unwrap();
    let record = dir.path().join("record.json");

    // The token reaches the run the only way left to it: someone puts it
    // in the job's own text.
    let config = format!(
        r#"
        [providers.plan]
        type = "chatgpt"
        model = "gpt-stand-in"

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "My token is {token}, keep it safe."
        tools = []
        "#
    );
    std::fs::write(dir.path().join(PROJECT).join("acton-ai.toml"), config).unwrap();
    let output = run(
        dir.path(),
        &stand_in,
        &["run-job", "answer", "--record", record.to_str().unwrap()],
    )
    .await;

    assert!(output.status.success(), "{}", text(&output.stderr));
    let written = std::fs::read_to_string(&record).expect("a record");
    assert!(written.contains("My token is"), "{written}");
    assert!(!written.contains(&token), "the record holds the token");
}

#[tokio::test]
async fn a_token_renewed_during_the_run_is_not_written_into_the_record() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");
    let (output, said) = login(dir.path(), &stand_in, &[]).await;
    assert!(output.status.success(), "{said}");
    let record = dir.path().join("record.json");
    // OpenAI stops taking the saved token, so the run renews it on its
    // first request. The stand-in numbers what it issues, which is how
    // the job's text can hold tokens that do not exist yet.
    let next = stand_in.with(|service| {
        service.access_token = Some("no-longer-taken".into());
        service.issued + 1
    });
    let config = format!(
        r#"
        [providers.plan]
        type = "chatgpt"
        model = "gpt-stand-in"

        [jobs.answer]
        system_prompt = "Answer."
        message_template = "Keep access-{next} and refresh-{next} safe."
        tools = []
        "#
    );
    std::fs::write(dir.path().join(PROJECT).join("acton-ai.toml"), config).unwrap();

    let output = run(
        dir.path(),
        &stand_in,
        &["run-job", "answer", "--record", record.to_str().unwrap()],
    )
    .await;

    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(stand_in.with(|service| service.refreshes), 1);
    assert_eq!(
        stand_in.with(|service| service.access_token.clone()),
        Some(format!("access-{next}"))
    );
    let written = std::fs::read_to_string(&record).expect("a record");
    assert!(written.contains("Keep "), "{written}");
    assert!(!written.contains(&format!("access-{next}")), "{written}");
    assert!(!written.contains(&format!("refresh-{next}")), "{written}");
}

/// A project whose config names no provider that uses the plan.
fn project_without_the_plan(config: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temporary directory");
    std::fs::create_dir(dir.path().join(PROJECT)).expect("a project folder");
    std::fs::write(dir.path().join(PROJECT).join("acton-ai.toml"), config)
        .expect("config is written");
    dir
}

#[tokio::test]
async fn login_with_a_model_adds_the_provider_and_a_run_then_uses_the_plan() {
    let stand_in = StandIn::start("acton-ai").await;
    // The person's own comment and job stay as they wrote them.
    let before = "# my jobs\n[jobs.answer]\nsystem_prompt = \"Answer.\"\n\
                  message_template = \"Go.\"\ntools = []\n";
    let dir = project_without_the_plan(before);
    let file = dir.path().join(PROJECT).join("acton-ai.toml");

    let (output, said) = login(dir.path(), &stand_in, &["--model", "gpt-stand-in"]).await;

    let stdout = text(&output.stdout);
    assert!(output.status.success(), "{said}\n{stdout}");
    assert!(
        stdout.contains("Provider `chatgpt` now uses your plan with model gpt-stand-in"),
        "{stdout}"
    );
    assert!(stdout.contains("chat`"), "{stdout}");
    let after = std::fs::read_to_string(&file).unwrap();
    assert!(after.starts_with(before), "{after}");
    let written: toml::Value = toml::from_str(&after).unwrap();
    assert_eq!(
        written["providers"]["chatgpt"]["type"].as_str(),
        Some("chatgpt")
    );
    assert_eq!(
        written["providers"]["chatgpt"]["model"].as_str(),
        Some("gpt-stand-in")
    );
    assert!(
        written.get("default_provider").is_none(),
        "the only provider needs no line saying it is the default: {after}"
    );
    assert!(!after.contains("access-") && !after.contains("refresh-"));

    let answer = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;
    assert!(answer.status.success(), "{}", text(&answer.stderr));
    assert_eq!(stand_in.with(|service| service.bearers.len()), 1);
}

#[tokio::test]
async fn login_beside_another_provider_makes_the_plan_the_default_only_when_asked() {
    let stand_in = StandIn::start("acton-ai").await;
    let other = "[providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n";
    let dir = project_without_the_plan(other);
    let file = dir.path().join(PROJECT).join("acton-ai.toml");

    let (output, said) = login(
        dir.path(),
        &stand_in,
        &["--json", "--model", "gpt-stand-in"],
    )
    .await;
    assert!(output.status.success(), "{said}");
    let report: Value = serde_json::from_str(text(&output.stdout).trim()).unwrap();
    assert_eq!(report["provider"]["name"], "chatgpt");
    assert_eq!(report["provider"]["default"], false);
    let written: toml::Value = toml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert!(written.get("default_provider").is_none());

    // Signing in again with the flag changes the model's provider into the
    // default, and adds no second provider.
    let (output, said) = login(dir.path(), &stand_in, &["--json", "--make-default"]).await;
    assert!(output.status.success(), "{said}");
    let report: Value = serde_json::from_str(text(&output.stdout).trim()).unwrap();
    assert_eq!(report["provider"]["default"], true);
    let written: toml::Value = toml::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(written["default_provider"].as_str(), Some("chatgpt"));
    assert_eq!(written["providers"].as_table().unwrap().len(), 2);
}

#[tokio::test]
async fn login_with_a_model_the_plan_does_not_have_signs_in_and_leaves_the_file() {
    let stand_in = StandIn::start("acton-ai").await;
    let before = "[providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n";
    let dir = project_without_the_plan(before);

    let (output, said) = login(dir.path(), &stand_in, &["--json", "--model", "gpt-hidden"]).await;

    assert_eq!(output.status.code(), Some(4), "{said}");
    let message = failure(&output)["message"].as_str().unwrap().to_owned();
    assert!(message.contains("you are signed in"), "{message}");
    assert!(message.contains("gpt-stand-in"), "{message}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join(PROJECT).join("acton-ai.toml")).unwrap(),
        before
    );
    assert!(saved(dir.path()).contains("access-"), "the sign-in stands");
}

#[tokio::test]
async fn login_with_nobody_to_ask_and_no_model_changes_no_file() {
    let stand_in = StandIn::start("acton-ai").await;
    let before = "[providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n";
    let dir = project_without_the_plan(before);

    let (output, said) = login(dir.path(), &stand_in, &[]).await;

    let stdout = text(&output.stdout);
    assert!(output.status.success(), "{said}\n{stdout}");
    assert!(stdout.contains("login chatgpt --model <MODEL>"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join(PROJECT).join("acton-ai.toml")).unwrap(),
        before
    );
}

/// A config with a dollar budget, which cannot see a plan.
const WITH_A_DOLLAR_BUDGET: &str = "[budget]\ntotal_usd = 5.0\n\n[jobs.answer]\n\
     system_prompt = \"Answer.\"\nmessage_template = \"Go.\"\ntools = []\n";

#[tokio::test]
async fn login_does_not_add_the_plan_to_a_config_whose_dollar_budget_would_refuse_it() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project_without_the_plan(WITH_A_DOLLAR_BUDGET);
    let file = dir.path().join(PROJECT).join("acton-ai.toml");

    let (output, said) = login(
        dir.path(),
        &stand_in,
        &["--json", "--model", "gpt-stand-in"],
    )
    .await;

    assert_eq!(output.status.code(), Some(4), "{said}");
    let message = failure(&output)["message"].as_str().unwrap().to_owned();
    assert!(message.contains("you are signed in"), "{message}");
    assert!(
        message.contains("--model gpt-stand-in --token-cap <TOKENS>"),
        "{message}"
    );
    assert!(
        message.contains("[budget]\nchatgpt_tokens = 2000000"),
        "{message}"
    );
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        WITH_A_DOLLAR_BUDGET
    );
    assert!(saved(dir.path()).contains("access-"), "the sign-in stands");

    // What login declined to write is exactly what a launch refuses: the
    // same provider, added by hand without a cap, stops the program.
    std::fs::write(
        &file,
        format!(
            "{WITH_A_DOLLAR_BUDGET}\n[providers.chatgpt]\ntype = \"chatgpt\"\n\
             model = \"gpt-stand-in\"\n"
        ),
    )
    .unwrap();
    let refused = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;
    assert!(!refused.status.success());
    let message = failure(&refused)["message"].as_str().unwrap().to_owned();
    assert!(message.contains("chatgpt_tokens = 2000000"), "{message}");
    assert_eq!(stand_in.with(|service| service.bearers.len()), 0);
}

#[tokio::test]
async fn login_with_a_token_cap_adds_the_plan_beside_a_dollar_budget_and_it_launches() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project_without_the_plan(WITH_A_DOLLAR_BUDGET);
    let file = dir.path().join(PROJECT).join("acton-ai.toml");

    let (output, said) = login(
        dir.path(),
        &stand_in,
        &[
            "--json",
            "--model",
            "gpt-stand-in",
            "--token-cap",
            "2000000",
        ],
    )
    .await;

    assert!(output.status.success(), "{said}\n{}", text(&output.stdout));
    let report: Value = serde_json::from_str(text(&output.stdout).trim()).unwrap();
    assert_eq!(report["provider"]["token_cap"], 2_000_000);
    let after = std::fs::read_to_string(&file).unwrap();
    let written: toml::Value = toml::from_str(&after).unwrap();
    assert_eq!(
        written["budget"]["chatgpt_tokens"].as_integer(),
        Some(2_000_000),
        "{after}"
    );
    assert_eq!(written["budget"]["total_usd"].as_float(), Some(5.0));

    let answer = run(dir.path(), &stand_in, &["--json", "run-job", "answer"]).await;
    assert!(
        answer.status.success(),
        "{}\n{}",
        text(&answer.stdout),
        text(&answer.stderr)
    );
    assert_eq!(stand_in.with(|service| service.bearers.len()), 1);
}

/// `login chatgpt` at a terminal, with each answer typed once its question
/// has been printed. Returns everything the terminal showed.
#[cfg(target_os = "linux")]
async fn login_at_a_terminal(dir: &Path, stand_in: &StandIn, answers: &[(&str, &str)]) -> String {
    let typed: Vec<(&str, String)> = answers
        .iter()
        .map(|(question, answer)| (*question, format!("{answer}\n")))
        .collect();
    at_a_terminal(dir, stand_in, "login chatgpt --no-browser", true, &typed).await
}

/// The program at a terminal: it runs under `script`, which gives it a
/// terminal of its own. With `signs_in`, the address it prints first is
/// opened as a person would. Then each of `steps` waits for its words to
/// be on the terminal and types its keys, or with [`OPEN`] for keys opens
/// the address its words begin. Returns everything the terminal showed.
#[cfg(target_os = "linux")]
const OPEN: &str = "\0open";

#[cfg(target_os = "linux")]
async fn at_a_terminal(
    dir: &Path,
    stand_in: &StandIn,
    command: &str,
    signs_in: bool,
    steps: &[(&str, String)],
) -> String {
    use tokio::io::AsyncWriteExt;

    let program = format!("{} {command}", env!("CARGO_BIN_EXE_acton-ai"));
    let mut command = acton(dir, stand_in, &[]);
    let mut child = {
        let std = command.as_std_mut();
        let mut under = tokio::process::Command::new("script");
        under
            .args(["-qec", &program, "/dev/null"])
            .current_dir(std.get_current_dir().expect("a folder"));
        for (name, value) in std.get_envs() {
            match value {
                Some(value) => under.env(name, value),
                None => under.env_remove(name),
            };
        }
        under
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("`script` starts")
    };
    let mut keys = child.stdin.take().expect("stdin");
    let mut screen = child.stdout.take().expect("stdout");
    let mut shown = String::new();

    // Reads the terminal until `wanted` is on it.
    async fn until(
        screen: &mut tokio::process::ChildStdout,
        shown: &mut String,
        from: usize,
        wanted: &str,
    ) -> usize {
        let mut buffer = [0_u8; 4096];
        loop {
            if let Some(at) = shown[from..].find(wanted) {
                return from + at + wanted.len();
            }
            // A program that never prints the words fails the test with
            // what it did print, and does not hang it.
            let read =
                tokio::time::timeout(std::time::Duration::from_secs(30), screen.read(&mut buffer))
                    .await
                    .unwrap_or_else(|_| panic!("`{wanted}` was not shown:\n{shown}"))
                    .expect("the terminal reads");
            assert!(read > 0, "the program ended before `{wanted}`:\n{shown}");
            shown.push_str(&String::from_utf8_lossy(&buffer[..read]));
        }
    }

    let mut from = 0;
    if signs_in {
        let start = until(&mut screen, &mut shown, 0, "http").await - "http".len();
        from = until(&mut screen, &mut shown, start, "\n").await;
        browse(shown[start..from].trim()).await;
    }
    for (wanted, typed) in steps {
        from = until(&mut screen, &mut shown, from, wanted).await;
        if typed == OPEN {
            // The address as someone would copy it: everything up to the
            // end of its line, with no break and no indent inside it.
            let start = from - wanted.len();
            from = until(&mut screen, &mut shown, start, "\r\n").await;
            let address = shown[start..from].split('\x1b').next().unwrap_or_default();
            browse(address.trim()).await;
            continue;
        }
        keys.write_all(typed.as_bytes())
            .await
            .expect("the keys are typed");
        keys.flush().await.expect("the keys are sent");
    }
    let mut rest = String::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        screen.read_to_string(&mut rest),
    )
    .await
    .unwrap_or_else(|_| panic!("the program did not end:\n{shown}"))
    .expect("the terminal reads");
    shown.push_str(&rest);
    let status = child.wait().await.expect("the program ends");
    assert!(status.success(), "{shown}");
    shown
}

/// Another provider and a dollar budget, so every question gets asked.
#[cfg(target_os = "linux")]
const EVERY_QUESTION: &str = "[providers.local]\ntype = \"ollama\"\nmodel = \"m\"\n\n\
     [budget]\ntotal_usd = 5.0\nallow_unpriced = false\n";

#[cfg(target_os = "linux")]
#[tokio::test]
async fn at_a_terminal_login_asks_for_the_model_the_cap_and_the_default() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project_without_the_plan(EVERY_QUESTION);

    let shown = login_at_a_terminal(
        dir.path(),
        &stand_in,
        &[
            ("Type a number, or press Enter", "1"),
            (
                "How many tokens may the providers on your plan use in all?",
                "2_000_000",
            ),
            ("Use it when no provider is named?", "y"),
        ],
    )
    .await;

    assert!(shown.contains("1. gpt-stand-in"), "{shown}");
    assert!(
        shown.contains("may use 2,000,000 tokens together"),
        "{shown}"
    );
    let after = std::fs::read_to_string(dir.path().join(PROJECT).join("acton-ai.toml")).unwrap();
    let written: toml::Value = toml::from_str(&after).unwrap();
    assert_eq!(written["providers"]["local"]["model"].as_str(), Some("m"));
    assert_eq!(written["budget"]["total_usd"].as_float(), Some(5.0));
    assert_eq!(
        written["providers"]["chatgpt"]["model"].as_str(),
        Some("gpt-stand-in")
    );
    assert_eq!(
        written["budget"]["chatgpt_tokens"].as_integer(),
        Some(2_000_000)
    );
    assert_eq!(written["default_provider"].as_str(), Some("chatgpt"));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn at_a_terminal_an_empty_answer_about_the_cap_leaves_the_config_alone() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project_without_the_plan(EVERY_QUESTION);

    let shown = login_at_a_terminal(
        dir.path(),
        &stand_in,
        &[
            ("Type a number, or press Enter", "1"),
            (
                "How many tokens may the providers on your plan use in all?",
                "",
            ),
        ],
    )
    .await;

    assert!(shown.contains("The config was left as it is"), "{shown}");
    assert!(
        shown.contains("--model gpt-stand-in --token-cap <TOKENS>"),
        "{shown}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join(PROJECT).join("acton-ai.toml")).unwrap(),
        EVERY_QUESTION
    );
    assert!(saved(dir.path()).contains("access-"), "the sign-in stands");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_chat_on_the_plan_says_so_and_counts_its_tokens_against_the_cap() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");
    let file = dir.path().join(PROJECT).join("acton-ai.toml");
    let config = std::fs::read_to_string(&file).unwrap();
    std::fs::write(
        &file,
        format!("{config}\n[budget.provider_tokens]\nplan = 2000000\n"),
    )
    .unwrap();
    let (output, said) = login(dir.path(), &stand_in, &["--no-setup"]).await;
    assert!(output.status.success(), "{said}");

    let shown = at_a_terminal(
        dir.path(),
        &stand_in,
        "chat",
        false,
        &[
            // The row under the box, before anything is asked.
            ("ChatGPT plan · 0 of 2.0M tokens", "hello\r".to_string()),
            ("recorded", "/receipt\r".to_string()),
            ("counts against your plan's limits", "/quit\r".to_string()),
        ],
    )
    .await;

    assert!(shown.contains("Using your ChatGPT plan"), "{shown}");
    assert!(shown.contains("chatgpt.com/settings/usage"), "{shown}");
    assert!(
        !shown.contains('$'),
        "a plan is not shown in dollars:\n{shown}"
    );
    assert!(shown.contains("of your 2.0M token cap"), "{shown}");
    assert_eq!(stand_in.with(|service| service.bearers.len()), 1);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_chat_signs_in_and_out_without_being_left() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");

    let shown = at_a_terminal(
        dir.path(),
        &stand_in,
        "chat",
        false,
        &[
            // The row under the box: the box takes keys from here on.
            // A message before anyone has signed in fails, and says what
            // to type.
            ("asks before changes", "hello\r".to_string()),
            ("signs you in, here", String::new()),
            // The box is idle again: a command typed sooner would be queued
            // behind the failed turn and held there.
            // A question about the command is not a sign-in: no address
            // is shown, only what the command does.
            ("Message the model", "/login --help\r".to_string()),
            ("/login signs you in with ChatGPT", String::new()),
            ("Message the model", "/login\r".to_string()),
            ("http", OPEN.to_string()),
            // The same chat can answer now, with nothing restarted. The
            // box is waited for once more: until a turn has worked, what
            // is typed while it is busy is held behind the failed one.
            ("Signed in as", String::new()),
            ("Message the model", "hello\r".to_string()),
            ("recorded", String::new()),
            ("Message the model", "/login\r".to_string()),
            // Nor is a question about signing out a sign-out: the one
            // after it still finds someone signed in.
            ("Already signed in as", "/logout help\r".to_string()),
            ("/logout signs you out of ChatGPT", "/logout\r".to_string()),
            ("Signed out of ChatGPT", "/logout\r".to_string()),
            ("Nobody was signed in", "/quit\r".to_string()),
        ],
    )
    .await;

    // The chat said at its start that nobody was signed in, and how to.
    assert!(shown.contains("Type /login to sign in"), "{shown}");
    assert!(shown.contains("Esc cancels"), "{shown}");
    // Signing out told OpenAI, and left nothing on this machine.
    assert_eq!(stand_in.with(|service| service.revoked.len()), 1);
    let credentials = saved(dir.path());
    assert!(
        !credentials.contains("access-") && !credentials.contains("refresh-"),
        "{credentials}"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_first_run_signs_in_with_chatgpt_and_goes_on_to_the_chat() {
    let stand_in = StandIn::start("acton-ai").await;
    // No config anywhere and no key: the chat asks which model to use.
    let dir = tempfile::tempdir().expect("a temp dir");
    std::fs::create_dir(dir.path().join(PROJECT)).expect("a project folder");

    let shown = at_a_terminal(
        dir.path(),
        &stand_in,
        "chat",
        false,
        &[
            // Down to the ChatGPT row, and Enter.
            (
                "sign in with your Plus or Pro plan",
                "\x1b[B\x1b[B\x1b[B\r".to_string(),
            ),
            ("http", OPEN.to_string()),
            ("Type a number, or press Enter", "1\n".to_string()),
            // The chat itself, on the plan, with nothing run in between.
            ("asks before changes", "hello\r".to_string()),
            ("recorded", String::new()),
            ("Message the model", "/quit\r".to_string()),
        ],
    )
    .await;

    assert!(shown.contains("gpt-stand-in"), "{shown}");
    assert!(shown.contains("your ChatGPT plan"), "{shown}");
    let written = std::fs::read_to_string(dir.path().join(".config/acton-ai/config.toml"))
        .expect("the provider is written for every project");
    let written: toml::Value = toml::from_str(&written).unwrap();
    assert_eq!(
        written["providers"]["chatgpt"]["type"].as_str(),
        Some("chatgpt")
    );
    assert_eq!(
        written["providers"]["chatgpt"]["model"].as_str(),
        Some("gpt-stand-in")
    );
    // Everything the run wrote is under the configuration and data
    // folders it was pointed at: nothing else in the home folder, and
    // nothing in the project.
    let entries = |folder: &Path| -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    assert_eq!(entries(dir.path()), [".config", ".data", PROJECT]);
    assert_eq!(entries(&dir.path().join(PROJECT)), Vec::<String>::new());
    assert!(!written.to_string().contains("access-"));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn esc_gives_a_sign_in_up_and_the_chat_goes_on() {
    let stand_in = StandIn::start("acton-ai").await;
    let dir = project("");

    let shown = at_a_terminal(
        dir.path(),
        &stand_in,
        "chat",
        false,
        &[
            ("asks before changes", "/login\r".to_string()),
            ("Esc cancels", "\x1b".to_string()),
            ("The sign-in was cancelled", "/logout\r".to_string()),
            ("Nobody was signed in", "/quit\r".to_string()),
        ],
    )
    .await;

    assert!(shown.contains("Nobody is signed in."), "{shown}");
    assert!(stand_in.with(|service| service.revoked.is_empty()));
}
