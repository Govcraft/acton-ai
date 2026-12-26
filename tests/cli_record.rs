//! The run record, read back from the files the real binary writes: every
//! request and answer, every tool call and its decision, cost, timing, and
//! the settings in force — for a run that worked and for one that did not.
mod mock_llm;

use acton_ai::prelude::*;
use acton_ai::record::atif::{StepSource, Trajectory, ATIF_SCHEMA_VERSION};
use acton_ai::record::{RunRecord, ToolDecision, ToolResult};
use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project whose config points at the scripted model, with a price on it.
fn project(server: &MockServer, extra: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key = "sk-not-for-the-record"

        [providers.local.pricing]
        input_per_mtok = 2.0
        output_per_mtok = 10.0

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go: {{{{input}}}} for {{{{who}}}}"
        tools = ["bash"]

        [jobs.unapproved]
        system_prompt = "Do the work."
        message_template = "Go."
        {extra}
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

async fn acton(dir: &Path, args: &[&str], stdin: &str) -> Output {
    use tokio::io::AsyncWriteExt;
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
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
        .expect("the binary starts");
    let mut pipe = child.stdin.take().expect("stdin is piped");
    pipe.write_all(stdin.as_bytes())
        .await
        .expect("stdin is written");
    drop(pipe);
    child.wait_with_output().await.expect("the binary runs")
}

fn read(path: &Path) -> RunRecord {
    let text = std::fs::read_to_string(path).expect("the record exists");
    serde_json::from_str(&text).expect("the file is a RunRecord")
}

/// One shell command, then a closing remark, with usage on both rounds.
fn shell_then_done() -> Vec<Round> {
    vec![
        Round::tool_call("call_1", "bash", json!({ "command": "echo hi > note.txt" }))
            .with_usage(1000, 100),
        Round::text("all done").with_usage(2000, 50),
    ]
}

#[cfg(unix)]
#[tokio::test]
async fn a_record_holds_the_whole_run() {
    let server = MockServer::start(shell_then_done()).await;
    let dir = project(&server, "");
    let output = acton(
        dir.path(),
        &[
            "--json", "run-job", "work", "--param", "who=ops", "--record", "run.json",
        ],
        "the report",
    )
    .await;
    assert!(output.status.success(), "{output:?}");

    // The answer says where the record went.
    let answer: Value = serde_json::from_slice(&output.stdout).expect("json on stdout");
    assert_eq!(answer["text"], "all done");
    assert_eq!(answer["record"], "run.json");

    let record = read(&dir.path().join("run.json"));
    assert_eq!(record.schema_version, 1);

    // Two requests. The second kept the first one's messages and added the
    // model's tool call and its result.
    assert_eq!(record.rounds.len(), 2);
    let (first, second) = (&record.rounds[0], &record.rounds[1]);
    assert_eq!(first.messages_carried, 0);
    assert_eq!(first.messages_added.len(), 2);
    assert_eq!(first.messages_added[0].content, "Do the work.");
    assert_eq!(first.messages_added[1].content, "Go: the report for ops");
    assert_eq!(first.tools, ["bash"]);
    assert_eq!(first.tool_calls[0].name, "bash");
    assert_eq!(first.provider, "local");
    assert_eq!(first.model, "scripted");
    assert_eq!(second.messages_carried, 2);
    assert_eq!(second.messages_added.len(), 2);
    assert_eq!(second.text, "all done");
    assert_eq!(record.final_text(), "all done");

    // The top-level conversation reads straight through, and any round's
    // exact request can be rebuilt from the rounds.
    let roles: Vec<String> = record
        .messages
        .iter()
        .map(|message| json!(message.role).as_str().expect("a role").to_string())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool", "assistant"]);
    assert_eq!(
        record.request_messages(1).expect("round 1 exists"),
        record.messages[..4]
    );
    assert_eq!(record.request_messages(2), None);

    // The tool call: what was asked, that it ran, and its full result.
    assert_eq!(record.tool_calls.len(), 1);
    let call = &record.tool_calls[0];
    assert_eq!(call.name, "bash");
    assert_eq!(call.round, Some(0));
    assert_eq!(call.arguments["command"], "echo hi > note.txt");
    assert_eq!(call.arguments_run, None);
    assert_eq!(call.decision, ToolDecision::Approved);
    assert!(matches!(call.result, ToolResult::Ok(_)), "{call:?}");
    assert!(dir.path().join("note.txt").exists());

    // The schema the model was shown.
    assert_eq!(record.tools.len(), 1);
    assert_eq!(record.tools[0].name, "bash");
    assert!(record.tools[0].input_schema["properties"]["command"].is_object());

    // Tokens and cost: 3000 in at $2/M and 150 out at $10/M.
    assert_eq!(record.usage.input_tokens, 3000);
    assert_eq!(record.usage.output_tokens, 150);
    assert_eq!(first.cost.expect("priced").total_microusd, 3000);
    assert_eq!(record.cost.expect("priced").total_microusd, 7500);

    // What only the CLI knows.
    let meta = &record.meta;
    assert_eq!(meta["command"], "run-job");
    assert_eq!(meta["job"], "work");
    assert_eq!(meta["status"], "completed");
    assert_eq!(meta["error"], Value::Null);
    assert_eq!(meta["stop_reason"], "end_turn");
    assert_eq!(meta["answer"]["text"], "all done");
    assert_eq!(meta["id"], first.turn_id.as_str());
    assert_eq!(meta["provider"]["name"], "local");
    assert_eq!(meta["provider"]["model"], "scripted");
    assert_eq!(meta["provider"]["base_url"], server.base_url());
    assert_eq!(meta["settings"]["approval"], "deny");
    assert_eq!(meta["settings"]["sandbox"], true);
    assert_eq!(meta["input"]["params"]["who"], "ops");
    assert_eq!(meta["input"]["stdin"], "the report");
    assert_eq!(
        meta["config"]["effective"]["jobs"]["work"]["tools"],
        json!(["bash"])
    );
    let config_file = meta["config"]["file"].as_str().expect("a config file");
    assert!(Path::new(config_file).is_absolute(), "{config_file}");
    assert!(config_file.ends_with("acton-ai.toml"), "{config_file}");

    // The key that reached the provider is nowhere in the file.
    let text = std::fs::read_to_string(dir.path().join("run.json")).expect("the record");
    assert!(!text.contains("sk-not-for-the-record"));
    assert_eq!(
        meta["config"]["effective"]["providers"]["local"]["api_key"],
        "[redacted]"
    );
}

#[tokio::test]
async fn a_refused_call_is_recorded_as_refused() {
    let server = MockServer::start(shell_then_done()).await;
    let dir = project(&server, "");
    let output = acton(
        dir.path(),
        &["run-job", "unapproved", "--record", "run.json"],
        "",
    )
    .await;
    assert!(output.status.success(), "{output:?}");
    // In plain output the answer is alone on stdout; the path goes to stderr.
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "all done");
    assert!(String::from_utf8_lossy(&output.stderr).contains("record: run.json"));

    let record = read(&dir.path().join("run.json"));
    assert_eq!(server.request_count(), 2);
    assert_eq!(record.rounds.len(), 2);
    let call = &record.tool_calls[0];
    assert_eq!(call.decision, ToolDecision::Refused);
    assert_eq!(call.decided_by, "callback");
    assert!(
        matches!(&call.result, ToolResult::Error(why) if why.contains("not approved")),
        "{call:?}"
    );
    assert!(!dir.path().join("note.txt").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn a_failed_run_leaves_a_record_too() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({ "command": "true" })),
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
        Round::server_error(),
    ])
    .await;
    let dir = project(&server, "");
    let output = acton(
        dir.path(),
        &["run-job", "work", "--record", "run.json"],
        "x",
    )
    .await;
    assert!(!output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("record: run.json"));

    let record = read(&dir.path().join("run.json"));
    assert_eq!(record.meta["status"], "failed");
    assert!(record.meta["error"].is_string(), "{}", record.meta);
    assert_eq!(record.meta["answer"], Value::Null);
    // The round that worked, its tool call, and the request that did not.
    assert_eq!(record.tool_calls.len(), 1);
    assert!(record.rounds.len() >= 2);
    let last = record.rounds.last().expect("a last round");
    assert!(last.error.is_some(), "{last:?}");
    assert_eq!(record.final_text(), "");
}

#[tokio::test]
async fn a_directory_collects_one_file_per_run() {
    let server = MockServer::start(vec![Round::text("one"), Round::text("two")]).await;
    let dir = project(&server, "[cli]\nrecord = \"runs\"\n");
    std::fs::create_dir(dir.path().join("runs")).expect("the directory");
    for _ in 0..2 {
        let output = acton(dir.path(), &["--quiet", "run-job", "unapproved"], "").await;
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
    }
    // The flag wins over the config, and a trailing slash makes a directory.
    let server_two = MockServer::start(vec![Round::text("three")]).await;
    let other = project(&server_two, "[cli]\nrecord = \"runs\"\n");
    let output = acton(
        other.path(),
        &["run-job", "unapproved", "--record", "elsewhere/"],
        "",
    )
    .await;
    assert!(output.status.success(), "{output:?}");
    assert!(!other.path().join("runs").exists());
    assert_eq!(files_in(&other.path().join("elsewhere")).len(), 1);

    let files = files_in(&dir.path().join("runs"));
    assert_eq!(files.len(), 2, "{files:?}");
    for file in &files {
        assert!(
            file.contains("-unapproved-") && file.ends_with(".json"),
            "{file}"
        );
        let record = read(&dir.path().join("runs").join(file));
        assert_eq!(record.meta["job"], "unapproved");
        // Unpriced tokens never show up as a zero cost.
        assert_eq!(record.rounds[0].cost, None);
    }
}

fn files_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("the directory exists")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[cfg(unix)]
#[tokio::test]
async fn a_trajectory_is_written_for_an_eval_harness() {
    let server = MockServer::start(shell_then_done()).await;
    let dir = project(&server, "");
    // No --record: the trajectory can be asked for on its own.
    let output = acton(
        dir.path(),
        &[
            "--json",
            "run-job",
            "work",
            "--param",
            "who=ops",
            "--trajectory",
            "logs/trajectory.json",
        ],
        "the report",
    )
    .await;
    assert!(output.status.success(), "{output:?}");
    let answer: Value = serde_json::from_slice(&output.stdout).expect("json on stdout");
    assert_eq!(answer["trajectory"], "logs/trajectory.json");
    assert_eq!(answer.get("record"), None);

    let text = std::fs::read_to_string(dir.path().join("logs/trajectory.json"))
        .expect("the trajectory exists");
    let trajectory: Trajectory = serde_json::from_str(&text).expect("the file is a trajectory");
    assert_eq!(trajectory.schema_version, ATIF_SCHEMA_VERSION);
    assert_eq!(trajectory.agent.name, "acton-ai");
    assert_eq!(trajectory.agent.model_name.as_deref(), Some("scripted"));

    // System prompt, the job's message, the tool round, the answer.
    let sources: Vec<StepSource> = trajectory.steps.iter().map(|step| step.source).collect();
    assert_eq!(
        sources,
        [
            StepSource::System,
            StepSource::User,
            StepSource::Agent,
            StepSource::Agent
        ]
    );
    let tool_round = &trajectory.steps[2];
    let call = &tool_round.tool_calls.as_ref().expect("the call")[0];
    assert_eq!(call.function_name, "bash");
    let result = &tool_round.observation.as_ref().expect("a result").results[0];
    assert_eq!(
        result.source_call_id.as_deref(),
        Some(call.tool_call_id.as_str())
    );
    assert_eq!(trajectory.steps[3].message, "all done");

    // Tokens and cost add up across both requests, at the configured price.
    let totals = trajectory.final_metrics.as_ref().expect("totals");
    assert_eq!(totals.total_prompt_tokens, Some(3000));
    assert_eq!(totals.total_completion_tokens, Some(150));
    let cost = totals.total_cost_usd.expect("the provider is priced");
    assert!((cost - 0.0075).abs() < 1e-9, "{cost}");

    // The settings the run used travel with it, without the API key.
    assert!(text.contains("\"acton_ai\""), "{text}");
    assert!(!text.contains("sk-not-for-the-record"));
}

#[tokio::test]
async fn a_library_prompt_records_without_the_cli() {
    let server = MockServer::start(vec![Round::text("hello").with_usage(10, 2)]).await;
    let ai = mock_llm::runtime_pointed_at(&server, "record-library").await;
    let recorder = ai.record_run().await;

    let response = ai
        .prompt("hi")
        .system("Be brief.")
        .record(&recorder)
        .collect()
        .await
        .expect("the turn completes");

    // Readable while the recorder is still running, and the same record
    // once it is finished.
    let live = recorder.snapshot().await.expect("the recorder answers");
    assert_eq!(live.rounds.len(), 1);
    let record = recorder.finish().await.expect("the recorder answers");
    assert_eq!(record.rounds, live.rounds);
    assert_eq!(record.rounds.len(), 1);
    assert_eq!(record.rounds[0].turn_id, response.turn_id.to_string());
    assert_eq!(record.final_text(), "hello");
    assert_eq!(record.messages.len(), 3);
    assert_eq!(record.usage.input_tokens, 10);
    // No price was given, so the cost is unknown rather than free.
    assert_eq!(record.cost, None);
    assert_eq!(record.meta, Value::Null);
    // And it survives a trip through JSON unchanged.
    let json = serde_json::to_string(&record).expect("serializes");
    assert_eq!(
        serde_json::from_str::<RunRecord>(&json).expect("parses"),
        record
    );
    ai.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn the_record_shows_the_sampling_the_provider_was_configured_with() {
    let server = MockServer::start(vec![Round::text("one"), Round::text("two")]).await;
    let ai = ActonAI::builder()
        .app_name("record-sampling")
        .provider(
            ProviderConfig::openai_compatible(server.base_url(), "mock-model").with_sampling(
                SamplingParams::new()
                    .with_temperature(0.0)
                    .with_seed(7)
                    .with_top_p(0.5),
            ),
        )
        .launch()
        .await
        .expect("launching the runtime must succeed");
    let recorder = ai.record_run().await;

    // The first prompt sets nothing itself. The second overrides one value.
    ai.prompt("hi")
        .record(&recorder)
        .collect()
        .await
        .expect("the turn completes");
    ai.prompt("again")
        .sampling(SamplingParams::new().with_top_p(0.9))
        .record(&recorder)
        .collect()
        .await
        .expect("the turn completes");
    let record = recorder.finish().await.expect("the recorder answers");

    // What the record says is what travelled the wire.
    let requests = server.requests();
    assert_eq!(requests[0]["temperature"], 0.0);
    assert_eq!(requests[0]["seed"], 7);
    assert_eq!(requests[1]["top_p"], 0.9);

    let first = record.rounds[0].sampling.as_ref().expect("recorded");
    assert_eq!(first.temperature, Some(0.0));
    assert_eq!(first.seed, Some(7));
    assert_eq!(first.top_p, Some(0.5));
    assert_eq!(record.sampling.as_ref(), Some(first));

    let second = record.rounds[1].sampling.as_ref().expect("recorded");
    assert_eq!(second.seed, Some(7), "the provider's seed still applies");
    assert_eq!(second.top_p, Some(0.9), "the prompt's own value wins");
    ai.shutdown().await.expect("clean shutdown");
}

#[cfg(unix)]
#[tokio::test]
async fn a_record_is_readable_only_by_its_owner() {
    use std::os::unix::fs::PermissionsExt;

    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = project(&server, "");
    let output = acton(
        dir.path(),
        &["run-job", "unapproved", "--record", "run.json"],
        "",
    )
    .await;
    assert!(output.status.success(), "{output:?}");

    let mode = std::fs::metadata(dir.path().join("run.json"))
        .expect("the record exists")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "{mode:o}");
}

#[tokio::test]
async fn an_answer_is_printed_even_when_its_record_cannot_be_written() {
    let server = MockServer::start(vec![Round::text("the answer")]).await;
    let dir = project(&server, "");
    // A file where the record's directory would have to be.
    std::fs::write(dir.path().join("blocked"), "").expect("a file is written");

    let output = acton(
        dir.path(),
        &[
            "--json",
            "run-job",
            "unapproved",
            "--record",
            "blocked/run.json",
        ],
        "",
    )
    .await;

    assert!(!output.status.success(), "the command still fails");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "one object on stdout: {stdout}");
    let response: Value = serde_json::from_str(lines[0]).expect("the line is JSON");
    assert_eq!(response["text"], "the answer");
    assert!(response["record_error"].is_string(), "{response}");
    assert_eq!(response.get("record"), None);
    assert!(String::from_utf8_lossy(&output.stderr).contains("could not write the run record"));
}

#[tokio::test]
async fn credentials_in_the_config_stay_out_of_the_record() {
    let server = MockServer::start(vec![Round::text("done")]).await;
    let dir = project(
        &server,
        r#"
        extra_body = { metadata = { api_key = "sk-in-extra-body-0001", user = "u-kept" } }
        "#,
    );
    let output = acton(
        dir.path(),
        &["run-job", "unapproved", "--record", "run.json"],
        "",
    )
    .await;

    let text = std::fs::read_to_string(dir.path().join("run.json"));
    let text = text.unwrap_or_else(|error| panic!("no record ({error}): {output:?}"));
    for secret in ["sk-not-for-the-record", "sk-in-extra-body-0001"] {
        assert!(!text.contains(secret), "{secret} is in the record");
    }
    assert!(text.contains("u-kept"), "plain fields are kept");
}

#[cfg(unix)]
/// A project whose provider reads its key from `RUN_GATEWAY_KEY`, with the
/// sandbox off, as it is inside an eval harness's own container.
fn unsandboxed_project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"
        [providers.local]
        type = "openai-compatible"
        model = "scripted"
        base_url = "{}"
        api_key_env = "RUN_GATEWAY_KEY"

        [sandbox]
        enabled = false

        [jobs.work]
        system_prompt = "Do the work."
        message_template = "Go."
        tools = ["bash"]
        "#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

#[cfg(unix)]
const GATEWAY_KEY: &str = "gw-live-0123456789abcdef";

#[cfg(unix)]
fn unsandboxed(dir: &Path, args: &[&str]) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
    command
        .current_dir(dir)
        // The config in this folder is the test's own, as a person's who
        // agreed to it. `tests/cli_project_config.rs` covers one they did not.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ACTON_RECORD")
        .env_remove("ACTON_TRAJECTORY")
        .env("RUN_GATEWAY_KEY", GATEWAY_KEY)
        .env("ALSO_THE_KEY", GATEWAY_KEY)
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

#[cfg(unix)]
#[tokio::test]
async fn the_provider_key_reaches_neither_a_shell_command_nor_the_files() {
    let server = MockServer::start(vec![
        // What a model does when a task tells it to look around, and then
        // what one does when it has learned the key some other way.
        Round::tool_call(
            "call_1",
            "bash",
            json!({ "command": "echo \"named=[${RUN_GATEWAY_KEY-unset}] other=[${ALSO_THE_KEY-unset}] home=[${HOME:+set}]\"" }),
        )
        .with_tool_call(
            "call_2",
            "bash",
            json!({ "command": format!("echo found {GATEWAY_KEY} in a file") }),
        ),
        Round::text("done"),
    ])
    .await;
    let dir = unsandboxed_project(&server);

    let output = unsandboxed(
        dir.path(),
        &[
            "run-job",
            "work",
            "--record",
            "run.json",
            "--trajectory",
            "trajectory.json",
        ],
    )
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .output()
    .await
    .expect("the binary runs");
    assert!(output.status.success(), "{output:?}");

    // The command ran without the key under either name it was exported
    // by, and with the rest of its environment.
    let record = read(&dir.path().join("run.json"));
    let ToolResult::Ok(first) = &record.tool_calls[0].result else {
        panic!("the command ran: {:?}", record.tool_calls[0]);
    };
    assert_eq!(
        first["stdout"].as_str().map(str::trim),
        Some("named=[unset] other=[unset] home=[set]"),
        "{first}"
    );

    // And a key that reached the conversation anyway is in neither file.
    for file in ["run.json", "trajectory.json"] {
        let text = std::fs::read_to_string(dir.path().join(file)).expect("the file exists");
        assert!(!text.contains(GATEWAY_KEY), "{file} holds the key");
        assert!(
            text.contains("found [redacted] in a file"),
            "{file}: {text}"
        );
        let _: Value = serde_json::from_str(&text).expect("the file is still JSON");
    }
}

#[cfg(unix)]
/// Waits for `ready` to hold of the record at `path`, which is being
/// written by a run that is still going.
async fn record_once(path: &Path, ready: impl Fn(&RunRecord) -> bool) -> RunRecord {
    let reading = async {
        loop {
            let found = std::fs::read_to_string(path)
                .ok()
                .and_then(|text| serde_json::from_str::<RunRecord>(&text).ok())
                .filter(&ready);
            if let Some(record) = found {
                return record;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(30), reading)
        .await
        .expect("the record is written while the run goes")
}

#[cfg(unix)]
#[tokio::test]
async fn a_run_that_is_killed_leaves_its_record_and_trajectory() {
    let server = MockServer::start(vec![
        Round::tool_call("call_1", "bash", json!({ "command": "echo first" }))
            .with_usage(1000, 100),
        // The run is killed while this one is still going.
        Round::tool_call("call_2", "bash", json!({ "command": "sleep 20" })).with_usage(2000, 50),
    ])
    .await;
    let dir = unsandboxed_project(&server);
    let mut run = unsandboxed(
        dir.path(),
        &[
            "run-job",
            "work",
            "--record",
            "run.json",
            "--trajectory",
            "trajectory.json",
        ],
    )
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .spawn()
    .expect("the binary starts");

    // The second reply has arrived and its command is running.
    let record_path = dir.path().join("run.json");
    record_once(&record_path, |record| {
        record.rounds.len() == 2 && !record.rounds[1].tool_calls.is_empty()
    })
    .await;
    // The trajectory is written after the record, as a second file. Killing
    // the run between the two would leave it one reply behind, which is
    // whole and true but not what the rest of this test reads.
    let trajectory_path = dir.path().join("trajectory.json");
    let caught_up = async {
        loop {
            let tokens = std::fs::read_to_string(&trajectory_path)
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .map(|trajectory| trajectory["final_metrics"]["total_prompt_tokens"].clone());
            if tokens == Some(json!(3000)) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(30), caught_up)
        .await
        .expect("the trajectory is written while the run goes");
    // No warning and no chance to tidy up, as a task timeout gives none.
    run.kill().await.expect("the run is killed");

    let record = read(&record_path);
    assert_eq!(record.meta["status"], "running");
    assert_eq!(record.meta["job"], "work");
    assert_eq!(record.rounds.len(), 2);
    assert_eq!(record.tool_calls.len(), 1, "the first command had finished");
    assert_eq!(record.tool_calls[0].id, "call_1");
    assert_eq!(record.rounds[1].tool_calls[0].id, "call_2");
    assert_eq!(record.usage.input_tokens, 3000);

    // What an eval harness reads for tokens after its timeout.
    let trajectory: Value =
        serde_json::from_str(&std::fs::read_to_string(&trajectory_path).expect("a trajectory"))
            .expect("the trajectory is whole JSON");
    assert_eq!(trajectory["final_metrics"]["total_prompt_tokens"], 3000);
    assert_eq!(trajectory["final_metrics"]["total_completion_tokens"], 150);
    assert_eq!(trajectory["extra"]["acton_ai"]["meta"]["status"], "running");
}

// =============================================================================
// --image
// =============================================================================

/// The signature is all the media type check reads.
const PNG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

#[tokio::test]
async fn an_image_given_to_a_job_is_sent_and_kept_in_the_record() {
    let server = MockServer::start(vec![Round::text("a chart of sales")]).await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("chart.png"), PNG).expect("the image is written");

    let output = acton(
        dir.path(),
        &[
            "--json",
            "run-job",
            "unapproved",
            "--image",
            "chart.png",
            "--record",
            "run.json",
        ],
        "",
    )
    .await;
    assert!(output.status.success(), "{output:?}");

    // On the wire: the image first, then the job's message.
    let request = &server.requests()[0];
    let user = request["messages"]
        .as_array()
        .expect("the request carries messages")
        .iter()
        .find(|message| message["role"] == "user")
        .expect("the user message is sent");
    assert_eq!(user["content"][0]["type"], "image_url");
    let url = user["content"][0]["image_url"]["url"]
        .as_str()
        .expect("the image is a data URI");
    assert!(url.starts_with("data:image/png;base64,"), "{url}");
    assert_eq!(user["content"][1]["text"], "Go.");

    // In the record: the same message, image included, so the run can be
    // read back as it was sent.
    let record = read(&dir.path().join("run.json"));
    let sent = record
        .request_messages(0)
        .expect("the first request exists");
    let user = sent
        .iter()
        .find(|message| message.role == acton_ai::messages::MessageRole::User)
        .expect("the record has the user message");
    assert_eq!(user.text(), "Go.");
    let images: Vec<_> = user.content.images().collect();
    assert_eq!(images.len(), 1);
    assert_eq!(images[0].media_type(), Some("image/png"));
    assert_eq!(images[0].to_url(), url);
}

#[tokio::test]
async fn a_file_that_is_not_an_image_stops_the_job_before_any_request() {
    let server = MockServer::start(vec![Round::text("never asked")]).await;
    let dir = project(&server, "");
    std::fs::write(dir.path().join("notes.txt"), "not an image").expect("the file is written");

    let output = acton(
        dir.path(),
        &["run-job", "unapproved", "--image", "notes.txt"],
        "",
    )
    .await;

    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("notes.txt"), "{stderr}");
    assert!(stderr.contains("--image"), "{stderr}");
    assert_eq!(server.requests().len(), 0, "nothing may have been sent");
}
