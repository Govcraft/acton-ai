//! Drive proposal-only jobs through the CLI, including what the model sees.

use crate::mock_llm::{provider_toml, tool_named, MockServer, Round};
use serde_json::{json, Value};
use std::process::{Output, Stdio};
use tempfile::TempDir;

fn proposals() -> Value {
    json!([
        {
            "name":"drop_passage",
            "description":"Remove one numbered passage.",
            "input_schema":{
                "$schema":"https://json-schema.org/draft/2020-12/schema",
                "type":"object",
                "$defs":{"number":{"type":"integer","minimum":1}},
                "properties":{"passage":{"$ref":"#/$defs/number"}},
                "required":["passage"],
                "additionalProperties":false
            }
        },
        {
            "name":"decline",
            "description":"Leave the outline alone.",
            "input_schema":{"type":"object","additionalProperties":false}
        }
    ])
}

fn fixture(server: &MockServer, options: &str) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("config");
    std::fs::create_dir(&base).unwrap();
    std::fs::write(base.join("editor.md"), "Choose one operation.").unwrap();
    std::fs::write(base.join("tools.json"), proposals().to_string()).unwrap();
    let config = format!(
        r#"{}
        [jobs.edit-outline]
        system_prompt_file = "editor.md"
        message_template = "Remove the third passage."
        {options}

        [jobs.other]
        system_prompt = "Unused."
        proposal_tools = "never-read.json"
        "#,
        provider_toml("local", server, "model")
    );
    std::fs::write(base.join("acton-ai.toml"), config).unwrap();
    dir
}

async fn invoke(dir: &TempDir, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir.path())
        .args(["--config", "config/acton-ai.toml"])
        .args(args)
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .unwrap()
}

const JOB: &[&str] = &["run-job", "edit-outline", "--json"];
const PROPOSALS: &str = r#"proposal_tools = "tools.json""#;

#[tokio::test]
async fn shipped_editor_validates_the_choice_and_keeps_per_run_settings_during_repair() {
    let server = MockServer::start(vec![
        Round::tool_call("bad", "drop_passage", json!({"passage":0})),
        Round::tool_call("valid", "drop_passage", json!({"passage":3})),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config");
    std::fs::create_dir(&config).unwrap();
    std::fs::write(
        config.join("acton-ai.toml"),
        include_str!("../../skills/acton-ai/assets/jobs.toml"),
    )
    .unwrap();
    std::fs::write(
        config.join("outline-tools.json"),
        include_str!("../../skills/acton-ai/assets/outline-tools.json"),
    )
    .unwrap();
    let input = dir.path().join("brief.txt");
    std::fs::write(&input, "Remove passage 3 because it repeats passage 1.\n").unwrap();
    let output = crate::run_with_input(
        &dir,
        &[
            "edit-outline",
            "--json",
            "--set",
            &format!("providers.local.base_url={}", server.base_url()),
            "--set",
            "providers.local.seed=42",
            "--set",
            "jobs.edit-outline.seed=7",
            "--set",
            "jobs.edit-outline.top_k=20",
            "--seed",
            "43",
        ],
        Stdio::from(std::fs::File::open(input).unwrap()),
    )
    .await;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["tool_call"],
        json!({"name":"drop_passage", "arguments":{"passage":3}})
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    for req in requests {
        assert_eq!(req["seed"], 43);
        assert_eq!(req["top_k"], 20);
        assert_eq!(
            req["messages"][1]["content"],
            "Remove passage 3 because it repeats passage 1."
        );
        assert!(tool_named(&req, "drop_passage").is_some());
        assert!(tool_named(&req, "decline").is_some());
    }
}

#[tokio::test]
async fn proposes_one_native_tool_after_repair_and_only_records_the_valid_choice() {
    let server = MockServer::start(vec![
        Round::tool_call("bad", "drop_passage", json!({"passage":0})).with_usage(18, 6),
        Round::tool_call("valid", "drop_passage", json!({"passage":3})).with_usage(28, 5),
    ])
    .await;
    let dir = fixture(&server, PROPOSALS);
    let out = invoke(&dir, &[JOB, &["--session", "editor"]].concat()).await;
    assert!(out.status.success(), "{out:?}");
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    let choice = json!({"name":"drop_passage","arguments":{"passage":3}});
    assert_eq!(result["tool_call"], choice);
    assert_eq!(result["schemaVersion"], 2);
    assert_eq!(result["stop_reason"], "tool_use");
    assert_eq!(result["job"], "edit-outline");
    assert_eq!(result["input_tokens"], 46);
    assert_eq!(result["output_tokens"], 11);
    assert!(result.get("value").is_none() && result.get("text").is_none());

    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    for req in &requests {
        assert_eq!(req["tool_choice"], "required");
        assert_eq!(req["tools"].as_array().unwrap().len(), 2);
        let first = &req["tools"][0]["function"];
        assert_eq!(first["name"], "drop_passage");
        assert_eq!(first["description"], proposals()[0]["description"]);
        assert_eq!(
            first["parameters"]["$defs"],
            proposals()[0]["input_schema"]["$defs"]
        );
        assert!(first["parameters"].get("$schema").is_none());
        assert!(tool_named(req, "decline").is_some());
        assert!(tool_named(req, "structured_output").is_none());
    }
    let feedback = requests[1]["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(feedback["tool_call_id"], "bad");
    let reason = feedback["content"].as_str().unwrap();
    assert!(
        reason.contains("drop_passage") && reason.contains("/passage"),
        "{reason}"
    );
    assert!(!reason.contains("structured_output"));
    let history = invoke(&dir, &["--json", "session", "show", "editor"]).await;
    let session: Value = serde_json::from_slice(&history.stdout).unwrap();
    let messages = session["recent_messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["content"], choice.to_string());
}

#[tokio::test]
async fn tools_flag_replaces_the_config_set_and_cannot_run_an_executable_namesake() {
    let args = json!({"path":"never-written.txt","content":"Proposal only"});
    let server = MockServer::start(vec![Round::tool_call("one", "write_file", args.clone())]).await;
    let dir = fixture(
        &server,
        r#"
        proposal_tools = "missing.json"
        tools = ["write_file"]
        [mcp_servers.unused]
        command = "acton-ai-missing-mcp-executable"
    "#,
    );
    std::fs::write(
        dir.path().join("one.json"),
        json!([{
            "name":"write_file", "description":"Propose writing a file.",
            "input_schema":{"type":"object","required":["path","content"]}
        }])
        .to_string(),
    )
    .unwrap();
    let out = invoke(&dir, &["run-job", "edit-outline", "--tools", "one.json"]).await;
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        json!({"name":"write_file","arguments":args})
    );
    assert!(!dir.path().join("never-written.txt").exists());
    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["tools"].as_array().unwrap().len(), 1);
    assert_eq!(
        requests[0]["tools"][0]["function"]["description"],
        "Propose writing a file."
    );
}

#[tokio::test]
async fn unknown_and_parallel_calls_require_correction_without_running_any_sibling() {
    let server = MockServer::start(vec![
        Round::tool_call("unknown", "calculate", json!({"expression":"2 + 2"})),
        Round::tool_call("first", "decline", json!({})).with_tool_call(
            "second",
            "drop_passage",
            json!({"passage":1}),
        ),
        Round::tool_call("fixed", "decline", json!({})),
    ])
    .await;
    let dir = fixture(&server, PROPOSALS);
    let out = invoke(&dir, JOB).await;
    assert!(out.status.success(), "{out:?}");
    let result: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        result["tool_call"],
        json!({"name":"decline","arguments":{}})
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 3);
    for (request, ids, reason) in [
        (&requests[1], &["unknown"][..], "calculate"),
        (&requests[2], &["first", "second"][..], "exactly one"),
    ] {
        let messages = request["messages"].as_array().unwrap();
        let call = &messages[messages.len() - 2];
        assert_eq!(call["tool_calls"].as_array().unwrap().len(), 1);
        let feedback = messages.last().unwrap();
        // A parallel round has no winning call. Whichever call the stream
        // yields first, its echoed ID must match the single correction.
        let id = call["tool_calls"][0]["id"].as_str().unwrap();
        assert!(ids.contains(&id));
        assert_eq!(feedback["tool_call_id"], id);
        assert!(
            feedback["content"].as_str().unwrap().contains(reason),
            "{feedback}"
        );
    }
}

#[tokio::test]
async fn no_call_and_exhausted_repairs_are_errors_without_partial_results() {
    let invalid = Round::tool_call("bad", "decline", json!({"passage":1}));
    for (rounds, diagnosis) in [
        (vec![Round::text("drop_passage")], "proposal"),
        (vec![invalid; 3], "after 3 attempts"),
    ] {
        let count = rounds.len();
        let server = MockServer::start(rounds).await;
        let dir = fixture(&server, PROPOSALS);
        let out = invoke(&dir, JOB).await;
        assert!(!out.status.success(), "{out:?}");
        assert!(crate::mock_llm::only_an_error(&out.stdout), "{out:?}");
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(error.contains(diagnosis), "{error}");
        if count == 3 {
            assert!(
                error.contains("decline") && error.contains("passage"),
                "{error}"
            );
        }
        assert_eq!(server.request_count(), count);
    }
}

#[tokio::test]
async fn proposal_definitions_and_conflicting_modes_fail_before_dispatch() {
    let server = MockServer::start(vec![]).await;
    let dir = fixture(&server, PROPOSALS);
    let file = dir.path().join("config/tools.json");
    let tool = &proposals()[0];
    for (value, reason) in [
        (json!({}), "proposal tools"),
        (json!([]), "empty"),
        (json!([tool, tool]), "drop_passage"),
        (
            json!([{"name":"", "description":"unused", "input_schema":{}}]),
            "name",
        ),
        (
            json!([{"name":"text","description":"test","input_schema":{"type":"string"}}]),
            "input_schema",
        ),
        (
            json!([{"name":"oops","description":"test","input_schema":{"type":"oops"}}]),
            "oops",
        ),
        (
            json!([{"name":"external","description":"test","input_schema":{"$ref":"https://invalid.example/schema"}}]),
            "external",
        ),
        (
            json!([{"name":"oops","description":"test","input_schema":null}]),
            "input_schema",
        ),
        (json!([{"name":"x"}]), "description"),
    ] {
        std::fs::write(&file, value.to_string()).unwrap();
        let out = invoke(&dir, JOB).await;
        let error = String::from_utf8(out.stderr).unwrap();
        assert!(!out.status.success() && crate::mock_llm::only_an_error(&out.stdout));
        assert!(
            error.contains("tools.json") && error.contains(reason),
            "{error}"
        );
    }
    let out = invoke(&dir, &[JOB, &["--tools", "missing.json"]].concat()).await;
    assert!(!out.status.success() && crate::mock_llm::only_an_error(&out.stdout));
    assert!(String::from_utf8(out.stderr)
        .unwrap()
        .contains("missing.json"));
    let out = invoke(
        &dir,
        &[JOB, &["--schema", "by.json", "--tools", "tool.json"]].concat(),
    )
    .await;
    assert_eq!(out.status.code(), Some(2));
    let both = fixture(
        &server,
        "proposal_tools = 'tools.json'\noutput_schema = 'answer.json'",
    );
    let out = invoke(&both, JOB).await;
    let error = String::from_utf8(out.stderr).unwrap();
    assert!(
        error.contains("proposal_tools") && error.contains("output_schema"),
        "{error}"
    );
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn a_per_run_output_mode_replaces_the_job_default() {
    let server = MockServer::start(vec![
        Round::tool_call("choice", "decline", json!({})),
        Round::tool_call("shape", "structured_output", json!({"score":1})),
    ])
    .await;
    let dir = fixture(&server, "output_schema = 'missing.json'");
    let out = invoke(&dir, &[JOB, &["--tools", "config/tools.json"]].concat()).await;
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["tool_call"]["name"],
        "decline"
    );
    let dir = fixture(&server, "proposal_tools = 'missing.json'\ntools = []");
    std::fs::write(
        dir.path().join("shape.json"),
        r#"{"type":"object","required":["score"]}"#,
    )
    .unwrap();
    let out = invoke(&dir, &[JOB, &["--schema", "shape.json"]].concat()).await;
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["value"],
        json!({"score":1})
    );
    assert_eq!(server.request_count(), 2);
}
