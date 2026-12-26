//! The safe defaults an application gets from one builder call, and what it
//! is given to ask a person about a tool call.
//!
//! The model is a scripted server. In each test it asks for a tool and then
//! answers, and the second request shows what the model was told about its
//! call.

mod mock_llm;

use acton_ai::approval::{
    call_parts, make_safe, needs_approval, question_parts, refusal, ChangeKind, Extent, Limits,
    Showing,
};
use acton_ai::config::ActonAIConfig;
use acton_ai::policy::ToolPolicy;
use acton_ai::prelude::*;
use acton_ai::safe_defaults::{ApprovalInForce, SafeDefaults};
use acton_ai::tools::sandbox::{HardeningMode, ProcessSandboxConfig};
use mock_llm::{MockServer, Round};
use serde_json::json;
use std::sync::{Arc, Mutex};

/// A model that asks for one tool call and then says it is done.
async fn model_that_calls(tool: &str, arguments: serde_json::Value) -> MockServer {
    MockServer::start(vec![
        Round::tool_call("call_1", tool, arguments),
        Round::text("done"),
    ])
    .await
}

/// A configuration that knows only the scripted model, plus `extra` TOML.
fn config(server: &MockServer, extra: &str) -> ActonAIConfig {
    let toml = format!(
        "default_provider = \"mock\"\n{}\n{extra}",
        server.provider_toml("mock", "mock-model")
    );
    toml::from_str(&toml).expect("the configuration parses")
}

/// A program that launches with the sandbox makes this call first in `main`.
/// It returns at once here: no test in this file starts a sandbox child.
fn as_main_does() {
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
}

/// Everything the model was sent as tool results in its second request.
fn told_the_model(server: &MockServer) -> String {
    let requests = server.requests();
    let last = requests.last().expect("a second request");
    last["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].to_string())
        .collect()
}

async fn run(ai: &ActonAI) {
    ai.prompt("please").collect().await.expect("the turn ends");
    ai.clone().shutdown().await.expect("shuts down");
}

#[tokio::test]
async fn with_nobody_to_ask_a_change_is_refused_and_the_model_is_told_why() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    let server = model_that_calls(
        "write_file",
        json!({"path": "note.txt", "content": "hello\n"}),
    )
    .await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-refuse")
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    // The runtime names the folder by its real path, which on Windows and
    // macOS is not how a temporary folder is first spelled.
    let real = folder.path().canonicalize().expect("the folder exists");
    assert_eq!(
        ai.workspace().and_then(|path| path.canonicalize().ok()),
        Some(real)
    );
    assert_eq!(ai.approval_in_force(), ApprovalInForce::ChangesRefused);
    run(&ai).await;

    assert!(!folder.path().join("note.txt").exists());
    let told = told_the_model(&server);
    assert!(
        told.contains("`write_file` is not approved for this run"),
        "{told}"
    );
    assert_eq!(
        refusal::not_approved("write_file"),
        "`write_file` is not approved for this run and there is nobody to ask, so it did \
         not run and will not later in this run. Do not retry it. Continue without it, or \
         say what you could not do."
    );
}

#[tokio::test]
async fn with_nobody_to_ask_reading_still_runs() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    std::fs::write(folder.path().join("note.txt"), "the words in the note\n").expect("written");
    let server = model_that_calls("read_file", json!({"path": "note.txt"})).await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-read")
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let told = told_the_model(&server);
    assert!(told.contains("the words in the note"), "{told}");
    assert!(!needs_approval("read_file"));
    assert!(needs_approval("write_file"));
    assert!(needs_approval("a_tool_nobody_here_knows"));
}

#[tokio::test]
async fn the_application_is_asked_and_its_no_reaches_the_model() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    let server = model_that_calls(
        "edit_file",
        json!({"path": "calc.py", "old_string": "a\nb\n", "new_string": "a\nc\n"}),
    )
    .await;
    let asked: Arc<Mutex<Vec<ToolInvocation>>> = Arc::default();
    let seen = asked.clone();

    let ai = ActonAI::builder()
        .app_name("safe-defaults-ask")
        .with_safe_defaults(
            config(&server, ""),
            SafeDefaults::new(folder.path()).ask(move |call: ToolInvocation| {
                let seen = seen.clone();
                async move {
                    let reason = refusal::declined(&call.tool_name);
                    seen.lock().expect("unpoisoned").push(call);
                    ApprovalDecision::deny(reason)
                }
            }),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let asked = asked.lock().expect("unpoisoned");
    assert_eq!(asked.len(), 1);
    // What a window would draw for this call.
    let parts = question_parts(&asked[0]);
    assert_eq!(parts.fields_text(), "path: calc.py");
    let change = parts.change.expect("an edit has a change");
    assert!(change.is_edit && change.whole);
    let rows: Vec<(ChangeKind, &str)> = change
        .rows
        .iter()
        .map(|row| (row.kind, row.text.as_str()))
        .collect();
    assert_eq!(
        rows,
        [
            (ChangeKind::Kept, "a"),
            (ChangeKind::Removed, "b"),
            (ChangeKind::Added, "c"),
        ]
    );

    let told = told_the_model(&server);
    assert!(
        told.contains("The user declined this one `edit_file` call"),
        "{told}"
    );
    // A no is for one call. Nothing the model is told may read as the tool
    // being off: a result stays in the chat's history and would keep the
    // model from a different call later.
    assert!(told.contains("Their no was for this call only"), "{told}");
    assert!(
        told.contains("any other call may be made as usual"),
        "{told}"
    );
    assert!(!told.contains("Do not retry it"), "{told}");
    assert!(!told.contains("what you could not do"), "{told}");
    assert_ne!(
        refusal::declined("bash"),
        refusal::not_approved("bash"),
        "a no to one call and a run with nobody to ask are told apart"
    );
    assert!(refusal::not_approved("bash").contains("will not later in this run"));
}

#[tokio::test]
async fn an_allowlist_in_the_configuration_takes_the_place_of_asking() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    std::fs::write(folder.path().join("note.txt"), "the words in the note\n").expect("written");
    let server = model_that_calls("read_file", json!({"path": "note.txt"})).await;
    let asked = Arc::new(Mutex::new(0_u32));
    let count = asked.clone();

    let ai = ActonAI::builder()
        .app_name("safe-defaults-allowlist")
        .with_safe_defaults(
            config(&server, "[tool_policy]\nallow = [\"read_file\"]\n"),
            SafeDefaults::new(folder.path()).ask(move |_: ToolInvocation| {
                *count.lock().expect("unpoisoned") += 1;
                async move { ApprovalDecision::deny("never reached") }
            }),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    assert_eq!(*asked.lock().expect("unpoisoned"), 0);
    assert!(told_the_model(&server).contains("the words in the note"));
}

/// The file has an allowlist, and the builder sets a policy of its own,
/// which replaces the file's. The list that was replaced approves nothing:
/// approval is settled from the policy that won, whichever call came first.
#[tokio::test]
async fn an_allowlist_that_a_builder_policy_replaced_approves_nothing() {
    as_main_does();
    for policy_first in [true, false] {
        for asks in [true, false] {
            let folder = tempfile::tempdir().expect("a folder");
            let server = model_that_calls(
                "write_file",
                json!({"path": "note.txt", "content": "hello\n"}),
            )
            .await;
            let asked = Arc::new(Mutex::new(0_u32));
            let count = asked.clone();
            let mut defaults = SafeDefaults::new(folder.path());
            if asks {
                defaults = defaults.ask(move |call: ToolInvocation| {
                    *count.lock().expect("unpoisoned") += 1;
                    async move { ApprovalDecision::deny(refusal::declined(&call.tool_name)) }
                });
            }
            let config = config(&server, "[tool_policy]\nallow = [\"read_file\"]\n");
            let policy = ToolPolicy::new().cap_per_turn("bash", 5);

            let mut builder = ActonAI::builder().app_name("safe-defaults-replaced-list");
            if policy_first {
                builder = builder.tool_policy(policy.clone());
            }
            builder = builder
                .with_safe_defaults(config, defaults)
                .expect("the defaults apply");
            if !policy_first {
                builder = builder.tool_policy(policy);
            }
            let ai = builder.launch().await.expect("launches");
            let case = format!("policy first: {policy_first}, asks: {asks}");
            assert_eq!(
                ai.approval_in_force(),
                if asks {
                    ApprovalInForce::Asked
                } else {
                    ApprovalInForce::ChangesRefused
                },
                "{case}"
            );
            run(&ai).await;

            assert!(!folder.path().join("note.txt").exists(), "{case}");
            assert_eq!(
                *asked.lock().expect("unpoisoned"),
                u32::from(asks),
                "{case}"
            );
            let told = told_the_model(&server);
            let expected = if asks {
                "The user declined this one `write_file` call"
            } else {
                "`write_file` is not approved for this run"
            };
            assert!(told.contains(expected), "{case}: {told}");
        }
    }
}

/// An allowlist on the builder's own policy is approval in writing too.
#[tokio::test]
async fn an_allowlist_on_the_builder_policy_takes_the_place_of_asking() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(vec![Round::text("done")]).await;
    let ai = ActonAI::builder()
        .app_name("safe-defaults-builder-list")
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .tool_policy(ToolPolicy::new().allow(["read_file"]))
        .launch()
        .await
        .expect("launches");
    assert_eq!(ai.approval_in_force(), ApprovalInForce::Allowlist);
    ai.shutdown().await.expect("shuts down");
}

#[cfg(unix)]
#[tokio::test]
async fn a_sandbox_set_before_is_not_loosened() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(vec![Round::text("done")]).await;
    let ai = ActonAI::builder()
        .app_name("safe-defaults-strict-sandbox")
        .with_process_sandbox_config(
            ProcessSandboxConfig::new().with_hardening(HardeningMode::Enforce),
        )
        .with_safe_defaults(config(&server, ""), SafeDefaults::new(folder.path()))
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    let sandbox = ai.sandbox_config().expect("a sandbox is in force");
    assert_eq!(sandbox.hardening, HardeningMode::Enforce);
    ai.shutdown().await.expect("shuts down");
}

#[tokio::test]
async fn only_the_named_built_in_tools_are_offered() {
    as_main_does();
    let folder = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(vec![Round::text("done")]).await;

    let ai = ActonAI::builder()
        .app_name("safe-defaults-tools")
        .with_safe_defaults(
            config(&server, ""),
            SafeDefaults::new(folder.path()).builtin_tools(["read_file", "not_a_tool"]),
        )
        .expect("the defaults apply")
        .launch()
        .await
        .expect("launches");
    run(&ai).await;

    let requests = server.requests();
    let offered: Vec<&str> = requests[0]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    assert_eq!(offered, ["read_file"]);
}

#[test]
fn what_is_shown_is_made_safe_and_long_values_keep_both_ends() {
    let call = ToolInvocation::new(
        "bash",
        json!({
            "timeout": 5,
            "command": format!("echo \u{202E}hidden\u{1b}[2J\n{}", "x".repeat(3000)),
        }),
        "call_1",
        CorrelationId::new(),
        TurnId::new(),
    );
    let parts = question_parts(&call);
    assert!(parts.change.is_none());
    assert_eq!(parts.fields[0].label, "command");
    assert_eq!(parts.fields[1].label, "timeout");
    let command = &parts.fields[0].text;
    assert!(command.starts_with("echo \u{FFFD}hidden\u{FFFD}[2J\n"));
    assert!(command.contains("characters not shown ...]"));
    assert!(command.ends_with("xxx"));
}

#[test]
fn characters_that_hide_or_reorder_text_are_replaced() {
    // The Arabic letter mark, a zero-width space and joiner, a word joiner,
    // a byte-order mark, the line and paragraph separators, and two tags.
    let hidden =
        "a\u{061C}b\u{200B}c\u{200D}d\u{2060}e\u{FEFF}f\u{2028}g\u{2029}h\u{E0001}i\u{E0041}j";
    assert_eq!(
        make_safe(hidden),
        "a\u{FFFD}b\u{FFFD}c\u{FFFD}d\u{FFFD}e\u{FFFD}f\u{FFFD}g\u{FFFD}h\u{FFFD}i\u{FFFD}j"
    );
    assert_eq!(make_safe("two\nlines\there"), "two\nlines here");
}

#[test]
fn every_character_that_draws_nothing_is_replaced() {
    let unseen = [
        '\u{00AD}'..='\u{00AD}',
        '\u{034F}'..='\u{034F}',
        '\u{061C}'..='\u{061C}',
        '\u{115F}'..='\u{1160}',
        '\u{17B4}'..='\u{17B5}',
        '\u{180B}'..='\u{180F}',
        '\u{200B}'..='\u{200F}',
        '\u{2028}'..='\u{202E}',
        '\u{2060}'..='\u{206F}',
        '\u{3164}'..='\u{3164}',
        '\u{FE00}'..='\u{FE0F}',
        '\u{FEFF}'..='\u{FEFF}',
        '\u{FFA0}'..='\u{FFA0}',
        '\u{FFF0}'..='\u{FFFB}',
        '\u{1BCA0}'..='\u{1BCA3}',
        '\u{1D173}'..='\u{1D17A}',
        '\u{E0000}'..='\u{E0FFF}',
    ];
    for c in unseen.into_iter().flatten() {
        assert_eq!(
            make_safe(&format!("rm {c}x")),
            "rm \u{FFFD}x",
            "U+{:04X}",
            u32::from(c)
        );
    }
    // Text in other scripts, and an emoji that is one character, stay.
    let seen = "café 東京 한국어 ភាសា ᠮᠣᠩᠭᠣᠯ ✅ 🚀";
    assert_eq!(make_safe(seen), seen);
}

#[test]
fn the_emoji_mark_stays_only_where_it_can_be_seen() {
    // After a symbol that it turns into an emoji.
    assert_eq!(make_safe("⚠\u{FE0F} ❤\u{FE0F}"), "⚠\u{FE0F} ❤\u{FE0F}");
    // A second one, or another selector, could carry something.
    assert_eq!(
        make_safe("⚠\u{FE0F}\u{FE0F}\u{FE01}"),
        "⚠\u{FE0F}\u{FFFD}\u{FFFD}"
    );
    // After a letter, a digit, an emoji that is one already, or nothing.
    for (text, safe) in [
        ("a\u{FE0F}", "a\u{FFFD}"),
        ("1\u{FE0F}", "1\u{FFFD}"),
        ("✅\u{FE0F}", "✅\u{FFFD}"),
        ("\u{FE0F}", "\u{FFFD}"),
        ("⚠\n\u{FE0F}", "⚠\n\u{FFFD}"),
    ] {
        assert_eq!(make_safe(text), safe);
    }
}

fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
    ToolInvocation::new(
        tool,
        arguments,
        "call_1",
        CorrelationId::new(),
        TurnId::new(),
    )
}

#[test]
fn a_change_made_of_cleaned_characters_is_still_a_change() {
    // A tab is shown as a space. Compared after cleaning, this edit would
    // look like a line that stays, and the person would be told they had
    // seen the whole change.
    let parts = question_parts(&call(
        "edit_file",
        json!({"path": "Makefile", "old_string": "all:\n\tbuild\n", "new_string": "all:\n build\n"}),
    ));
    let change = parts.change.expect("a change");
    let rows: Vec<(ChangeKind, &str)> = change
        .rows
        .iter()
        .map(|row| (row.kind, row.text.as_str()))
        .collect();
    assert_eq!(
        rows,
        [
            (ChangeKind::Kept, "all:"),
            (ChangeKind::Removed, " build"),
            (ChangeKind::Added, " build"),
        ]
    );
    assert!(change.is_edit && !change.replaces_file);
}

#[test]
fn a_file_write_says_it_replaces_the_file() {
    let written = question_parts(&call(
        "write_file",
        json!({"path": "notes.txt", "content": "one\ntwo\n"}),
    ))
    .change
    .expect("a change");
    assert!(written.replaces_file && !written.is_edit);
    assert_eq!(written.rows.len(), 2);
    assert!(written.rows.iter().all(|row| row.kind == ChangeKind::Added));

    // Emptying a file has no rows to show, and still says what it does.
    let emptied = question_parts(&call(
        "write_file",
        json!({"path": "notes.txt", "content": ""}),
    ))
    .change
    .expect("a change");
    assert!(emptied.replaces_file);
    assert!(emptied.rows.is_empty());
}

#[test]
fn a_call_says_whether_all_of_it_is_shown() {
    let limits = Limits::default();
    let parts =
        |arguments: &serde_json::Value, extent| call_parts("t\nool", arguments, extent, &limits);

    let small = json!({"command": "ls"});
    for extent in [Extent::Short, Extent::Whole] {
        let shown = parts(&small, extent);
        assert_eq!((shown.showing, shown.long), (Showing::All, false));
        assert_eq!(shown.tool, "t ool");
        assert!(shown.fields[0].cut.is_none());
    }

    // Long, in a value, in a row and in the number of rows.
    let content: String = (1..=300).map(|n| format!("line {n}\n")).collect();
    for long in [
        json!({"command": "x".repeat(3_000)}),
        json!({"path": "a", "content": "x".repeat(500)}),
        json!({"path": "a", "content": content}),
    ] {
        let short = parts(&long, Extent::Short);
        assert_eq!((short.showing, short.long), (Showing::Shortened, true));
        let whole = parts(&long, Extent::Whole);
        assert_eq!((whole.showing, whole.long), (Showing::All, true));
        assert!(whole.fields.iter().all(|field| field.cut.is_none()));
        assert!(whole.change.is_none_or(|change| change.whole));
    }

    // Too long to show in full, whatever is asked. Never passed for whole.
    let huge = json!({"command": "x".repeat(200_000)});
    for extent in [Extent::Short, Extent::Whole] {
        let shown = parts(&huge, extent);
        assert_eq!(shown.showing, Showing::TooLong { bytes: 200_007 });
        let cut = shown.fields[0].cut.as_ref().expect("its two ends");
        assert_eq!((cut.hidden, cut.total), (198_000, 200_000));
        assert_eq!((cut.start.len(), cut.end.len()), (1_500, 500));
    }
}

#[test]
fn a_front_end_chooses_where_a_call_is_cut() {
    let content: String = (1..=300).map(|n| format!("line {n}\n")).collect();
    let mut limits = Limits::default();
    limits.rows = 3;
    limits.tail_rows = 1;
    limits.value_chars = 4;
    limits.value_tail_chars = 9; // More than there is room for.
    let shown = call_parts(
        "write_file",
        &json!({"path": "abcdefgh", "content": content}),
        Extent::Short,
        &limits,
    );
    let cut = shown.fields[0].cut.as_ref().expect("cut");
    assert_eq!((cut.start.as_str(), cut.end.as_str()), ("", "efgh"));

    let change = shown.change.expect("a change");
    let rows: Vec<&str> = change.rows.iter().map(|row| row.text.as_str()).collect();
    assert_eq!(
        rows,
        [
            "line 1",
            "line 2",
            "[... 297 of 300 lines not shown ...]",
            "line 300"
        ]
    );
    // The counts are of the change, not of the rows that are left.
    assert_eq!(
        (change.added, change.removed, change.left_out),
        (300, 0, 297)
    );
}

#[test]
fn a_change_that_cannot_be_seen_is_said_to_be_one() {
    let looks_the_same = |old: &str, new: &str| {
        question_parts(&call(
            "edit_file",
            json!({"path": "a", "old_string": old, "new_string": new}),
        ))
        .change
        .expect("a change")
        .looks_the_same
    };
    // A tab for a space, a space at the end, the last line break, one
    // unseen character for another, a no-break space.
    assert!(looks_the_same("\tbuild\n", " build\n"));
    assert!(looks_the_same("a\n", "a  \n"));
    assert!(looks_the_same("a", "a\n"));
    assert!(looks_the_same("a\u{200B}b\n", "a\u{3164}b\n"));
    assert!(looks_the_same("a b\n", "a\u{A0}b\n"));
    // These can be seen, or are no change of a line at all.
    assert!(!looks_the_same("  a\n", "    a\n"));
    assert!(!looks_the_same("ab\n", "a\u{200B}b\n"));
    assert!(!looks_the_same("a\nb\n", "b\na\n"));
    assert!(!looks_the_same("", "a\n"));
}
