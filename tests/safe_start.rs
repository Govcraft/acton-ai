//! `ActonAIBuilder::safe_start`: what it closes, what it asks about, and
//! what `ActonAI::safeguards` says of it.
//!
//! The sandbox is off here, because a test program cannot serve as its
//! child. `tests/cli_trust.rs` runs the same through the real binary with
//! the sandbox on.
mod mock_llm;

use acton_ai::approval::desk::Approvals;
use acton_ai::config::{from_str, ActonAIConfig, ApprovalMode};
use acton_ai::error::ActonAIError;
use acton_ai::policy::{ApprovalDecision, ToolInvocation};
use acton_ai::prelude::*;
use acton_ai::safe_defaults::{ApprovalInForce, Confinement, SafeStart};
use acton_ai::types::{CorrelationId, TurnId};
use mock_llm::MockServer;
use serde_json::{json, Value};
use std::path::PathBuf;

/// A folder the tools work in, as it really is, and one in it where a
/// sign-in would be kept. Nobody has signed in.
fn home() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let home = tempfile::tempdir().expect("a home folder");
    let path = home.path().canonicalize().expect("canonical");
    let sign_in = path.join("config/my-app/chatgpt");
    (home, path, sign_in)
}

fn unsandboxed(more: &str) -> ActonAIConfig {
    from_str(&format!("[sandbox]\nenabled = false\n{more}")).expect("the config parses")
}

async fn started(config: ActonAIConfig, start: SafeStart) -> Result<ActonAI, ActonAIError> {
    let server = MockServer::start(Vec::new()).await;
    ActonAI::builder()
        .app_name("my-app")
        .provider(ProviderConfig::openai_compatible(server.base_url(), "mock"))
        .safe_start(config, start)?
        .launch()
        .await
}

async fn call(ai: &ActonAI, tool: &str, arguments: Value) -> Result<Value, String> {
    ai.builtin_executor_in(tool, ai.workspace().expect("a folder"))
        .expect("the tool is offered")
        .call(arguments)
        .await
        .map_err(|error| error.to_string())
}

async fn yes(_: ToolInvocation) -> ApprovalDecision {
    ApprovalDecision::Approve
}

#[tokio::test]
async fn the_file_tools_keep_to_what_is_left_open() {
    let (_home, home, sign_in) = home();
    let (own, settings, plain) = (
        home.join("app/chats.db"),
        home.join("my.toml"),
        home.join("a"),
    );
    std::fs::create_dir_all(&sign_in).unwrap();
    std::fs::create_dir(home.join("app")).unwrap();
    let token = sign_in.join("account.json");
    for file in [&token, &own, &settings, &plain] {
        std::fs::write(file, "words").unwrap();
    }
    let start = SafeStart::new(&home)
        .ask(yes)
        .sign_in(&sign_in)
        .own_files(home.join("app"))
        .settings_file(&settings);
    let ai = started(unsandboxed(""), start).await.expect("it starts");

    for (file, reads, writes) in [
        (&token, false, false),
        (&own, false, false),
        (&settings, true, false),
        (&plain, true, true),
    ] {
        let read = call(&ai, "read_file", json!({"path": file})).await;
        assert_eq!(read.is_ok(), reads, "{}: {read:?}", file.display());
        let edit = json!({"path": file, "old_string": "words", "new_string": "others"});
        let edit = call(&ai, "edit_file", edit).await;
        assert_eq!(edit.is_ok(), writes, "{}: {edit:?}", file.display());
        let write = call(&ai, "write_file", json!({"path": file, "content": "new"})).await;
        assert_eq!(write.is_ok(), writes, "{}: {write:?}", file.display());
    }
    // A model that is refused knows what to do instead.
    let refused = call(&ai, "write_file", json!({"path": settings, "content": ""})).await;
    assert!(refused
        .unwrap_err()
        .contains("tell the person what to change"));

    let held = ai.safeguards();
    assert!(held.closed.contains(&sign_in), "{held:?}");
    assert!(held.shielded.contains(&home.join("app")), "{held:?}");
    assert!(held.unwritable.contains(&settings), "{held:?}");
    assert_eq!(held.confinement, Confinement::None);
    ai.shutdown().await.unwrap();
}

/// An "always" for the shell must not outlive a sign-in made after it.
#[tokio::test]
async fn a_sign_in_still_to_come_counts_where_a_person_is_asked() {
    let (_home, home, sign_in) = home();
    let start = || SafeStart::new(&home).sign_in(&sign_in);
    let listed = "[tool_policy]\nallow = [\"bash\"]\n";
    for (what, start, config, each_time) in [
        ("a person is asked", start().ask(yes), "", true),
        ("nobody is there", start().ask(yes).unattended(), "", false),
        ("nothing is asked", start().approve_everything(), "", false),
        ("a list answers", start().ask(yes), listed, false),
    ] {
        let ai = started(unsandboxed(config), start).await.expect(what);
        let held = ai.safeguards();
        assert_eq!(held.shell_each_time, each_time, "{what}: {held:?}");
        assert_eq!(!held.notices.is_empty(), each_time, "{what}: {held:?}");
        ai.shutdown().await.unwrap();
    }

    // Once it is there, a run that asks nobody does not start.
    std::fs::create_dir_all(&sign_in).unwrap();
    for (what, start, config) in [
        ("nothing is asked", start().approve_everything(), ""),
        ("a list answers", start().ask(yes), listed),
    ] {
        let refused = started(unsandboxed(config), start).await;
        let refused = refused
            .err()
            .unwrap_or_else(|| panic!("{what}: it started"));
        assert!(refused.to_string().contains("where a sign-in"), "{refused}");
    }
    let ai = started(unsandboxed(""), start().ask(yes)).await.unwrap();
    assert!(ai.safeguards().shell_each_time);
    ai.shutdown().await.unwrap();
}

/// The application makes no promise and passes no message on.
#[tokio::test]
async fn the_desk_is_held_to_asking_about_each_command() {
    let (_home, home, sign_in) = home();
    std::fs::create_dir_all(&sign_in).unwrap();
    let approvals = Approvals::as_configured();
    let start = SafeStart::new(&home)
        .ask_through(&approvals)
        .follow_auto()
        .sign_in(&sign_in);
    let ai = started(unsandboxed("[cli]\napproval = \"auto\"\n"), start)
        .await
        .expect("it starts");

    let decide = |tool: &str, arguments: Value| {
        approvals.decide(ToolInvocation::new(
            tool,
            arguments,
            "call_1",
            CorrelationId::new(),
            TurnId::new(),
        ))
    };
    let file = decide("write_file", json!({"path": "a", "content": ""})).await;
    assert_eq!(file, ApprovalDecision::Approve, "the mode is auto");
    let shell = decide("bash", json!({"command": "ls"})).await;
    assert!(
        matches!(shell, ApprovalDecision::Deny { .. }),
        "nobody is there to ask: {shell:?}"
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn auto_in_a_file_is_followed_only_by_an_application_that_says_so() {
    let (_home, home, _) = home();
    for (follows, mode) in [(false, ApprovalMode::Ask), (true, ApprovalMode::Auto)] {
        let approvals = Approvals::as_configured();
        let mut start = SafeStart::new(&home).ask_through(&approvals);
        if follows {
            start = start.follow_auto();
        }
        let config = unsandboxed("[cli]\napproval = \"auto\"\n");
        let ai = started(config, start).await.expect("it starts");
        assert_eq!(ai.approvals().unwrap().mode().await, Some(mode));
        ai.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn an_applications_own_folder_never_closes_the_one_the_person_works_in() {
    let (_home, home, _) = home();
    let project = home.join("app/project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(project.join("a"), "words").unwrap();
    let start = SafeStart::new(&project)
        .own_files(home.join("app"))
        .own_files(project.join("chats.db"));
    let ai = started(unsandboxed(""), start).await.expect("it starts");

    let read = call(&ai, "read_file", json!({"path": project.join("a")})).await;
    assert!(read.is_ok(), "{read:?}");
    let held = ai.safeguards();
    assert_eq!(held.left_open, [home.join("app")]);
    assert!(held.shielded.contains(&project.join("chats.db")));
    assert!(
        held.notices[0].contains("keeps its own files in"),
        "{held:?}"
    );
    ai.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_start_without_tools_leaves_out_everything_that_is_about_them() {
    let config = from_str(
        "[mcp_servers.gone]\ncommand = \"/not/a/program\"\n\
         [skills]\npaths = [\"/not/a/folder\"]\n\
         [tool_policy]\nallow = [\"bash\"]\n",
    )
    .expect("the config parses");
    let ai = started(config, SafeStart::without_tools())
        .await
        .expect("nothing that is about tools can fail it");
    assert!(!ai.has_builtins());
    assert!(ai.mcp().is_none());
    assert_eq!(ai.approval_in_force(), ApprovalInForce::NotAsked);
    ai.shutdown().await.unwrap();
}

/// Several runtimes in one run: each launch looks again.
#[tokio::test]
async fn the_next_start_sees_a_sign_in_made_since_the_last() {
    let (_home, home, sign_in) = home();
    let launch = || {
        started(
            unsandboxed(""),
            SafeStart::new(&home).unattended().sign_in(&sign_in),
        )
    };

    let first = launch().await.expect("it starts");
    assert!(!first.safeguards().shell_each_time);
    std::fs::create_dir_all(&sign_in).unwrap();
    let second = launch().await.expect("beside the first");
    assert!(second.safeguards().shell_each_time);

    first.shutdown().await.unwrap();
    second.shutdown().await.unwrap();
}

/// A folder of the application's own that stays open for the tools to work
/// in opens nothing else that is in it.
#[tokio::test]
async fn an_own_folder_that_stays_open_keeps_the_sign_in_and_the_settings_closed() {
    let (_home, home, _) = home();
    let (sign_in, settings) = (home.join("chatgpt"), home.join("config.toml"));
    std::fs::create_dir(&sign_in).unwrap();
    let token = sign_in.join("account.json");
    for file in [&token, &settings] {
        std::fs::write(file, "words").unwrap();
    }
    for folder in [&home, &sign_in] {
        let start = SafeStart::new(folder)
            .own_files(&home)
            .sign_in(&sign_in)
            .settings_file(&settings);
        let ai = started(unsandboxed(""), start).await.expect("it starts");
        assert_eq!(ai.safeguards().left_open, std::slice::from_ref(&home));
        for file in [&token, &settings] {
            let write = json!({"path": file, "content": "new"});
            assert!(call(&ai, "write_file", write).await.is_err());
        }
        assert!(call(&ai, "read_file", json!({"path": token}))
            .await
            .is_err());
        ai.shutdown().await.unwrap();
    }
}
