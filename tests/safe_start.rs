//! `ActonAIBuilder::safe_start`: what it closes, what it asks about, and
//! what `ActonAI::safeguards` says of it.
//!
//! The sandbox is off here, because a test program cannot serve as its
//! child. `tests/cli_trust.rs` runs the same through the real binary with
//! the sandbox on.
mod mock_llm;

use acton_ai::approval::desk::Approvals;
use acton_ai::config::{
    from_str, ActonAIConfig, ApprovalMode, Caller, ChangeSettings, ConfigReloaded, SettingChange,
    SettingsOutcome,
};
use acton_ai::error::ActonAIError;
use acton_ai::policy::{ApprovalDecision, ToolInvocation};
use acton_ai::prelude::*;
use acton_ai::safe_defaults::{ApprovalInForce, Confinement, SafeStart};
use acton_ai::skills::SkillFolders;
use acton_ai::types::{CorrelationId, TurnId};
use mock_llm::MockServer;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::sync::mpsc;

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
    let theirs = [
        acton_ai::agents::own_folder(),
        acton_ai::projects::own_folder(),
    ];
    for folder in theirs.into_iter().flatten() {
        assert!(held.unwritable.contains(&folder), "{held:?}");
    }
    assert_eq!(held.confinement, Confinement::None);
    ai.shutdown().await.unwrap();
}

/// A second repository, say. What is closed in the workspace is closed
/// there too.
#[tokio::test]
async fn the_tools_read_another_folder_and_change_nothing_in_it() {
    let (_home, home, sign_in) = home();
    let (shop, client) = (home.join("shop"), home.join("client"));
    for folder in [&shop, &client.join("src"), &client.join("own"), &sign_in] {
        std::fs::create_dir_all(folder).unwrap();
    }
    let (page, secret) = (client.join("src/page.ts"), client.join(".env"));
    let (own, token) = (client.join("own/chats.db"), sign_in.join("account.json"));
    let beside = home.join("beside.txt");
    for file in [&page, &secret, &own, &token, &beside] {
        std::fs::write(file, "words").unwrap();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(&beside, client.join("link.txt")).unwrap();
    let start = SafeStart::new(&shop)
        .ask(yes)
        .sign_in(&sign_in)
        .own_files(client.join("own"))
        .also_reads(&client)
        .also_reads(home.join("moved-away"));
    let ai = started(unsandboxed(""), start).await.expect("it starts");
    assert_eq!(ai.safeguards().also_read, std::slice::from_ref(&client));

    let read = call(&ai, "read_file", json!({"path": page})).await;
    assert!(read.expect("it reads")["content"]
        .to_string()
        .contains("words"));
    for (tool, asked) in [
        ("list_directory", json!({"path": client})),
        ("glob", json!({"pattern": "**/*.ts", "path": client})),
        ("grep", json!({"pattern": "words", "path": client})),
    ] {
        let found = call(&ai, tool, asked).await.expect("it looks").to_string();
        assert!(found.contains(if tool == "list_directory" {
            "src"
        } else {
            "page.ts"
        }));
        assert!(
            !found.contains("chats.db") && !found.contains("beside"),
            "{found}"
        );
    }
    for file in [&secret, &own, &token, &beside, &client.join("link.txt")] {
        let read = call(&ai, "read_file", json!({"path": file})).await;
        assert!(read.is_err(), "{}: {read:?}", file.display());
    }

    let new = client.join("new.ts");
    let refused = call(&ai, "write_file", json!({"path": new, "content": "new"})).await;
    let refused = refused.unwrap_err();
    // It says where the tool may write.
    assert!(refused.contains(&shop.display().to_string()), "{refused}");
    let edit = json!({"path": page, "old_string": "words", "new_string": "others"});
    assert!(call(&ai, "edit_file", edit).await.is_err());
    assert!(!new.exists());
    assert_eq!(std::fs::read_to_string(&page).unwrap(), "words");
    ai.shutdown().await.unwrap();
}

/// Also where an application says itself which folder the skills are in.
#[tokio::test]
async fn the_file_tools_leave_the_skills_a_runtime_reads_as_they_are() {
    let (_home, home, _) = home();
    let skills = home.join("my-skills");
    let one = skills.join("deploy");
    std::fs::create_dir_all(&one).unwrap();
    for (folder, works) in [(&home, false), (&skills, false), (&one, true)] {
        let server = MockServer::start(Vec::new()).await;
        let ai = ActonAI::builder()
            .app_name("my-app")
            .provider(ProviderConfig::openai_compatible(server.base_url(), "mock"))
            .skill_folders(SkillFolders::new().with_own_in(&skills))
            .workspace(folder)
            .with_builtins()
            .launch()
            .await
            .expect("it starts");
        let write = json!({"path": one.join("new.md"), "content": "new"});
        let write = call(&ai, "write_file", write).await;
        assert_eq!(write.is_ok(), works, "{}: {write:?}", folder.display());
        ai.shutdown().await.unwrap();
    }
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
        // Other notices depend on whether whoever runs this has signed in.
        let folder = sign_in.display().to_string();
        let told = held.notices.iter().any(|notice| notice.contains(&folder));
        assert_eq!(told, each_time, "{what}: {held:?}");
        ai.shutdown().await.unwrap();
    }

    // Once it is there, a run that asks nobody does not start.
    std::fs::create_dir_all(&sign_in).unwrap();
    // A list counts also under a "deny", which the person can take back
    // while the runtime runs.
    let denied = format!("[cli]\napproval = \"deny\"\n{listed}");
    let desk = || start().ask_through(&Approvals::as_configured());
    for (what, start, config) in [
        ("nothing is asked", start().approve_everything(), ""),
        ("a list answers", start().ask(yes), listed),
        ("a list under a deny", start().ask(yes), &denied),
        ("a list under a deny, with a desk", desk(), &denied),
        ("the same, followed", desk().follow_auto(), &denied),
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

/// They are the settings of the runtimes beside it, whose tools go by them.
#[tokio::test]
async fn a_start_to_share_says_how_the_others_run() {
    let toml = "[sandbox]\nenabled = false\n\
                [mcp_servers.gone]\ncommand = \"/not/a/program\"\n\
                [skills]\npaths = [\"/not/a/folder\"]\n\
                [tool_policy]\ndeny = [\"web_fetch\"]\n";
    let home = started(from_str(toml).expect("it parses"), SafeStart::to_share())
        .await
        .expect("nothing that is about tools can fail it");
    assert!(!home.has_builtins());
    assert!(home.mcp().is_none());

    let folder = tempfile::tempdir().expect("a folder");
    let server = MockServer::start(Vec::new()).await;
    let ai = ActonAI::builder()
        .app_name("my-app")
        .provider(ProviderConfig::openai_compatible(server.base_url(), "mock"))
        .safe_start(unsandboxed(""), SafeStart::new(folder.path()).ask(yes))
        .expect("the config applies")
        .beside(&home)
        .launch()
        .await
        .expect("it starts");
    for one in [&home, &ai] {
        let list = one.list_settings().await.expect("the keeper answers");
        let sandbox = list.get("sandbox.enabled").expect("it is listed");
        assert_eq!(sandbox.value, Some(toml::Value::Boolean(false)));
    }
    ai.shutdown().await.unwrap();
    home.shutdown().await.unwrap();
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

/// Passes on what the configuration keeper says about its file.
#[acton_actor]
struct AtTheFile {
    heard: Option<mpsc::UnboundedSender<ConfigReloaded>>,
}

/// What the start said of the shell holds while the runtime lives. A
/// "deny" that a person takes back lets the tools that a job lists run, and
/// not the shell. One that is taken out of the file waits for the person.
#[tokio::test]
async fn a_mode_changed_later_never_lets_a_listed_shell_run_unasked() {
    let (_home, home, sign_in) = home();
    std::fs::create_dir_all(&sign_in).unwrap();
    let file = home.join("settings.toml");
    for mode in ["ask", "auto"] {
        let server = MockServer::start(Vec::new()).await;
        let text = |mode: &str| {
            let provider = server.provider_toml("mock", "mock");
            format!("{provider}\n[sandbox]\nenabled = false\n[cli]\napproval = \"{mode}\"\n")
        };
        std::fs::write(&file, text("deny")).unwrap();
        let approvals = Approvals::refusing_by_default(["bash", "write_file"]);
        let start = SafeStart::new(&home)
            .ask_through(&approvals)
            .follow_auto()
            .sign_in(&sign_in);
        let ai = ActonAI::builder()
            .app_name("my-app")
            .safe_start(from_str(&text("deny")).unwrap(), start)
            .unwrap()
            .config_file(&file)
            .launch()
            .await
            .expect("nothing runs unasked");
        assert!(ai.safeguards().shell_each_time, "{mode}");
        let (heard, mut hears) = mpsc::unbounded_channel();
        let mut listener = ai.runtime().clone().new_actor::<AtTheFile>();
        listener.model.heard = Some(heard);
        listener.mutate_on_sync::<ConfigReloaded>(|actor, envelope| {
            if let Some(heard) = &actor.model.heard {
                let _ = heard.send(envelope.message().clone());
            }
        });
        listener.handle().subscribe::<ConfigReloaded>().await;
        let listener = listener.start().await;
        let decide = |tool: &str, arguments: Value| {
            approvals.decide(ToolInvocation::new(
                tool,
                arguments,
                "call_1",
                CorrelationId::new(),
                TurnId::new(),
            ))
        };
        let file_tool = || decide("write_file", json!({"path": "a", "content": ""}));
        let shell = || decide("bash", json!({"command": "ls"}));
        std::fs::write(&file, text(mode)).unwrap();
        let read = hears.recv().await.expect("the file is followed");
        assert_eq!(read.held[0].key, ["cli", "approval"], "{read:?}");
        for refused in [file_tool().await, shell().await] {
            assert!(matches!(refused, ApprovalDecision::Deny { .. }), "{mode}");
        }

        let change = SettingChange::set(["cli", "approval"], mode);
        let change = ChangeSettings::for_this_run([change], Caller::Person);
        let held = ai.change_settings(change).await.expect("answered");
        let SettingsOutcome::Held { ticket, word, .. } = held else {
            panic!("{mode}: a loosening waits for its word: {held:?}");
        };
        ai.confirm_change(ticket, word).await.expect("answered");
        ai.runtime().broker().ask(FlushBroadcasts).await.unwrap();

        let listed = file_tool().await;
        assert_eq!(listed, ApprovalDecision::Approve, "{mode}: it changed");
        let refused = shell().await;
        assert!(matches!(refused, ApprovalDecision::Deny { .. }), "{mode}");
        listener.stop().await.unwrap();
        ai.shutdown().await.unwrap();
    }
}
