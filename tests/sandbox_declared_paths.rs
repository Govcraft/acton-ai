//! End-to-end coverage for the sandbox's declared path lists.
//!
//! The hardened child's landlock ruleset grants the system directories,
//! `$TMPDIR` and the session root, and nothing else. A user-installed
//! toolchain — `uv` at `~/.local/bin`, a `cargo` shim, a pnpm store — is
//! therefore found by the shell on `PATH` and then refused by the kernel,
//! which surfaces as a bare `Permission denied` with no mention of landlock
//! anywhere in it.
//!
//! These tests pin both halves of that behaviour against the real kernel:
//! the refusal when nothing is declared, and the success once the operator
//! declares the directory. Each case probes the refusal first and skips
//! itself when the refusal does not happen, because a kernel without
//! landlock runs the child unconfined under `BestEffort` and there is then
//! no boundary to widen.

#![cfg(all(target_os = "linux", feature = "sandbox-hardening"))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::Duration;

use acton_ai::prelude::*;
use acton_ai::tools::sandbox::{
    HardeningMode, ProcessSandbox, ProcessSandboxConfig, ProcessSandboxFactory, Sandbox,
    SandboxFactory,
};
use serde_json::{json, Value};

fn acton_ai_binary() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_acton-ai"))
}

/// A hardened sandbox, configured by `customize`.
async fn hardened_sandbox(
    customize: impl FnOnce(ProcessSandboxConfig) -> ProcessSandboxConfig,
) -> Box<dyn Sandbox> {
    let config = customize(
        ProcessSandboxConfig::new()
            .with_timeout(Duration::from_millis(15_000))
            .with_hardening(HardeningMode::BestEffort),
    );
    ProcessSandboxFactory::with_exe(acton_ai_binary(), config)
        .expect("factory must build against the crate's own binary")
        .create()
        .await
        .expect("sandbox create")
}

/// Runs one shell command in the sandbox and returns the tool's response.
async fn run(sandbox: &dyn Sandbox, command: &str) -> Value {
    sandbox
        .execute("bash", json!({ "command": command }))
        .await
        .expect("the sandbox child must answer, whatever the command's fate")
}

fn succeeded(response: &Value) -> bool {
    response
        .get("success")
        .and_then(Value::as_bool)
        .expect("the bash tool always reports success")
}

fn stdout(response: &Value) -> String {
    response
        .get("stdout")
        .and_then(Value::as_str)
        .expect("the bash tool always reports stdout")
        .trim_end()
        .to_string()
}

/// Writes an executable script that announces itself, outside every
/// directory the built-in ruleset grants.
fn script_in(dir: &Path) -> std::path::PathBuf {
    let script = dir.join("announce");
    fs::write(&script, "#!/bin/sh\necho declared-and-running\n").expect("write script");
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).expect("chmod script");
    script
}

#[tokio::test]
async fn a_binary_outside_the_ruleset_is_refused_until_it_is_declared() {
    let dir = tempfile::tempdir().expect("tempdir");
    let script = script_in(dir.path());
    let command = script.display().to_string();

    let undeclared = hardened_sandbox(|cfg| cfg).await;
    let refused = run(undeclared.as_ref(), &command).await;
    if succeeded(&refused) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }
    assert_eq!(
        refused.get("exit_code").and_then(Value::as_i64),
        Some(126),
        "a shell reports a binary it may not execute as 126: {refused}"
    );

    let declared = hardened_sandbox(|cfg| cfg.with_read_exec_paths([dir.path()])).await;
    let allowed = run(declared.as_ref(), &command).await;
    assert!(
        succeeded(&allowed),
        "declaring the directory must make the same command run: {allowed}"
    );
    assert_eq!(stdout(&allowed), "declared-and-running");
}

#[tokio::test]
async fn a_directory_outside_the_ruleset_is_unwritable_until_it_is_declared() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = dir.path().join("cache-entry");
    let command = format!("touch {}", target.display());

    let undeclared = hardened_sandbox(|cfg| cfg).await;
    let refused = run(undeclared.as_ref(), &command).await;
    if succeeded(&refused) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }

    let declared = hardened_sandbox(|cfg| cfg.with_read_write_paths([dir.path()])).await;
    let allowed = run(declared.as_ref(), &command).await;
    assert!(
        succeeded(&allowed),
        "declaring the directory must make the write land: {allowed}"
    );
    assert!(target.exists(), "the file the child touched must be there");
}

/// The sandbox a runtime makes for its tools has the folders they also read.
#[tokio::test]
async fn a_command_reads_a_folder_the_tools_also_read_and_does_not_write_there() {
    // Returns at once here. A program says with it that it can be a child.
    acton_ai::tools::sandbox::process::runner::run_if_sandbox_child();
    let dir = tempfile::tempdir().expect("tempdir");
    let base = dir.path().canonicalize().expect("canonical");
    let (shop, client) = (base.join("shop"), base.join("client"));
    for folder in [&shop, &client] {
        fs::create_dir(folder).expect("a folder");
    }
    let page = client.join("page.ts");
    fs::write(&page, "words").expect("a page");
    let ai = ActonAI::builder()
        .app_name("also-reads")
        .provider(ProviderConfig::openai_compatible(
            "http://127.0.0.1:9",
            "unused",
        ))
        .workspace(&shop)
        .with_builtins()
        .with_process_sandbox_config(
            ProcessSandboxConfig::new().with_hardening(HardeningMode::BestEffort),
        )
        .tools_also_read(&client)
        .launch()
        .await
        .expect("it launches");
    let config = ai.sandbox_config().expect("a sandbox").clone();
    let sandbox = ProcessSandboxFactory::with_exe(acton_ai_binary(), config)
        .expect("the binary is there")
        .create()
        .await
        .expect("sandbox create");

    let probe = base.join("page.ts");
    fs::write(&probe, "beside").expect("a file beside them");
    if succeeded(&run(sandbox.as_ref(), &format!("cat {}", probe.display())).await) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }
    let read = run(sandbox.as_ref(), &format!("cat {}", page.display())).await;
    assert_eq!(stdout(&read), "words");
    let new = client.join("new.ts");
    for command in [
        format!("touch {}", new.display()),
        format!("echo other > {}", page.display()),
        format!("rm {}", page.display()),
    ] {
        let refused = run(sandbox.as_ref(), &command).await;
        assert!(!succeeded(&refused), "{command}: {refused}");
    }
    assert!(!new.exists());
    assert_eq!(fs::read_to_string(&page).expect("still there"), "words");
    ai.shutdown().await.expect("it stops");
}

/// A path list the operator got wrong should fail as a configuration error
/// at startup, not as an unexplained denial three tool calls later.
#[test]
fn a_relative_declared_path_is_refused_before_any_child_is_spawned() {
    let config = ProcessSandboxConfig::new().with_read_exec_paths(["relative/bin"]);
    let err = ProcessSandboxFactory::with_exe(acton_ai_binary(), config)
        .expect_err("the factory validates the config it is handed");
    assert!(
        err.to_string().contains("absolute"),
        "the operator must be told what is wrong with it, got: {err}"
    );
}

/// A declared directory that does not exist narrows the ruleset rather than
/// widening it, so it is a warning and not a startup failure — including
/// under `Enforce`, which must not abort a deployment over a cache directory
/// its tools have not created yet.
#[tokio::test]
async fn a_missing_declared_path_does_not_abort_the_child() {
    let config = ProcessSandboxConfig::new()
        .with_timeout(Duration::from_millis(15_000))
        .with_hardening(HardeningMode::Enforce)
        .with_read_exec_paths(["/nonexistent/toolchain/bin"]);
    let sandbox = ProcessSandbox::new(acton_ai_binary(), config);

    let response = run(&sandbox, "echo still-here").await;
    assert!(succeeded(&response), "the child must still run: {response}");
    assert_eq!(stdout(&response), "still-here");
}

/// Opening a file for writing is one way to empty it. Asking the kernel to
/// truncate it by name is another, and it needs no open at all, so the
/// ruleset has to refuse that as well.
#[tokio::test]
async fn a_file_outside_the_ruleset_cannot_be_truncated() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = dir.path().join("keep-me");
    fs::write(&target, "do not empty this").expect("write the file");

    let sandbox = hardened_sandbox(|cfg| cfg).await;
    let probe = run(
        sandbox.as_ref(),
        &format!("touch {}", dir.path().join("probe").display()),
    )
    .await;
    if succeeded(&probe) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }
    let perl = run(sandbox.as_ref(), "perl -e 'exit 0'").await;
    if !succeeded(&perl) {
        eprintln!("skipping: no perl to call truncate(2) with");
        return;
    }

    let truncate = format!(
        "perl -e 'truncate($ARGV[0], 0) or exit 1' {}",
        target.display()
    );
    let response = run(sandbox.as_ref(), &truncate).await;

    assert_eq!(
        fs::read_to_string(&target).expect("the file is still there"),
        "do not empty this",
        "a sandboxed command emptied a file outside its directories: {response}"
    );
    assert!(!succeeded(&response), "{response}");
}

/// A home folder as the sandbox meets it when a session is started there:
/// a sign-in kept under `.config`, and a link that leads back above it.
fn home_with_a_sign_in() -> (tempfile::TempDir, std::path::PathBuf) {
    let home = tempfile::tempdir().expect("tempdir");
    let kept = home.path().join(".config/acton-ai/chatgpt");
    fs::create_dir_all(&kept).expect("the credential folder");
    fs::write(kept.join("account.json"), "the-refresh-token").expect("a credential");
    fs::create_dir_all(home.path().join(".config/other")).expect("a neighbour");
    fs::write(home.path().join(".config/other/settings"), "plain").expect("a neighbour's file");
    fs::create_dir(home.path().join("work")).expect("a project");
    fs::write(home.path().join("notes.txt"), "notes").expect("a file in the home folder");
    std::os::unix::fs::symlink(home.path().join(".config"), home.path().join("cfg"))
        .expect("a link to the folder above the sign-in");
    (home, kept)
}

/// Landlock can only allow. A folder kept out of one that is granted is
/// left out by granting everything beside the way down to it.
#[tokio::test]
async fn a_kept_out_folder_is_not_reached_inside_a_granted_one() {
    let (home, kept) = home_with_a_sign_in();
    let at = |path: &str| home.path().join(path).display().to_string();

    let unconfined = hardened_sandbox(|cfg| cfg).await;
    let probe = run(unconfined.as_ref(), &format!("cat {}", at("notes.txt"))).await;
    if succeeded(&probe) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }

    let sandbox = hardened_sandbox(|cfg| {
        cfg.with_read_write_paths([home.path()])
            .with_kept_out_paths([kept.clone()])
    })
    .await;
    let ok = |command: String| {
        let sandbox = &sandbox;
        async move { run(sandbox.as_ref(), &command).await }
    };

    // What lies beside the sign-in works as before.
    let notes = ok(format!("cat {}", at("notes.txt"))).await;
    assert_eq!(stdout(&notes), "notes", "{notes}");
    let neighbour = ok(format!("cat {}", at(".config/other/settings"))).await;
    assert_eq!(stdout(&neighbour), "plain", "{neighbour}");
    let made = ok(format!(
        "echo hi > {} && cat {}",
        at("work/new"),
        at("work/new")
    ))
    .await;
    assert_eq!(stdout(&made), "hi", "{made}");

    // The sign-in does not, by its path, by a link that was there, by a
    // link the command makes, or by moving it somewhere allowed.
    for command in [
        format!("cat {}", at(".config/acton-ai/chatgpt/account.json")),
        format!("ls {}", at(".config/acton-ai/chatgpt")),
        format!("cat {}", at("cfg/acton-ai/chatgpt/account.json")),
        format!(
            "ln -s {} {} && cat {}",
            at(".config/acton-ai/chatgpt"),
            at("work/way-in"),
            at("work/way-in/account.json")
        ),
        format!(
            "ln {} {} && cat {}",
            at(".config/acton-ai/chatgpt/account.json"),
            at("work/hard"),
            at("work/hard")
        ),
        format!(
            "mv {} {} && cat {}",
            at(".config/acton-ai/chatgpt"),
            at("work/moved"),
            at("work/moved/account.json")
        ),
        format!(
            "mv {} {} && cat {}",
            at(".config"),
            at("work/config"),
            at("work/config/acton-ai/chatgpt/account.json")
        ),
        format!(
            "echo gone > {}",
            at(".config/acton-ai/chatgpt/account.json")
        ),
    ] {
        let response = ok(command.clone()).await;
        assert!(!succeeded(&response), "`{command}` got through: {response}");
        assert!(
            !response.to_string().contains("the-refresh-token"),
            "`{command}` read the sign-in: {response}"
        );
    }
    assert_eq!(
        fs::read_to_string(kept.join("account.json")).expect("still there"),
        "the-refresh-token"
    );

    // The cost: nothing new directly in a folder on the way down.
    let new_in_home = ok(format!("touch {}", at("new-file"))).await;
    assert!(!succeeded(&new_in_home), "{new_in_home}");
}

/// A sign-in can be made while a chat is open. Each command gets its own
/// rules, so the folder is closed to the first one after that, and until
/// then a folder that is not there costs nothing.
#[tokio::test]
async fn a_kept_out_folder_made_later_is_closed_to_the_next_command() {
    let home = tempfile::tempdir().expect("a home folder");
    let home_path = home.path().canonicalize().expect("canonical");
    let kept = home_path.join(".config/acton-ai/chatgpt");
    let sandbox = hardened_sandbox(|cfg| {
        cfg.with_read_write_paths([home_path.clone()])
            .with_kept_out_paths([kept.clone()])
    })
    .await;
    let unconfined = hardened_sandbox(|cfg| cfg).await;
    fs::write(home_path.join("notes.txt"), "notes").expect("a file");
    let notes = format!("cat {}", home_path.join("notes.txt").display());
    if succeeded(&run(unconfined.as_ref(), &notes).await) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }

    let before = run(
        sandbox.as_ref(),
        &format!("echo new > {}", home_path.join("new").display()),
    )
    .await;
    assert!(succeeded(&before), "{before}");

    fs::create_dir_all(&kept).expect("someone signs in");
    fs::write(kept.join("account.json"), "the-refresh-token").expect("a credential");

    let after = run(
        sandbox.as_ref(),
        &format!("cat {}", kept.join("account.json").display()),
    )
    .await;
    assert!(!succeeded(&after), "{after}");
    assert!(!after.to_string().contains("the-refresh-token"), "{after}");
}

/// The folder itself, or one inside it, is never granted.
#[tokio::test]
async fn a_granted_folder_inside_a_kept_out_one_grants_nothing() {
    let (home, kept) = home_with_a_sign_in();
    let sandbox = hardened_sandbox(|cfg| {
        cfg.with_read_write_paths([kept.clone()])
            .with_kept_out_paths([home.path().join(".config")])
    })
    .await;
    let unconfined = hardened_sandbox(|cfg| cfg).await;
    let probe = run(
        unconfined.as_ref(),
        &format!("cat {}", home.path().join("notes.txt").display()),
    )
    .await;
    if succeeded(&probe) {
        eprintln!("skipping: this kernel does not enforce landlock, so nothing is confined");
        return;
    }

    let response = run(
        sandbox.as_ref(),
        &format!("cat {}", kept.join("account.json").display()),
    )
    .await;
    assert!(!succeeded(&response), "{response}");
}

/// A home folder is large. Every entry beside the way down to the sign-in
/// becomes a rule, for every command.
#[tokio::test]
async fn a_home_folder_with_thousands_of_entries_still_starts_a_command() {
    let (home, kept) = home_with_a_sign_in();
    for n in 0..5_000 {
        fs::write(home.path().join(format!("file-{n}")), "x").expect("an entry");
    }
    let whole = hardened_sandbox(|cfg| cfg.with_read_write_paths([home.path()])).await;
    let split = hardened_sandbox(|cfg| {
        cfg.with_read_write_paths([home.path()])
            .with_kept_out_paths([kept.clone()])
    })
    .await;
    let command = format!("cat {}", home.path().join("file-4999").display());

    let started = std::time::Instant::now();
    let plain = run(whole.as_ref(), &command).await;
    let plain_took = started.elapsed();
    let started = std::time::Instant::now();
    let beside = run(split.as_ref(), &command).await;
    let split_took = started.elapsed();

    eprintln!("5,000 entries: {plain_took:?} whole, {split_took:?} entry by entry");
    assert!(succeeded(&plain), "{plain}");
    assert_eq!(stdout(&beside), "x", "{beside}");
}
