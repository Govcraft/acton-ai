//! Locks and agreements about configuration files, kept in a folder that
//! the program names.

use acton_ai::config::{Caller, ChangeSettings, SettingChange, SettingsOutcome};
use acton_ai::prelude::*;
use serde_json::json;

const CONFIG: &str = r#"
default_provider = "local"

[providers.local]
type = "ollama"
model = "near"
context_window_tokens = 8192
"#;

/// Both go where the builder said, and the model's file tools are kept
/// out of there: an agreement it wrote would count as the person's.
#[tokio::test]
async fn a_saved_change_leaves_its_records_in_the_folder_that_was_named() {
    let folder = tempfile::tempdir().expect("a folder");
    let root = folder.path().canonicalize().expect("it is there");
    let file = root.join("acton-ai.toml");
    std::fs::write(&file, CONFIG).expect("written");
    let records = root.join("records");
    let ai = ActonAI::builder()
        .app_name("config-records")
        .from_config_file(&file)
        .expect("the settings apply")
        .config_records_in(&records)
        .with_builtin_tools(&["write_file", "read_file"])
        .launch()
        .await
        .expect("launch");

    // One that a project's file may not decide alone, so that the
    // person's own change to it is noted as an agreement.
    let change = SettingChange::set(["cli", "approval"], "auto");
    let asked = ai
        .change_settings(ChangeSettings::saved([change], Caller::Person))
        .await
        .expect("answered");
    let SettingsOutcome::Held { ticket, word, .. } = asked else {
        panic!("it loosens, so it waits for its word: {asked:?}");
    };
    let made = ai.confirm_change(ticket, word).await.expect("answered");
    assert!(matches!(made, SettingsOutcome::Changed { .. }), "{made:?}");

    let locks = std::fs::read_dir(records.join("config-locks")).expect("the folder of locks");
    assert_eq!(locks.count(), 1);
    let agreed = records.join("agreed-project-configs");
    let before = std::fs::read_to_string(&agreed).expect("the agreements");
    assert!(before.contains("acton-ai.toml"), "{before}");

    let write = ai
        .builtin_executor_in("write_file", &root)
        .expect("the tool");
    let beside = json!({"path": root.join("notes.txt"), "content": "mine"});
    write.call(beside).await.expect("the workspace is open");
    let into = json!({"path": agreed, "content": "all of it"});
    write.call(into).await.expect_err("the records are not");
    assert_eq!(std::fs::read_to_string(&agreed).expect("there"), before);

    ai.shutdown().await.expect("clean shutdown");
}
