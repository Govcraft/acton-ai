//! Changing a configuration file that a person wrote.
//!
//! The file is theirs: its comments, its order and its spacing say things
//! the values do not. A change made here touches the one key it is about
//! and leaves every other byte as it was. It is checked before anything is
//! written, by reading the changed text the way a launch would, so a change
//! can never leave behind a file the next run refuses to load. The new text
//! replaces the old in one step, so a crash halfway leaves the old file.
//!
//! This is the one place the CLI edits an existing configuration file.
//! `init` and the guided first run create a file that is not there yet;
//! everything that changes one afterwards comes through [`apply`].

use std::path::{Path, PathBuf};

use toml_edit::{DocumentMut, Item, Table, Value};

use crate::cli::error::CliError;

/// One change to one key.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Edit {
    /// The key's path, one segment per table: `["cli", "approval"]`.
    pub(crate) key: Vec<String>,
    pub(crate) change: Change,
}

/// What happens to the key.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Change {
    /// The key gets this value, and is added when the file lacks it.
    Set(toml::Value),
    /// The key is taken out, so its default applies again. A table the
    /// removal leaves empty goes with it: an empty `[sandbox]` section is
    /// not the same as none.
    Remove,
}

impl Edit {
    pub(crate) fn set<K: Into<String>>(
        key: impl IntoIterator<Item = K>,
        value: impl Into<toml::Value>,
    ) -> Self {
        Self {
            key: key.into_iter().map(Into::into).collect(),
            change: Change::Set(value.into()),
        }
    }

    pub(crate) fn remove<K: Into<String>>(key: impl IntoIterator<Item = K>) -> Self {
        Self {
            key: key.into_iter().map(Into::into).collect(),
            change: Change::Remove,
        }
    }
}

/// The file a saved setting goes to.
///
/// The CLI reads one configuration file per run, so a saved setting belongs
/// in that one: a change written anywhere else would not be read back. With
/// no file at all, the person's own is created.
///
/// # Errors
///
/// Fails when there is no file and the platform has no place for one.
pub(crate) fn target(loaded: Option<&Path>) -> Result<PathBuf, CliError> {
    match loaded {
        Some(path) => Ok(path.to_path_buf()),
        None => crate::cli::commands::init::target_path(true),
    }
}

/// Makes `edits` to the file at `path`, creating it when it is not there.
///
/// # Errors
///
/// Fails, with the file untouched, when it cannot be read or parsed, when
/// an edit does not fit what is there (a key under something that is not a
/// table), when the result would not load as a configuration, or when it
/// cannot be written.
pub(crate) fn apply(path: &Path, edits: &[Edit]) -> Result<(), CliError> {
    // A file reached through a link is changed where it lives. Replacing
    // the link with a file would quietly detach it from whatever keeps the
    // person's dotfiles.
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    // Held from the read to the write. Two chats that save at the same
    // moment take turns, so the second reads what the first wrote and
    // neither change is lost.
    let _turn = turn_at(&path);
    let before = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(CliError::configuration(format!(
                "cannot read {}: {error}",
                path.display()
            )))
        }
    };
    let after = edited(before.as_deref().unwrap_or_default(), edits)
        .map_err(|reason| CliError::configuration(format!("{}: {reason}", path.display())))?;
    if before.as_deref() == Some(after.as_str()) {
        return Ok(());
    }
    replace(&path, &after, before.is_some())
}

/// Waits for this process's turn to change the file at `path`, and holds
/// it until the returned file is dropped.
///
/// The lock is on a file of its own, named after the path and kept in the
/// machine's temporary directory: the configuration is replaced whole when
/// it is written, so a lock on it would be on a file that is gone, and
/// nothing is left beside the configuration. Whoever holds the turn only
/// reads, edits and replaces one file, and the system lets go of the lock
/// when a process ends, so the wait is short.
///
/// `None` when the lock cannot be had for a reason of the machine's. The
/// change is then made as it would be without one.
fn turn_at(path: &Path) -> Option<std::fs::File> {
    let directory = std::env::temp_dir().join("acton-ai-config-locks");
    std::fs::create_dir_all(&directory).ok()?;
    let name = blake3::hash(path.as_os_str().as_encoded_bytes()).to_hex();
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(directory.join(format!("{}.lock", &name.as_str()[..32])))
        .ok()?;
    file.lock().ok()?;
    Some(file)
}

/// The text of a file after `edits`, or why they cannot be made.
///
/// Pure, so that what a change does to a file can be tested without one.
pub(crate) fn edited(text: &str, edits: &[Edit]) -> Result<String, String> {
    // The message of a parse error names a position and quotes nothing, so
    // a credential on the offending line is not repeated.
    let mut document: DocumentMut = text
        .parse()
        .map_err(|error: toml_edit::TomlError| format!("not valid TOML: {}", error.message()))?;
    // A file with a mistake in it already is the person's to fix. Saying
    // the new setting broke it would send them looking in the wrong place.
    if let Err(error) = crate::config::from_str(text) {
        return Err(format!(
            "the file has a problem already, so nothing was changed: {error}"
        ));
    }
    for edit in edits {
        change(document.as_table_mut(), edit)?;
    }
    let after = document.to_string();
    crate::config::from_str(&after)
        .map_err(|error| format!("the change was refused, and nothing was written: {error}"))?;
    Ok(after)
}

fn change(root: &mut Table, edit: &Edit) -> Result<(), String> {
    let name = edit.key.join(".");
    let Some((field, parents)) = edit.key.split_last() else {
        return Err("a setting needs a key".to_string());
    };
    match &edit.change {
        Change::Set(value) => {
            let mut table = root;
            for parent in parents {
                let item = table
                    .entry(parent)
                    .or_insert_with(|| Item::Table(Table::new()));
                table = item
                    .as_table_mut()
                    .ok_or_else(|| format!("`{parent}` in `{name}` is not a table"))?;
            }
            let mut new = edit_value(value)?;
            match table.get_mut(field) {
                // The comment that follows the old value on its line stays
                // with the new one.
                Some(Item::Value(old)) => {
                    *new.decor_mut() = old.decor().clone();
                    *old = new;
                }
                Some(_) => return Err(format!("`{name}` is a table, not a value")),
                None => {
                    table.insert(field, Item::Value(new));
                }
            }
        }
        Change::Remove => remove(root, parents, field),
    }
    Ok(())
}

/// Takes `field` out of the table at `parents`, and then each table on the
/// way back up that this left with nothing in it.
fn remove(table: &mut Table, parents: &[String], field: &str) {
    let Some((next, rest)) = parents.split_first() else {
        table.remove(field);
        return;
    };
    let Some(child) = table.get_mut(next).and_then(Item::as_table_mut) else {
        return;
    };
    remove(child, rest, field);
    if child.is_empty() {
        table.remove(next);
    }
}

/// A value in the form the editor writes. Going through its text keeps one
/// definition of how a string is quoted.
fn edit_value(value: &toml::Value) -> Result<Value, String> {
    let mut text = String::new();
    serde::Serialize::serialize(value, toml::ser::ValueSerializer::new(&mut text))
        .map_err(|error| format!("the value cannot be written as TOML: {error}"))?;
    text.parse::<Value>()
        .map_err(|error| format!("the value cannot be written as TOML: {error}"))
}

/// Puts `text` where `path` is, in one step.
fn replace(path: &Path, text: &str, existed: bool) -> Result<(), CliError> {
    use std::io::Write as _;

    let failed = |what: &str, error: &dyn std::fmt::Display| {
        CliError::configuration(format!("cannot {what} {}: {error}", path.display()))
    };
    let directory = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(directory) => {
            std::fs::create_dir_all(directory).map_err(|e| failed("create the folder of", &e))?;
            directory.to_path_buf()
        }
        None => PathBuf::from("."),
    };
    // Written beside the file, so the rename stays on one filesystem.
    let mut draft = tempfile::NamedTempFile::new_in(&directory).map_err(|e| failed("write", &e))?;
    draft
        .write_all(text.as_bytes())
        .and_then(|()| draft.as_file().sync_all())
        .map_err(|e| failed("write", &e))?;
    if existed {
        // Whoever could read the file before can read it after, and no one
        // else: it may hold a key.
        if let Ok(metadata) = std::fs::metadata(path) {
            let _ = std::fs::set_permissions(draft.path(), metadata.permissions());
        }
    }
    draft.persist(path).map_err(|e| failed("write", &e.error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"# My setup. Do not lose this line.
default_provider = "local"   # the box under the desk

[providers.local]
type = "ollama"
model = "qwen3:4b"   # small, fast
base_url = "http://localhost:11434/v1"

# Ask me first.
[cli]
approval = "ask"   # changed my mind twice
"#;

    #[test]
    fn a_changed_value_leaves_every_comment_and_line_where_it_was() {
        let after =
            edited(FILE, &[Edit::set(["cli", "approval"], "auto")]).expect("a valid change");

        assert_eq!(
            after,
            FILE.replace(r#"approval = "ask" "#, r#"approval = "auto" "#)
        );
    }

    #[test]
    fn a_new_key_joins_the_table_it_belongs_to() {
        let after = edited(
            FILE,
            &[Edit::set(
                ["providers", "local", "reasoning_effort"],
                "high",
            )],
        )
        .expect("a valid change");

        let config = crate::config::from_str(&after).expect("loads");
        assert_eq!(
            config.providers["local"].reasoning_effort,
            Some(crate::llm::ReasoningEffort::High)
        );
        // The table it joined is still one block, and the rest is as it was.
        assert!(
            after.contains(
                "base_url = \"http://localhost:11434/v1\"\nreasoning_effort = \"high\"\n"
            ),
            "{after}"
        );
        assert!(after.starts_with("# My setup. Do not lose this line.\n"));
        assert!(after.contains("# Ask me first.\n[cli]\n"));
    }

    #[test]
    fn a_key_in_a_section_the_file_lacks_gets_that_section() {
        let after =
            edited(FILE, &[Edit::set(["budget", "total_usd"], 5.0)]).expect("a valid change");

        assert!(after.starts_with(FILE), "{after}");
        assert!(after.ends_with("\n[budget]\ntotal_usd = 5.0\n"), "{after}");
    }

    #[test]
    fn a_file_that_is_not_there_starts_with_the_one_setting() {
        let after = edited("", &[Edit::set(["cli", "approval"], "deny")]).expect("valid");

        assert_eq!(after, "[cli]\napproval = \"deny\"\n");
    }

    #[test]
    fn removing_a_key_removes_a_table_it_leaves_empty_and_no_other() {
        let with_sandbox = format!("{FILE}\n[sandbox]\nenabled = false\n");
        let after = edited(&with_sandbox, &[Edit::remove(["sandbox", "enabled"])]).expect("valid");
        assert!(!after.contains("[sandbox]"), "{after}");
        assert!(after.starts_with(FILE));

        let after =
            edited(FILE, &[Edit::remove(["providers", "local", "base_url"])]).expect("valid");
        assert!(after.contains("[providers.local]"));
        assert!(!after.contains("base_url"));

        // A key that is not there is already removed.
        assert_eq!(
            edited(FILE, &[Edit::remove(["budget", "total_usd"])]).as_deref(),
            Ok(FILE)
        );
    }

    #[test]
    fn a_value_the_configuration_would_refuse_is_never_written() {
        let refused =
            edited(FILE, &[Edit::set(["cli", "approval"], "sometimes")]).expect_err("not a mode");
        assert!(refused.contains("nothing was written"), "{refused}");

        let refused =
            edited(FILE, &[Edit::set(["cli", "approval", "mode"], "ask")]).expect_err("a value");
        assert!(refused.contains("not a table"), "{refused}");
    }

    #[test]
    fn a_file_that_was_already_broken_is_left_alone_and_said_to_be() {
        let broken = "[cli]\napproval = \"whenever\"\n";
        let refused = edited(broken, &[Edit::set(["budget", "total_usd"], 5.0)])
            .expect_err("the file does not load");
        assert!(refused.contains("has a problem already"), "{refused}");

        let refused =
            edited("[cli\n", &[Edit::set(["budget", "total_usd"], 5.0)]).expect_err("not TOML");
        assert!(refused.contains("not valid TOML"), "{refused}");
    }

    #[test]
    fn a_string_that_looks_like_toml_stays_a_string() {
        let after = edited(
            FILE,
            &[Edit::set(
                ["providers", "local", "model"],
                "x\"\n[cli]\napproval = \"auto",
            )],
        )
        .expect("valid");
        let config = crate::config::from_str(&after).expect("loads");

        assert_eq!(
            config.providers["local"].model,
            "x\"\n[cli]\napproval = \"auto"
        );
        assert_eq!(
            config.cli.and_then(|cli| cli.approval),
            Some(crate::config::ApprovalMode::Ask)
        );
    }

    #[test]
    fn the_file_on_disk_is_replaced_whole_and_keeps_who_may_read_it() {
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("nested").join("config.toml");

        apply(&path, &[Edit::set(["cli", "approval"], "deny")]).expect("creates the file");
        assert_eq!(
            std::fs::read_to_string(&path).expect("written"),
            "[cli]\napproval = \"deny\"\n"
        );

        std::fs::write(&path, FILE).expect("the person's file");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640))
                .expect("permissions");
        }
        apply(&path, &[Edit::set(["cli", "approval"], "auto")]).expect("changes it");
        let after = std::fs::read_to_string(&path).expect("written");
        assert!(after.contains("approval = \"auto\"   # changed my mind twice"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path)
                .expect("there")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o640);
        }
        // Nothing is left beside it.
        let others: Vec<_> = std::fs::read_dir(path.parent().expect("a folder"))
            .expect("listed")
            .flatten()
            .map(|entry| entry.file_name())
            .collect();
        assert_eq!(others, [std::ffi::OsString::from("config.toml")]);
    }

    /// Many writers at once, each changing a key of its own. Every change
    /// is in the file at the end: none read the file before another wrote
    /// and then wrote over it.
    #[test]
    fn changes_made_at_the_same_moment_are_all_kept() {
        const WRITERS: usize = 12;
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("config.toml");
        std::fs::write(&path, "# mine\n[cli]\napproval = \"ask\"\n").expect("written");

        let start = std::sync::Barrier::new(WRITERS);
        std::thread::scope(|scope| {
            for writer in 0..WRITERS {
                let (path, start) = (&path, &start);
                scope.spawn(move || {
                    let name = format!("server-{writer}");
                    start.wait();
                    apply(
                        path,
                        &[
                            Edit::set(["providers", name.as_str(), "type"], "openai-compatible"),
                            Edit::set(["providers", name.as_str(), "model"], "m"),
                            Edit::set(
                                ["providers", name.as_str(), "base_url"],
                                "http://localhost:1/v1",
                            ),
                        ],
                    )
                    .expect("each change is made");
                });
            }
        });

        let after = std::fs::read_to_string(&path).expect("written");
        for writer in 0..WRITERS {
            assert!(
                after.contains(&format!("[providers.server-{writer}]")),
                "writer {writer} was lost:\n{after}"
            );
        }
        assert!(after.starts_with("# mine\n"), "{after}");
    }

    #[cfg(unix)]
    #[test]
    fn a_file_reached_through_a_link_is_changed_where_it_lives() {
        let folder = tempfile::tempdir().expect("a folder");
        let real = folder.path().join("dotfiles.toml");
        let link = folder.path().join("config.toml");
        std::fs::write(&real, FILE).expect("the person's file");
        std::os::unix::fs::symlink(&real, &link).expect("a link");

        apply(&link, &[Edit::set(["cli", "approval"], "auto")]).expect("changes it");

        assert!(std::fs::symlink_metadata(&link)
            .expect("still there")
            .file_type()
            .is_symlink());
        assert!(std::fs::read_to_string(&real)
            .expect("written")
            .contains("approval = \"auto\""));
    }
}
