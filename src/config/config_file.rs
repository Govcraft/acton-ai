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
use std::time::Duration;

use toml_edit::{DocumentMut, InlineTable, Item, Table, TableLike, Value};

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

/// How long a change waits for another process to finish its own.
const TURN_WAIT: Duration = Duration::from_secs(3);

/// How long between two looks at whether it has. A file lock has nothing
/// to wake the one who waits for it.
const TURN_LOOK: Duration = Duration::from_millis(40);

/// Makes `edits` to the file at `path`, creating it when it is not there,
/// once no other process is changing it.
///
/// Two chats that save at the same moment take turns, so the second reads
/// what the first wrote and neither change is lost. A process that holds
/// the file for longer than [`TURN_WAIT`] is not waited for: the change is
/// refused and the file left as it is.
///
/// Returns why the change was made without its turn being kept, when the
/// machine gave no way to keep it. `None` in the usual case.
///
/// # Errors
///
/// Fails, with the file untouched, when another process holds it for too
/// long, when it cannot be read or parsed, when an edit does not fit what
/// is there (a key under something that is not a table), when the result
/// would not load as a configuration, or when it cannot be written.
pub(crate) async fn apply(
    turns: &Turns,
    path: &Path,
    edits: &[Edit],
) -> Result<Option<String>, CliError> {
    match apply_to(turns, path, edits, None).await? {
        Saved::Done(note) => Ok(note),
        // Nothing was expected of the file, so nothing can have moved.
        Saved::Moved => Ok(None),
    }
}

/// What became of a change that was to be made to the file as someone
/// read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Saved {
    /// Written, with a note about how when there is one.
    Done(Option<String>),
    /// Not written: under the lock, the file was no longer what was
    /// read.
    Moved,
}

/// What a caller read of the file before it asked for a change: its
/// text, or `None` for a file that was not there.
pub(crate) type Read<'a> = Option<&'a str>;

/// As [`apply`], and when `read` is given the change is made only if the
/// file, read again while its turn is held, is still that text. A check
/// made on what was read then still holds for what is written.
///
/// # Errors
///
/// As [`apply`].
pub(crate) async fn apply_to(
    turns: &Turns,
    path: &Path,
    edits: &[Edit],
    read: Option<Read<'_>>,
) -> Result<Saved, CliError> {
    let change_file = |path: &Path, edits: &[Edit]| change_file(path, edits, read);
    let turns = &turns.0;
    // A file reached through a link is changed where it lives. Replacing
    // the link with a file would quietly detach it from whatever keeps the
    // person's dotfiles.
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let turn = match turns.clone().and_then(|turns| turn_file(&turns, &path)) {
        Ok(file) => Some(file),
        Err(why) => {
            return change_file(&path, edits).map(|saved| {
                saved.noted(format!(
                    "Saved without a lock against another save at the same moment: {why}."
                ))
            })
        }
    };
    // Held from the read to the write.
    if let Some(file) = &turn {
        let waited_since = tokio::time::Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) => {
                    if waited_since.elapsed() >= TURN_WAIT {
                        return Err(CliError::configuration(format!(
                            "{} is being changed by another acton-ai process, and it has not \
                             finished after {} seconds. Nothing was changed. Try again",
                            path.display(),
                            TURN_WAIT.as_secs()
                        )));
                    }
                    tokio::time::sleep(TURN_LOOK).await;
                }
                Err(std::fs::TryLockError::Error(error)) => {
                    return change_file(&path, edits).map(|saved| {
                        saved.noted(format!(
                            "Saved without a lock against another save at the same moment: \
                             this machine could not lock a file ({error})."
                        ))
                    })
                }
            }
        }
    }
    change_file(&path, edits)
}

impl Saved {
    /// With `note`, when the change was written.
    fn noted(self, note: String) -> Self {
        match self {
            Self::Done(_) => Self::Done(Some(note)),
            Self::Moved => Self::Moved,
        }
    }
}

/// Reads the file, makes `edits` and writes it back, unless `read` is
/// given and the file is not that text.
fn change_file(path: &Path, edits: &[Edit], read: Option<Read<'_>>) -> Result<Saved, CliError> {
    let before = match std::fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(CliError::configuration(format!(
                "cannot read {}: {error}",
                path.display()
            )))
        }
    };
    if read.is_some_and(|read| read != before.as_deref()) {
        return Ok(Saved::Moved);
    }
    let after = edited(before.as_deref().unwrap_or_default(), edits)
        .map_err(|reason| CliError::configuration(format!("{}: {reason}", path.display())))?;
    if before.as_deref() == Some(after.as_str()) {
        return Ok(Saved::Done(None));
    }
    replace(path, &after, before.is_some()).map(|()| Saved::Done(None))
}

/// The directory that holds a lock file for each configuration file that
/// was ever changed: in the person's own data directory, which only they
/// can write to and which does not move with `TMPDIR`. The configuration
/// is replaced whole when it is written, so a lock on it would be on a
/// file that is gone, and nothing is left beside the configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Turns(Result<PathBuf, String>);

impl Turns {
    /// The person's own directory of locks.
    #[must_use]
    pub(crate) fn own() -> Self {
        Self(
            dirs::data_dir()
                .map(|data| data.join("acton-ai").join("config-locks"))
                .ok_or_else(|| "this machine names no data directory to keep one in".to_string()),
        )
    }

    /// Locks kept in `directory`, for a test that must not touch the
    /// person's own.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn kept_in(directory: &Path) -> Self {
        Self(Ok(directory.to_path_buf()))
    }
}

#[cfg(test)]
impl Turns {
    /// Holds the turn for the file at `path`, as another process that is
    /// changing it would, until the returned file is dropped.
    pub(crate) fn held_elsewhere(&self, path: &Path) -> std::fs::File {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let file = turn_file(self.0.as_ref().expect("a folder"), &path).expect("the lock file");
        file.try_lock().expect("nobody else has it");
        file
    }
}

impl Default for Turns {
    fn default() -> Self {
        Self::own()
    }
}

/// Opens the lock file for the configuration at `path`, or says why it
/// cannot be had.
fn turn_file(turns: &Path, path: &Path) -> Result<std::fs::File, String> {
    let mut made = std::fs::DirBuilder::new();
    made.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        made.mode(0o700);
    }
    made.create(turns)
        .map_err(|error| format!("{} could not be created ({error})", turns.display()))?;
    let name = blake3::hash(path.as_os_str().as_encoded_bytes()).to_hex();
    let file = turns.join(format!("{}.lock", &name.as_str()[..32]));
    let mut open = std::fs::OpenOptions::new();
    open.create(true).truncate(false).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // A link planted under this name is not followed.
        open.custom_flags(nix::libc::O_NOFOLLOW).mode(0o600);
    }
    open.open(&file)
        .map_err(|error| format!("{} could not be opened ({error})", file.display()))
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

fn change(root: &mut dyn TableLike, edit: &Edit) -> Result<(), String> {
    let name = edit.key.join(".");
    let Some((field, parents)) = edit.key.split_last() else {
        return Err("a setting needs a key".to_string());
    };
    match &edit.change {
        Change::Set(value) => {
            let mut table = root;
            // What is under a table written on one line is written there too.
            let mut inline = false;
            for parent in parents {
                let item = table.entry(parent).or_insert_with(|| {
                    if inline {
                        Item::Value(InlineTable::new().into())
                    } else {
                        // One that only holds tables needs no line of its own.
                        let mut parent = Table::new();
                        parent.set_implicit(true);
                        Item::Table(parent)
                    }
                });
                inline |= item.is_inline_table();
                table = item
                    .as_table_like_mut()
                    .ok_or_else(|| format!("`{parent}` in `{name}` is not a table"))?;
            }
            let empty = value.as_table().is_some_and(toml::Table::is_empty);
            // A section to write settings under, as a person starts one.
            if empty && !inline {
                match table.get(field) {
                    None => {
                        table.insert(field, Item::Table(Table::new()));
                        return Ok(());
                    }
                    Some(Item::Table(there)) if there.is_empty() => return Ok(()),
                    Some(_) => {}
                }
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
fn remove(table: &mut dyn TableLike, parents: &[String], field: &str) {
    let Some((next, rest)) = parents.split_first() else {
        table.remove(field);
        return;
    };
    let Some(child) = table.get_mut(next).and_then(Item::as_table_like_mut) else {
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
    // A change the person made here to a file they already stand behind
    // is theirs too. A file with settings they never agreed to stays that
    // way: an edit of one line does not accept the others.
    let theirs = !existed
        || std::fs::read_to_string(path).is_ok_and(|before| {
            let folder = crate::config::project_config::folder_of(path);
            crate::config::project_config::held_in(&before, &folder).is_empty()
                || crate::config::project_config::is_agreed(path, &before)
        });
    draft.persist(path).map_err(|e| failed("write", &e.error))?;
    if theirs {
        let _ = crate::config::project_config::remember(path, text);
    }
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

    /// Where the tests keep their locks: never the person's own folder.
    fn turns(folder: &tempfile::TempDir) -> Turns {
        Turns::kept_in(&folder.path().join("locks"))
    }

    fn held_elsewhere(turns: &Turns, path: &Path) -> std::fs::File {
        turns.held_elsewhere(path)
    }

    #[tokio::test]
    async fn the_file_on_disk_is_replaced_whole_and_keeps_who_may_read_it() {
        let locks = tempfile::tempdir().expect("a folder");
        let turns = turns(&locks);
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("nested").join("config.toml");

        let note = apply(&turns, &path, &[Edit::set(["cli", "approval"], "deny")])
            .await
            .expect("creates the file");
        assert_eq!(note, None, "the change had its turn");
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
        apply(&turns, &path, &[Edit::set(["cli", "approval"], "auto")])
            .await
            .expect("changes it");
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
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn changes_made_at_the_same_moment_are_all_kept() {
        const WRITERS: usize = 12;
        let folder = tempfile::tempdir().expect("a folder");
        let turns = turns(&folder);
        let path = folder.path().join("config.toml");
        std::fs::write(&path, "# mine\n[cli]\napproval = \"ask\"\n").expect("written");

        let writers = (0..WRITERS).map(|writer| {
            let (turns, path) = (turns.clone(), path.clone());
            async move {
                let name = format!("server-{writer}");
                apply(
                    &turns,
                    &path,
                    &[
                        Edit::set(["providers", name.as_str(), "type"], "openai-compatible"),
                        Edit::set(["providers", name.as_str(), "model"], "m"),
                        Edit::set(
                            ["providers", name.as_str(), "base_url"],
                            "http://localhost:1/v1",
                        ),
                    ],
                )
                .await
                .expect("each change is made")
            }
        });
        let notes = futures::future::join_all(writers).await;

        assert!(notes.iter().all(Option::is_none), "{notes:?}");
        let after = std::fs::read_to_string(&path).expect("written");
        for writer in 0..WRITERS {
            assert!(
                after.contains(&format!("[providers.server-{writer}]")),
                "writer {writer} was lost:\n{after}"
            );
        }
        assert!(after.starts_with("# mine\n"), "{after}");
    }

    /// Another process holds the file and does not let go. The change is
    /// refused after a wait that ends, and the file is as it was.
    #[tokio::test(start_paused = true)]
    async fn a_file_held_by_another_process_is_not_waited_for_without_end() {
        let folder = tempfile::tempdir().expect("a folder");
        let turns = turns(&folder);
        let path = folder.path().join("config.toml");
        std::fs::write(&path, FILE).expect("written");
        let path = path.canonicalize().expect("it is there");
        let _elsewhere = held_elsewhere(&turns, &path);

        let refused = apply(&turns, &path, &[Edit::set(["cli", "approval"], "auto")])
            .await
            .expect_err("the change is not made");

        let said = refused.to_string();
        assert!(
            said.contains("is being changed by another acton-ai process"),
            "{said}"
        );
        assert!(said.contains("Nothing was changed"), "{said}");
        assert_eq!(std::fs::read_to_string(&path).expect("there"), FILE);
    }

    /// A change asked for on what was read of the file is made only
    /// while the file is still that.
    #[tokio::test]
    async fn a_change_is_not_made_to_a_file_that_moved_since_it_was_read() {
        let folder = tempfile::tempdir().expect("a folder");
        let turns = turns(&folder);
        let path = folder.path().join("config.toml");
        std::fs::write(&path, FILE).expect("written");
        let edits = [Edit::set(["cli", "approval"], "auto")];

        let stale = format!("{FILE}# as it was before someone edited it\n");
        let moved = apply_to(&turns, &path, &edits, Some(Some(&stale)))
            .await
            .expect("no error");
        assert_eq!(moved, Saved::Moved);
        assert_eq!(std::fs::read_to_string(&path).expect("there"), FILE);
        // Read as missing, and it is there.
        let appeared = apply_to(&turns, &path, &edits, Some(None))
            .await
            .expect("no error");
        assert_eq!(appeared, Saved::Moved);

        let made = apply_to(&turns, &path, &edits, Some(Some(FILE)))
            .await
            .expect("no error");
        assert_eq!(made, Saved::Done(None));
        assert!(std::fs::read_to_string(&path)
            .expect("there")
            .contains("approval = \"auto\""));
    }

    /// Let go in time, the file is changed.
    #[tokio::test]
    async fn a_file_let_go_in_time_is_changed() {
        let folder = tempfile::tempdir().expect("a folder");
        let turns = turns(&folder);
        let path = folder.path().join("config.toml");
        std::fs::write(&path, FILE).expect("written");
        let path = path.canonicalize().expect("it is there");
        let elsewhere = held_elsewhere(&turns, &path);

        let edits = [Edit::set(["cli", "approval"], "auto")];
        let change = apply(&turns, &path, &edits);
        let let_go = async move {
            tokio::task::yield_now().await;
            drop(elsewhere);
        };
        let (note, ()) = tokio::join!(change, let_go);

        assert_eq!(note.expect("changed"), None);
        assert!(std::fs::read_to_string(&path)
            .expect("there")
            .contains("approval = \"auto\""));
    }

    /// With nowhere to keep a lock the change is still made, and says that
    /// it had no turn.
    #[tokio::test]
    async fn a_change_with_no_lock_to_take_is_made_and_says_so() {
        let folder = tempfile::tempdir().expect("a folder");
        let path = folder.path().join("config.toml");
        // A file stands where the folder of locks would go.
        let blocked = folder.path().join("blocked");
        std::fs::write(&blocked, b"").expect("written");

        for turns in [
            Turns(Ok(blocked.join("locks"))),
            Turns(Err("no data directory".to_string())),
        ] {
            let note = apply(&turns, &path, &[Edit::set(["cli", "approval"], "deny")])
                .await
                .expect("the change is made")
                .expect("and says it had no lock");
            assert!(note.starts_with("Saved without a lock"), "{note}");
        }
        assert!(path.exists());
    }

    /// A link planted where the lock file goes is not followed: nothing is
    /// created at its target.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_link_planted_as_the_lock_file_is_not_followed() {
        let folder = tempfile::tempdir().expect("a folder");
        let turns = turns(&folder);
        let path = folder.path().join("config.toml");
        std::fs::write(&path, FILE).expect("written");
        let path = path.canonicalize().expect("it is there");
        let lock = {
            let file = held_elsewhere(&turns, &path);
            drop(file);
            std::fs::read_dir(turns.0.as_ref().expect("a folder"))
                .expect("listed")
                .flatten()
                .next()
                .expect("the lock file")
                .path()
        };
        let target = folder.path().join("somebody-elses-file");
        std::fs::remove_file(&lock).expect("removed");
        std::os::unix::fs::symlink(&target, &lock).expect("a link");

        let note = apply(&turns, &path, &[Edit::set(["cli", "approval"], "auto")])
            .await
            .expect("the change is made");

        assert!(!target.exists(), "nothing was made at the link's target");
        assert!(note.is_some_and(|note| note.starts_with("Saved without a lock")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_reached_through_a_link_is_changed_where_it_lives() {
        let locks = tempfile::tempdir().expect("a folder");
        let turns = turns(&locks);
        let folder = tempfile::tempdir().expect("a folder");
        let real = folder.path().join("dotfiles.toml");
        let link = folder.path().join("config.toml");
        std::fs::write(&real, FILE).expect("the person's file");
        std::os::unix::fs::symlink(&real, &link).expect("a link");

        apply(&turns, &link, &[Edit::set(["cli", "approval"], "auto")])
            .await
            .expect("changes it");

        assert!(std::fs::symlink_metadata(&link)
            .expect("still there")
            .file_type()
            .is_symlink());
        assert!(std::fs::read_to_string(&real)
            .expect("written")
            .contains("approval = \"auto\""));
    }

    /// A model of a provider starts as a section with nothing in it, which
    /// later settings are written under.
    #[test]
    fn an_empty_table_is_a_section() {
        let before = "[providers.local]\ntype = \"ollama\"\nmodel = \"a\"\n";
        let table = ["providers", "local", "models", "b:8b"];
        let added = edited(before, &[Edit::set(table, toml::Table::new())]).expect("it fits");
        assert_eq!(
            added,
            format!("{before}\n[providers.local.models.\"b:8b\"]\n")
        );
        let again = edited(&added, &[Edit::set(table, toml::Table::new())]);
        assert_eq!(again.as_ref(), Ok(&added));
        let key = ["providers", "local", "models", "b:8b", "temperature"];
        let warmer = edited(&added, &[Edit::set(key, 0.3)]).expect("it fits");
        assert_eq!(warmer, format!("{added}temperature = 0.3\n"));
    }
}
