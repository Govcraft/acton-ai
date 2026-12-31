//! The person's own editor, for a file that a command lets them change as
//! text.

use std::ffi::OsStr;
use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use super::error::CliError;

/// What the person made of a text. It is on disk until this is dropped.
pub(crate) struct Edited {
    /// All of it, as it is now.
    pub(crate) text: String,
    folder: TempDir,
    file: String,
}

impl Edited {
    /// The error for a text that could not be saved because of `why`. What
    /// they wrote stays on disk, and the error says where.
    pub(crate) fn kept(self, why: &str) -> CliError {
        let kept = self.folder.keep().join(&self.file);
        CliError::request(format!("{why}. What you wrote is in {}", kept.display()))
    }
}

/// Has the person change `text` in their editor. `None` when they changed
/// nothing.
///
/// `kind` is what the text is of, and `name` what it is called, for the
/// file's name. `needs` says what to do where there is no editor.
///
/// # Errors
///
/// When there is no terminal or no editor, and when it ends with an error.
/// That is an editor's way to say no, as `:cq` is in Vim.
pub(crate) async fn edited(
    text: &str,
    kind: &str,
    name: &str,
    needs: &str,
) -> Result<Option<Edited>, CliError> {
    let editor = editor().filter(|_| std::io::stdin().is_terminal());
    let editor = editor.ok_or_else(|| {
        CliError::request(format!(
            "{needs}. With VISUAL or EDITOR set, this opens your editor at a terminal"
        ))
    })?;
    // Goes with the folder, unless there is something to keep in it.
    let folder = drafts(kind)?;
    let file = draft_of(name, kind);
    let path = folder.path().join(&file);
    std::fs::write(&path, text)?;
    let is_done = edit(editor, path.clone()).await?;
    let now = std::fs::read_to_string(&path)?;
    if now == text {
        return if is_done {
            Ok(None)
        } else {
            Err(CliError::request("the editor failed. Nothing was saved"))
        };
    }
    let edited = Edited {
        text: now,
        folder,
        file,
    };
    if is_done {
        Ok(Some(edited))
    } else {
        Err(edited.kept("nothing was saved, because the editor ended with an error"))
    }
}

/// A folder for what the person writes in their editor. What is kept of it
/// has to be there after a restart, which clears the folder for temporary
/// files on many systems.
fn drafts(kind: &str) -> std::io::Result<TempDir> {
    let prefix = format!("{kind}-");
    let mut named = tempfile::Builder::new();
    named.prefix(&prefix);
    let Some(data) = dirs::data_dir() else {
        return named.tempdir();
    };
    let drafts = data.join("acton-ai").join("drafts");
    crate::owner_only::create_dir_all(&drafts)?;
    named.tempdir_in(drafts)
}

/// The name of the file in the drafts for what was typed as a name, which
/// can be a path.
fn draft_of(name: &str, kind: &str) -> String {
    let last = Path::new(name).file_name();
    let last = last.map_or(kind.into(), OsStr::to_string_lossy);
    format!("{last}.md")
}

/// The person's editor, as they name it for every program.
fn editor() -> Option<String> {
    let named = |variable| std::env::var(variable).ok();
    let mut named = ["VISUAL", "EDITOR"].into_iter().filter_map(named);
    named.find(|editor| !editor.trim().is_empty())
}

/// Opens `file` in `editor` and waits for it to be closed. Returns whether
/// it went well.
async fn edit(editor: String, file: PathBuf) -> Result<bool, CliError> {
    // It can come with options, as in `code --wait`.
    let mut words = editor.split_whitespace();
    let program = words.next().unwrap_or_default().to_string();
    let mut command = tokio::process::Command::new(&program);
    command.args(words).arg(file);
    let status = command.status().await;
    let status = status.map_err(|error| {
        CliError::request(format!("the editor '{program}' did not start: {error}"))
    })?;
    Ok(status.success())
}
