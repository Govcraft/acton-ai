//! What an agent is told whose change clashes with the person's branch.

use std::path::{Path, PathBuf};

use crate::worktrees::Fitted;

/// How a message begins that has an agent put a clash right.
pub(crate) const BRANCH_MOVED: &str = "[The user's branch changed in the same places.]";

/// The most files that are named in it.
const MOST_NAMED: usize = 50;

fn names(files: &[PathBuf]) -> String {
    let shown = files.iter().take(MOST_NAMED).map(|file| file.as_path());
    let named = shown.map(|file: &Path| format!("- {}\n", file.display()));
    let mut names: String = named.collect();
    if files.len() > MOST_NAMED {
        names.push_str(&format!("- and {} more\n", files.len() - MOST_NAMED));
    }
    names
}

/// What the agent is told when its change was fitted to the branch.
pub(super) fn told(fitted: &Fitted) -> String {
    let marked = fitted.clashed.iter();
    let marked = marked.filter(|file| !fitted.not_marked.contains(file));
    let marked: Vec<PathBuf> = marked.cloned().collect();
    let mut says = format!(
        "{BRANCH_MOVED} Other work was merged since you began. Your copy of the files now has \
         both: what the branch has, and what you changed."
    );
    if !marked.is_empty() {
        says.push_str(&format!(
            " These files have git's marks where the two clash:\n\n{}\nBetween the marks is first \
             what the branch has, then what was there before both, then yours.",
            names(&marked)
        ));
    }
    if !fitted.not_marked.is_empty() {
        says.push_str(&format!(
            "\n\nThese clash too, and nothing in them shows it, because one side deleted or \
             renamed the file, or it isn't text. What is there is mostly yours:\n\n{}",
            names(&fitted.not_marked)
        ));
    }
    if !fitted.commits.is_empty() {
        says.push_str("\n\nThe commits on the branch that changed these files are named:\n\n");
        for commit in &fitted.commits {
            says.push_str(&format!("- {commit}\n"));
        }
    }
    says.push_str(
        "\n\nPut it right, so that both changes do what they are for, and leave no mark behind. \
         Don't undo what the branch has. Say at the end what you chose in each place.",
    );
    says
}
