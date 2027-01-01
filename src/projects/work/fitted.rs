//! What an agent is told whose change clashes with the person's branch.

use std::path::{Path, PathBuf};

use crate::memory::note::{self, Noted};
use crate::messages::Message;
use crate::session::row::{Row, What};
use crate::worktrees::Fitted;

/// How a message begins that has an agent put a clash right.
pub(crate) const BRANCH_MOVED: &str = "[The user's branch changed in the same places.]";

/// How the agent is told that its copy of the files has another version of its
/// change than the one it knows.
const ANOTHER_VERSION: &str = "[Another version of your change.]";

/// What stands before the commit that tells one clash from another.
const SIDE: &str = "What the branch has is commit ";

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
         both: what the branch has, and what you changed. {SIDE}{}.",
        fitted.side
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

/// The clash that `text` tells an agent of: `Some(None)` when it says that
/// what the agent knows now is from before any.
fn side_in(text: &str) -> Option<Option<&str>> {
    if !text.starts_with(BRANCH_MOVED) && !text.starts_with(ANOTHER_VERSION) {
        return None;
    }
    let side = text.split_once(SIDE).map(|(_, rest)| rest);
    Some(side.and_then(|rest| rest.split(|it: char| !it.is_ascii_hexdigit()).next()))
}

/// Whether the agent whose chat has these `rows` was told of this clash.
pub(super) fn knows(rows: &[Row], fitted: &Fitted) -> bool {
    rows.iter().any(|row| {
        let text = match &row.what {
            What::Question(question) => &question.text,
            What::Noted(note) => note,
            _ => return false,
        };
        side_in(text) == Some(Some(&fitted.side))
    })
}

/// What an agent has to hear before `asks`, when its copy of the files has
/// another version of its change than the one it was told of last. `fitted`
/// says where the one that is there clashed.
pub(crate) fn news(history: &[Message], asks: &str, fitted: Option<&Fitted>) -> Option<String> {
    let now = fitted.map(|fitted| fitted.side.as_str());
    if side_in(asks).is_some() {
        return None;
    }
    let mut messages = history.iter().rev().filter_map(note::read);
    let knows = messages.find_map(|said| {
        let noted = said.notes.iter().rev().find_map(|noted| match noted {
            Noted::Other(note) => side_in(note).map(|side| side.map(str::to_string)),
            _ => None,
        });
        // A message stands behind the notes that came with it.
        let asked = side_in(said.words.trim_start()).map(|side| side.map(str::to_string));
        asked.or(noted)
    });
    if knows.flatten().as_deref() == now {
        return None;
    }
    let Some(fitted) = fitted else {
        return Some(format!(
            "{ANOTHER_VERSION} The user went back to your change from before it was fitted to the \
             branch. Read the files again: they are not as you know them."
        ));
    };
    let mut says = format!(
        "{ANOTHER_VERSION} Your copy of the files has your change as it was fitted to the user's \
         branch. {SIDE}{}. Read the files again: they are not as you know them.",
        fitted.side
    );
    if !fitted.has_answer {
        says.push_str(&format!(
            " Nobody has put right yet where the two clash:\n\n{}",
            names(&fitted.clashed)
        ));
    }
    Some(says)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::note::wrap;

    fn clash(side: &str) -> Fitted {
        Fitted {
            side: side.to_string(),
            clashed: vec!["tea.txt".into()],
            not_marked: vec!["tea.txt".into()],
            commits: Vec::new(),
            has_answer: false,
        }
    }

    #[test]
    fn an_agent_hears_once_which_version_is_there() {
        let (one, two) = (clash("a1"), clash("b2"));
        let mut history = vec![Message::user("Sell tea")];
        assert_eq!(news(&history, "More", None), None);
        // It hears it from the message itself.
        assert_eq!(news(&history, &told(&one), Some(&one)), None);
        history.push(Message::user(told(&one)));
        history.push(Message::assistant("Done"));
        assert_eq!(news(&history, "More", Some(&one)), None);

        let back = news(&history, "More", None).expect("it is another");
        assert!(back.contains("went back"), "{back}");
        history.push(Message::user(format!("{}\n\nMore", wrap(&back))));
        assert_eq!(news(&history, "More", None), None);

        let forth = news(&history, "More", Some(&one)).expect("it is another");
        assert!(forth.contains("- tea.txt"), "{forth}");
        history.push(Message::user(wrap(&forth)));
        assert_eq!(news(&history, "More", Some(&one)), None);
        assert!(news(&history, "More", Some(&two)).is_some());
    }

    #[test]
    fn what_a_person_writes_is_no_version() {
        let sly = format!("I read \"{ANOTHER_VERSION}\", and {SIDE}a1.");
        let history = [Message::user(sly)];
        assert_eq!(news(&history, "More", None), None);
    }
}
