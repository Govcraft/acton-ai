//! What an agent is told whose change clashes with the person's branch.

use std::path::PathBuf;

use crate::memory::note::{self, Noted};
use crate::messages::Message;
use crate::session::row::{Row, What};
use crate::worktrees::{Fitted, NotMarked, SideDid};

/// How a message begins that has an agent put a clash right.
pub(crate) const BRANCH_MOVED: &str = "[The user's branch changed in the same places.]";

/// How the agent is told that its copy of the files has another version of its
/// change than the one it knows.
const ANOTHER_VERSION: &str = "[Another version of your change.]";

/// What stands before the commit that tells one clash from another.
const SIDE: &str = "What the branch has is commit ";

/// The most of a file's difference that an agent is shown.
const MOST_LINES: usize = 60;
const MOST_BYTES: usize = 4_000;

/// The most files whose difference it is shown.
const MOST_SHOWN: usize = 5;

/// The most files that are named in it.
const MOST_NAMED: usize = 50;

fn names(files: &[PathBuf]) -> String {
    list(files, |file| file.display().to_string())
}

fn list<T>(all: &[T], says: impl Fn(&T) -> String) -> String {
    let shown = all.iter().take(MOST_NAMED);
    let mut list: String = shown.map(|one| format!("- {}\n", says(one))).collect();
    if all.len() > MOST_NAMED {
        list.push_str(&format!("- and {} more\n", all.len() - MOST_NAMED));
    }
    list
}

/// What each side did to a file that git could not mark, and whose is there.
/// `is_named` says whether git named it: it also counts as clashing by the
/// name it had before one side renamed it, and is not there by that one.
///
/// What it says to do agrees with the rule that [`told`] ends with. Where
/// only one side has the file, it says which commit that is: an agent looked
/// for a file over and over in the commit that had deleted it.
fn whose(file: &NotMarked, fitted: &Fitted) -> String {
    let is_named = fitted.clashed.contains(&file.path);
    let at = file.path.display();
    let (theirs, yours) = (&file.on_branch, &file.in_change);
    if (theirs, yours) == (&SideDid::Nothing, &SideDid::Nothing) {
        return format!("{at}: git could not put it together. Read what is there.");
    }
    let there = match (theirs, yours) {
        _ if !is_named => "Nothing is there by this name",
        (SideDid::NeverHadIt, _) => "Yours is there now",
        (_, SideDid::NeverHadIt) => "The branch's is there now",
        _ => match (theirs.has_it(), yours.has_it()) {
            (false, true) => "Yours is there now. Delete it, unless your task needs it",
            (true, false) => "The branch's is there now. Delete it if your task needs it gone",
            (true, true) => "The branch's is there now, and yours is not",
            (false, false) => "Nothing is there by this name",
        },
    };
    let mut says = format!("{at}: the branch {theirs}, and you {yours}. {there}.");
    if is_named && theirs.has_it() != yours.has_it() && !made_by_one(file) {
        says.push_str(&format!(
            " To delete it, run `rm {}`.",
            for_rm(&at.to_string())
        ));
    }
    let shown = |commit: &str| format!("`git show {}`", in_a_shell(&format!("{commit}:./{at}")));
    let (branch, own) = (&fitted.side, &fitted.agents_side);
    match (theirs.has_it(), yours.has_it()) {
        (false, true) => says.push_str(&format!(
            " The branch's commit {branch} does not have it: only {} shows it.",
            shown(own)
        )),
        (true, false) => says.push_str(&format!(
            " Your commit {own} does not have it: only {} shows it.",
            shown(branch)
        )),
        (true, true) => says.push_str(&format!(" {} shows yours.", shown(own))),
        (false, false) => {}
    }
    if let Some(named) = file.still_named() {
        says.push_str(&format!(" {named}"));
    }
    says
}

/// What the branch changed in a file that the agent's change has no more. An
/// agent that moved its code took it over as it knew it, and the branch's fix
/// was gone.
fn brought_in(file: &NotMarked, side: &str) -> Option<String> {
    let diff = file.branch_diff.as_ref()?;
    let hunks = diff.hunks()?;
    let mut room = MOST_BYTES;
    let shown = hunks.lines().take(MOST_LINES).take_while(|line| {
        room = room.saturating_sub(line.len() + 1);
        room > 0
    });
    let shown: Vec<_> = shown.collect();
    let at = file.path.display().to_string();
    let mut says = format!("In {at}:\n\n");
    for line in &shown {
        says.push_str(&format!("    {line}\n"));
    }
    if diff.is_cut || shown.len() < hunks.lines().count() {
        says.push_str(&format!(
            "\nThere is more: `git diff {side}~1 {side} -- {}` shows all of it.\n",
            in_a_shell(&at)
        ));
    }
    Some(says)
}

/// Whether one side made the file, so that the other has nothing to delete.
fn made_by_one(file: &NotMarked) -> bool {
    [&file.on_branch, &file.in_change].contains(&&SideDid::NeverHadIt)
}

/// A word as a shell takes it.
fn in_a_shell(word: &str) -> String {
    let is_plain = |it: char| it.is_alphanumeric() || "._-/:".contains(it);
    match word.chars().all(is_plain) {
        true => word.to_string(),
        false => format!("'{}'", word.replace('\'', r"'\''")),
    }
}

/// A file's name as `rm` takes it: one that begins with a dash is no option.
fn for_rm(name: &str) -> String {
    let word = in_a_shell(name);
    match name.starts_with('-') {
        true => format!("-- {word}"),
        false => word,
    }
}

/// Whether a file is named that the agent's tools don't reach. `fitted` is as
/// the agent sees it.
fn names_one_outside(fitted: &Fitted) -> bool {
    let named = fitted.not_marked.iter().flat_map(|file| &file.named_by);
    let mut all = fitted.clashed.iter().chain(named);
    all.any(|file| file.starts_with(".."))
}

/// What the agent is told when its change was fitted to the branch.
pub(super) fn told(fitted: &Fitted) -> String {
    let fitted = &fitted.as_seen_by_the_agent();
    let marked = fitted.clashed.iter();
    let marked = marked.filter(|file| {
        let mut others = fitted.not_marked.iter();
        !others.any(|other| other.path == **file)
    });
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
            "\n\nThese clash too, and nothing in them shows it. Each was left as one side has \
             it:\n\n{}\nA file that one side deleted was mostly deleted on purpose, so find out why before you keep it. \
             Before you delete one, look at the files that still name it, and search for others that \
             use it. Where one does, keep the file, or change what uses it, and say so. Where your own work \
             needs something from it, move that into a file that stays before you delete it. Without the \
             `bash` tool you can't delete: leave the file then, and say that it is to go. Name \
             each of these files in your answer, and say what you did with it: the user can't see \
             it in the files.",
            list(&fitted.not_marked, |file| whose(file, fitted))
        ));
    }
    let brought = fitted.not_marked.iter();
    let brought: Vec<_> = brought
        .take(MOST_SHOWN)
        .filter_map(|file| brought_in(file, &fitted.side))
        .collect();
    if !brought.is_empty() {
        says.push_str(&format!(
            "\n\nThis is what the branch changed since you began, in files that you have no more. \
             It has to stay. Where you moved the code to another file, make the same change \
             there.\n\n{}",
            brought.join("\n")
        ));
    }
    if names_one_outside(fitted) {
        says.push_str(
            "\n\nA file whose name begins with `../` is outside the folder that you work in, and \
             you can't change it. Where one needs a change, name it in your answer and say what \
             the user has to change there.",
        );
    }
    if !fitted.commits.is_empty() {
        says.push_str("\n\nThe commits on the branch that changed these files are named:\n\n");
        for commit in &fitted.commits {
            says.push_str(&format!("- {commit}\n"));
        }
    }
    says.push_str(
        "\n\nPut it right, so that both changes do what they are for, and leave no mark behind. \
         What your task asked for still has to be there when you are done: that the branch took \
         away something you used is no reason to take your own work out. \
         Add to a file that is there with `edit_file`. Don't write it anew: what you leave out \
         is lost. Where only one of them can stay, keep what the branch has, unless your task \
         can't be done then. After your last change, run all of the project's tests if you can, and not \
         only those of the files you changed: what the branch brought may use them. To delete a \
         file is a change too, so run them again after it. When a test \
         fails that the branch brought or changed, change your code and not what that test \
         expects. Where it only names what you moved, have it name the new place. Say at the end \
         what you chose in each place.",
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
            names(&fitted.as_seen_by_the_agent().clashed)
        ));
    }
    Some(says)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::note::wrap;
    use crate::worktrees::FileDiff;

    fn clash(side: &str) -> Fitted {
        Fitted {
            side: side.to_string(),
            agents_side: "c3".to_string(),
            clashed: vec!["tea.txt".into()],
            not_marked: vec![NotMarked {
                path: "tea.txt".into(),
                on_branch: SideDid::Deleted,
                in_change: SideDid::Changed,
                named_by: vec!["shop.txt".into()],
                branch_diff: None,
            }],
            commits: Vec::new(),
            has_answer: false,
            branch_tests: Vec::new(),
            inside: PathBuf::new(),
        }
    }

    #[test]
    fn an_agent_hears_whose_file_is_there() {
        let mut fitted = clash("a1");
        let yours = told(&fitted);
        let deleted = "- tea.txt: the branch deleted it, and you changed it. Yours is there now. \
                       Delete it, unless your task needs it. To delete it, run `rm tea.txt`. The \
                       branch's commit a1 does not have it: only `git show c3:./tea.txt` shows \
                       it. shop.txt still names it.";
        assert!(yours.contains(deleted), "{yours}");
        assert!(!yours.contains("git's marks"), "{yours}");
        for rule in ["with `edit_file`", "run all of the project's tests"] {
            assert!(yours.contains(rule), "{rule}: {yours}");
        }
        assert!(
            yours.contains("keep the file, or change what uses it"),
            "{yours}"
        );
        let mut says = |on_branch, in_change| {
            let path = "tea.txt".into();
            fitted.not_marked = vec![NotMarked {
                path,
                on_branch,
                in_change,
                named_by: Vec::new(),
                branch_diff: None,
            }];
            told(&fitted)
        };
        let gone = says(SideDid::Changed, SideDid::Deleted);
        let whose = "The branch's is there now. Delete it if your task needs it gone. To delete \
                     it, run `rm tea.txt`. Your commit c3 does not have it: only `git show \
                     a1:./tea.txt` shows it.\n";
        assert!(gone.contains(whose), "{gone}");
        // So that the rule at the end is the same one.
        let rule = "keep what the branch has, unless your task can't be done then";
        assert!(gone.contains(rule), "{gone}");
        let new = says(SideDid::NeverHadIt, SideDid::RenamedFrom("chai.txt".into()));
        let whose = "the branch never had it, and you renamed chai.txt to it. Yours is there now. ";
        assert!(new.contains(whose), "{new}");
        let both = says(SideDid::Changed, SideDid::Changed);
        assert!(both.contains(
            "The branch's is there now, and yours is not. `git show \
                               c3:./tea.txt` shows yours."
        ));
        fitted.clashed = vec!["chai.txt".into()];
        let old = told(&fitted);
        assert!(old.contains("Nothing is there by this name."), "{old}");
    }

    #[test]
    fn an_agent_sees_what_the_branch_changed_in_a_file_that_it_deleted() {
        let mut fitted = clash("a1");
        assert!(!told(&fitted).contains("It has to stay"));
        let file = &mut fitted.not_marked[0];
        (file.on_branch, file.in_change) = (SideDid::Changed, SideDid::Deleted);
        file.branch_diff = Some(FileDiff {
            text: "diff --git a/tea.txt b/tea.txt\n--- a/tea.txt\n+++ b/tea.txt\n@@ -1 +1 @@\n-old\n+fresh\n"
                .into(),
            is_cut: false,
        });
        let says = told(&fitted);
        let shown = "make the same change there.\n\nIn tea.txt:\n\n    @@ -1 +1 @@\n    -old\n    \
                     +fresh\n";
        assert!(says.contains(shown), "{says}");
        assert!(!says.contains("There is more"), "{says}");
        assert!(
            says.contains("change your code and not what that test expects"),
            "{says}"
        );

        let long = format!("@@ -1 +1 @@\n{}", "+a line\n".repeat(200));
        fitted.not_marked[0].branch_diff = Some(FileDiff {
            text: long.into(),
            is_cut: false,
        });
        let says = told(&fitted);
        assert_eq!(says.matches("+a line").count(), MOST_LINES - 1);
        assert!(
            says.contains("`git diff a1~1 a1 -- tea.txt` shows all"),
            "{says}"
        );
    }

    /// Its shell starts in the person's folder, which may be one inside the
    /// repository.
    #[test]
    fn files_are_named_from_where_the_agent_works() {
        let mut fitted = clash("a1");
        fitted.inside = "web/shop".into();
        fitted.clashed = vec!["web/shop/src/tea.txt".into()];
        fitted.not_marked[0].path = "web/shop/src/tea.txt".into();
        fitted.not_marked[0].named_by = vec!["web/menu.txt".into(), "docs/a.md".into()];
        let says = told(&fitted);
        for part in [
            "- src/tea.txt: the branch deleted it",
            "run `rm src/tea.txt`",
            "../menu.txt, ../../docs/a.md still name it.",
            "only `git show c3:./src/tea.txt` shows it",
            "begins with `../` is outside the folder",
        ] {
            assert!(says.contains(part), "{part}: {says}");
        }
        assert!(!told(&clash("a1")).contains("is outside the folder"));
        assert!(!says.contains("web/shop"), "{says}");
        let history = [Message::user("Sell tea")];
        let news = news(&history, "More", Some(&fitted)).expect("it is another");
        assert!(news.contains("- src/tea.txt\n"), "{news}");
    }

    #[test]
    fn a_files_name_is_one_word_to_a_shell() {
        for (name, word) in [
            ("src/old_export.py", "src/old_export.py"),
            ("my tea.txt", "'my tea.txt'"),
            ("-rf", "-- -rf"),
            ("-a b", "-- '-a b'"),
            ("it's;x", r"'it'\''s;x'"),
        ] {
            assert_eq!(for_rm(name), word);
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
