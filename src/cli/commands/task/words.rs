//! What a terminal says about tasks and what they changed.

use std::path::{Path, PathBuf};

use crate::accounting::Allowance;
use crate::approval::make_safe;
use crate::cli::chat_ui::chats_view::{place_said, who_answers};
use crate::cli::chat_ui::{grouped, usd};
use crate::cli::program_name;
use crate::cli::projects::{folder_in, limit};
use crate::cli::settings::tilde;
use crate::projects::work::{
    CheckOutcome, CheckStep, EndedBy, ProjectView, Spending, Task, TaskError, TaskNow, TaskStage,
    TaskView, Undecided,
};
use crate::projects::FoundProject;
use crate::worktrees::{
    Change, ChangedFile, HowChanged, LeftOut, MadeOf, MergeAs, NotKept, NotMarked, NotMerged,
};

/// `text` in one line that a terminal can show.
pub(super) fn line_of(text: &str) -> String {
    let words: Vec<_> = text.split_whitespace().collect();
    make_safe(&words.join(" "))
}

fn name(path: &Path) -> String {
    line_of(&path.to_string_lossy())
}

/// How far a task is, in a word or two, and what there is to add.
pub(super) fn row(view: &TaskView) -> (&'static str, Option<String>) {
    match &view.now {
        TaskNow::Elsewhere => return ("open elsewhere", None),
        TaskNow::Asks(_) | TaskNow::Starting | TaskNow::Working | TaskNow::Stopping => {
            return ("at work", None);
        }
        TaskNow::Checking(CheckStep::WithoutTheChange) => {
            return (
                "being checked",
                Some("failed, and runs without the change now".to_string()),
            )
        }
        TaskNow::Checking(CheckStep::SecondAgent) => {
            return ("being checked", Some("by a second agent".to_string()))
        }
        TaskNow::Checking(_) => return ("being checked", None),
        _ => {}
    }
    match &view.task.stage {
        TaskStage::Waiting => ("not begun", None),
        TaskStage::Working if view.now == TaskNow::Open => ("at work", None),
        TaskStage::Working | TaskStage::BrokenOff => ("broken off", cut_off(&view.task)),
        TaskStage::Stopped => ("stopped", None),
        TaskStage::Failed { why } => ("failed", Some(line_of(why))),
        TaskStage::Answered { .. } => match view.task.check.as_ref().map(|it| &it.outcome) {
            Some(CheckOutcome::Passed) => ("checked", None),
            Some(CheckOutcome::Failed(_)) => ("check failed", None),
            Some(CheckOutcome::Undecided(why)) => ("not checked", Some(line_of(&why.to_string()))),
            _ => ("answered", None),
        },
        TaskStage::Merged {
            branch,
            commit: Some(commit),
        } => {
            let short = commit.get(..8).unwrap_or(commit);
            let into = format!("into {} as {short}", line_of(branch));
            ("merged", Some(into))
        }
        TaskStage::Merged { commit: None, .. } => ("merged", Some("as edits".to_string())),
        TaskStage::Kept { branch } => ("kept", Some(format!("as {}", line_of(branch)))),
        TaskStage::ThrownAway => ("thrown away", None),
        TaskStage::Closed => ("closed", None),
        TaskStage::WorktreeGone => ("worktree gone", None),
    }
}

/// What is known of the work of a task whose program ended.
fn cut_off(task: &Task) -> Option<String> {
    let says = match &task.check.as_ref()?.outcome {
        CheckOutcome::Undecided(Undecided::NotFinished { failed: None }) => {
            "its check has not finished"
        }
        CheckOutcome::Undecided(Undecided::NotFinished { .. }) => {
            "its check has failed, and has not finished"
        }
        CheckOutcome::Failed(_) => "its last check failed",
        _ => return None,
    };
    Some(says.to_string())
}

/// What was used and what may be, as in `used $0.21 of $2.50, 14,000 tokens`.
pub(in crate::cli::commands) fn amount(spending: &Spending) -> String {
    let most = spending.budget;
    if spending.microusd == 0 && spending.tokens == 0 && most == Allowance::default() {
        return "used nothing yet".to_string();
    }
    let of = |most: Option<String>| most.map_or_else(String::new, |most| format!(" of {most}"));
    let dollars = format!("{}{}", usd(spending.microusd), of(most.microusd.map(usd)));
    let tokens = format!(
        "{}{} tokens",
        grouped(spending.tokens),
        of(most.tokens.map(grouped))
    );
    match (spending.is_unpriced, spending.microusd, most.microusd) {
        // There is nothing to say in dollars.
        (true, 0, None) => format!("used {tokens}, which have no price"),
        (true, ..) => format!("used {dollars}, {tokens}, some of them without a price"),
        (false, ..) => format!("used {dollars}, {tokens}"),
    }
}

/// A part of what was used, as in `$0.02 of that, 3,000 tokens`.
fn of_that(part: &Spending) -> String {
    let (dollars, tokens) = (usd(part.microusd), grouped(part.tokens));
    match (part.is_unpriced, part.microusd) {
        (true, 0) => format!("{tokens} tokens of that, which have no price"),
        (true, _) => format!("{dollars} of that, {tokens} tokens, some of them without a price"),
        (false, _) => format!("{dollars} of that, {tokens} tokens"),
    }
}

/// The tasks of `project`, a line for each.
pub(in crate::cli::commands) fn listed(project: &ProjectView, tasks: &[&TaskView]) -> Vec<String> {
    let agent = |view: &TaskView| {
        let agent = view.task.agent.as_deref();
        agent.map_or_else(|| "-".to_string(), line_of)
    };
    let wide = |of: &dyn Fn(&TaskView) -> usize| {
        let all = tasks.iter().map(|view| of(view));
        all.max().unwrap_or_default()
    };
    let numbers = wide(&|view| view.task.number.to_string().len());
    let stages = wide(&|view| row(view).0.len());
    let agents = wide(&|view| agent(view).chars().count());
    let line = |view: &TaskView| {
        let (number, agent) = (view.task.number, agent(view));
        let (stage, more) = row(view);
        let title = line_of(&view.task.title);
        let used = view.spending.microusd;
        let used = (used > 0).then(|| usd(used));
        let place = folder_in(project, &view.task.folder);
        let place = place.map(|place| format!("in {place}"));
        let more = place.into_iter().chain(used).chain(more);
        let more: String = more.map(|more| format!(" · {more}")).collect();
        format!("{number:>numbers$}  {stage:<stages$}  {agent:<agents$}  {title}{more}")
    };
    tasks.iter().map(|view| line(view)).collect()
}

/// One task, with what was asked and what the agent said.
pub(super) fn shown(view: &TaskView) -> Vec<String> {
    let task = &view.task;
    let (stage, more) = row(view);
    let more = more.map_or_else(String::new, |more| format!(" · {more}"));
    let who = match &task.agent {
        Some(agent) => format!("{} on {}", line_of(agent), line_of(&task.provider)),
        None => format!("no agent, on {}", line_of(&task.provider)),
    };
    let folder = tilde(&task.folder);
    let folder = line_of(&folder);
    let place = match (task.writes, &task.worktree) {
        (true, Some(_)) => format!("In a worktree of its own, made from {folder}"),
        (true, None) => format!("In {folder}"),
        (false, _) => format!("Only reads {folder}"),
    };
    let place = match task.from_task {
        Some(from) => format!("{place}, with what task {from} had changed"),
        None => place,
    };
    let mut lines = vec![
        format!("Task {}  {}", task.number, line_of(&task.title)),
        format!("{stage}{more} · {who} · {}", amount(&view.spending)),
        place,
    ];
    if view.spent_on_checks.tokens > 0 {
        let used = of_that(&view.spent_on_checks);
        lines.push(format!("The agent that checks its work used {used}"));
    }
    if let Some(own) = task.budget.and_then(limit) {
        lines.push(format!("It has a limit of its own: {own}"));
    }
    if view.chat_is_gone {
        lines.push("Its chat was deleted, so it can't go on.".to_string());
    } else if let Some(goes_on) = goes_on(view) {
        lines.push(goes_on);
    }
    lines.push(String::new());
    lines.push(make_safe(task.words.trim()));
    if let TaskStage::Answered { said } = &task.stage {
        lines.push(String::new());
        lines.push("It answered:".to_string());
        lines.push(make_safe(said.trim()));
    }
    lines
}

/// How a task that broke off goes on.
fn goes_on(view: &TaskView) -> Option<String> {
    let task = &view.task;
    let rests = view.now == TaskNow::AtRest;
    if !rests || task.conversation.is_none() || task.stage != TaskStage::BrokenOff {
        return None;
    }
    let (program, number) = (program_name(), task.number);
    let check = task.check.as_ref().map(|check| &check.outcome);
    let is_cut_off = matches!(
        check,
        Some(CheckOutcome::Undecided(Undecided::NotFinished { .. }))
    );
    let when = match task.ended_by {
        Some(EndedBy::ThePersonLeft) if is_cut_off => "You left before its work was checked.",
        Some(EndedBy::ThePersonLeft) => "You left while its agent worked.",
        _ if is_cut_off => "The program ended before the check of its work did.",
        _ => "The program ended while its agent worked.",
    };
    let on = match is_cut_off {
        true => "checks it again",
        false => "has it go on where it was",
    };
    Some(format!("{when} `{program} task start {number}` {on}."))
}

/// The files that differ, after a line that counts them.
pub(super) fn changed(files: &[ChangedFile]) -> Vec<String> {
    if files.is_empty() {
        return vec!["It changed no files.".to_string()];
    }
    let count = match files.len() {
        1 => "It changed 1 file:".to_string(),
        many => format!("It changed {many} files:"),
    };
    let wide = files.iter().map(|file| name(&file.path).chars().count());
    let wide = wide.max().unwrap_or_default();
    let lines = files.iter().map(|file| {
        let lines = file.lines.map(|(added, gone)| format!("+{added} -{gone}"));
        let lines = lines.unwrap_or_else(|| "not text".to_string());
        let how = match &file.how {
            HowChanged::Added => ", new".to_string(),
            HowChanged::Edited => String::new(),
            HowChanged::Deleted => ", deleted".to_string(),
            HowChanged::Renamed(was) => format!(", was {}", name(was)),
        };
        format!("  {:<wide$}  {lines}{how}", name(&file.path))
    });
    std::iter::once(count).chain(lines).collect()
}

/// What of the agent's files is in no merge and no branch.
pub(super) fn left(change: &Change) -> impl Iterator<Item = String> + '_ {
    change.left_out.iter().map(|left| match left {
        LeftOut::Repository(at) => format!(
            "{} is a repository of its own. It is no part of the change and goes with the \
             worktree.",
            name(at)
        ),
        LeftOut::TooLarge(at) => format!(
            "{} is too large for git. It is no part of the change and goes with the worktree.",
            name(at)
        ),
    })
}

/// The most files that git ignores that are named in one line.
const MOST_NAMED: usize = 5;

/// That git ignores files in the task's worktree, and which ones. Nothing that
/// the person can do with the change saves them.
pub(super) fn ignored(change: &Change) -> Option<String> {
    let ignored = change.ignored.as_ref()?;
    let mut said: Vec<_> = ignored
        .files
        .iter()
        .take(MOST_NAMED)
        .map(|file| name(file))
        .collect();
    let more = ignored.files.len() - said.len() + ignored.more;
    if more > 0 {
        said.push(format!("{more} more"));
    }
    let last = said.pop()?;
    let files = match said.is_empty() {
        true => last,
        false => format!("{} and {last}", said.join(", ")),
    };
    Some(format!(
        "The worktree has files that git ignores: {files}. They are no part of the change, and go \
         with the worktree.",
    ))
}

/// The same while the person can still save them, with where they are.
pub(super) fn ignored_until_then(change: &Change) -> Option<String> {
    let top = tilde(&change.ignored.as_ref()?.top);
    let says = ignored(change)?;
    let top = line_of(&top);
    Some(format!(
        "{says} Copy what you need out of {top} before you decide."
    ))
}

/// What there is to know of the changes that this one began with.
pub(super) fn began(change: &Change) -> impl Iterator<Item = String> + '_ {
    let after = change.after.iter().filter(|after| after.has_changed);
    let since = after.map(|after| {
        let first = line_of(&after.made_for).replacen("task", "Task", 1);
        format!("{first} has changed since this one began, which has what that was then.")
    });
    let brings = change.brings.iter().map(|one| {
        let whose = line_of(&one.made_for);
        match &one.kept_as {
            None => format!("It brings the work of {whose}, which you threw away."),
            Some(branch) => format!(
                "It brings the work of {whose}, which you kept as the branch {}.",
                line_of(branch)
            ),
        }
    });
    let fitted = change.fitted.iter().flat_map(|fitted| {
        let files: Vec<_> = fitted.clashed.iter().map(|file| name(file)).collect();
        let does = match fitted.has_answer {
            true => "Its agent fitted it to your branch.",
            false => "Its agent has to fit it to your branch, or is at it.",
        };
        let both = format!("{does} Both had changed {}.", files.join(", "));
        let unseen = fitted.not_marked.iter();
        let unseen = unseen.map(|file| one_sided(file, fitted.has_answer, change));
        std::iter::once(both)
            .chain(unseen)
            .chain(tests_changed(&fitted.branch_tests))
    });
    since.chain(brings).chain(fitted)
}

/// That the fitted change takes lines from tests that the branch brought. A
/// check passes too where the agent changed what they expect.
fn tests_changed(tests: &[PathBuf]) -> Option<String> {
    let mut named: Vec<_> = tests.iter().take(MOST_NAMED).map(|it| name(it)).collect();
    if tests.len() > MOST_NAMED {
        named.push(format!("{} more", tests.len() - MOST_NAMED));
    }
    (!named.is_empty()).then(|| {
        format!(
            "It changes lines of tests that your branch brought or changed: {}. See whether they \
             still expect what you want.",
            named.join(", ")
        )
    })
}

/// What became of a file that clashed where git could not show it. Nothing in
/// the files says so, and what one side did may be lost.
fn one_sided(file: &NotMarked, has_answer: bool, change: &Change) -> String {
    let (at, theirs, agents) = (name(&file.path), &file.on_branch, &file.in_change);
    let theirs = line_of(&theirs.to_string());
    let did = format!("{at}: your branch {theirs}, and the agent {agents}.");
    let did = line_of(&did);
    if !has_answer {
        return did;
    }
    let now = match change.made_of(file) {
        MadeOf::StaysAway => "It stays away.",
        MadeOf::ComesBack => "This change brings it back.",
        MadeOf::New => "This change adds it.",
        MadeOf::AsOnBranch => "It stays as your branch has it.",
        MadeOf::Deleted => "This change deletes it.",
        _ => "This change has another version of it.",
    };
    let is_gone = matches!(change.made_of(file), MadeOf::Deleted | MadeOf::StaysAway);
    match file.still_named().filter(|_| is_gone) {
        Some(named) => format!("{did} {now} {}", line_of(&named)),
        None => format!("{did} {now}"),
    }
}

/// Which change a task has, now that the person went back or forth.
pub(super) fn went_back(number: u32, now: &Change) -> String {
    let program = program_name();
    let (has, other) = match now.fitted {
        None => (
            "its change from before it was fitted to your branch",
            "What its agent did since is kept",
        ),
        Some(_) => (
            "the change that was fitted to your branch",
            "The one from before is kept",
        ),
    };
    format!("Task {number} has {has}. {other}: `{program} task fit {number} --back` swaps them.")
}

/// Which tasks keep the work of one that is thrown away.
pub(super) fn kept_by(tasks: &[u32]) -> Option<String> {
    let named: Vec<_> = tasks.iter().map(ToString::to_string).collect();
    Some(match named.as_slice() {
        [] => return None,
        [one] => format!("Task {one} began with this and keeps it: merging that one brings both."),
        many => format!(
            "Tasks {} began with this and keep it: merging one of them brings both.",
            many.join(", ")
        ),
    })
}

/// What the person can do about a change.
pub(super) fn after(number: u32, change: &Change) -> Option<String> {
    let program = program_name();
    if change.files.is_empty() {
        let closes = match change.ignored {
            None => format!("`{program} task close {number}` is done with it"),
            Some(_) => format!(
                "`{program} task close {number} --lose-ignored` is done with it, with the files \
                 that git ignores"
            ),
        };
        // An agent that fitted its change may have dropped it too soon.
        return Some(match change.fitted.is_some() && change.has_other_version {
            true => format!(
                "Nothing of it is left to merge. `{program} task fit {number} --back` puts the \
                 change from before back, and {closes} and with that one."
            ),
            false => format!("{closes}."),
        });
    }
    Some(match &change.fits {
        Ok(into) => {
            let branch = line_of(&into.branch);
            let merges = format!("`{program} task merge {number}");
            let merges = match change.ignored {
                None => format!("{merges}` commits them on {branch}"),
                Some(_) => format!(
                    "{merges} --lose-ignored` commits them on {branch}, without the files that \
                     git ignores"
                ),
            };
            format!("`{program} task diff {number}` shows the lines, and {merges}.")
        }
        Err(_) => {
            let why = not_fitting(number, change);
            format!("{}.", why.replacen("task", "Task", 1))
        }
    })
}

/// What an agent went without, because these calls needed a yes and nobody
/// could be asked.
pub(super) fn nobody_allowed(number: u32, refused: &[&str]) -> Option<String> {
    let calls = match refused.len() {
        0 => return None,
        1 => "1 call was".to_string(),
        many => format!("{many} calls were"),
    };
    let mut tools: Vec<_> = refused.iter().map(|tool| line_of(tool)).collect();
    tools.sort();
    tools.dedup();
    let program = program_name();
    Some(format!(
        "{calls} refused, because nobody could be asked here: {}. The answer does without. \
         `{program} task open {number}` asks you, and `--approval auto` before `task` lets them run.",
        tools.join(", ")
    ))
}

/// Why a change can't be committed on the branch as it is, and what can be
/// done.
pub(super) fn not_fitting(number: u32, change: &Change) -> String {
    let program = program_name();
    let Err(why) = &change.fits else {
        return String::new();
    };
    let why_not = make_safe(&why.to_string());
    let instead = match why {
        NotMerged::Nothing if change.files.is_empty() => {
            format!("`{program} task close {number}` is done with it")
        }
        _ if change.goes_to(&MergeAs::Edits).is_some() => {
            format!("`{program} task merge {number} --as-edits` puts it in your files")
        }
        NotMerged::Clashes(_) => format!(
            "`{program} task fit {number}` has its agent fit it to your branch, and `{program} \
             task keep {number} BRANCH` keeps it as a branch, for you to merge with git"
        ),
        NotMerged::StillClashes(_) => {
            format!("`{program} task fit {number}` tells its agent once more")
        }
        NotMerged::OtherBranch { now: None } => "Switch to a branch first".to_string(),
        NotMerged::NobodyToCommitAs => {
            "Set `user.name` and `user.email` in git, or merge with `--as-edits`".to_string()
        }
        NotMerged::ComesAfter { .. } => "Merge that one or throw it away first".to_string(),
        NotMerged::InTheWay(_) => "Commit that or move it, and merge again".to_string(),
        _ => "Put that right first. Nothing is lost meanwhile".to_string(),
    };
    format!("task {number} can't be merged as it is: {why_not}. {instead}")
}

/// What became of a task that the person decided about.
pub(super) fn settled(task: &Task) -> String {
    let number = task.number;
    match &task.stage {
        TaskStage::Merged {
            branch,
            commit: Some(commit),
        } => format!(
            "Task {number} is merged into {} as the commit {}.",
            line_of(branch),
            commit.get(..8).unwrap_or(commit)
        ),
        TaskStage::Merged { commit: None, .. } => {
            format!("The change of task {number} is in your files now. Commit it yourself.")
        }
        TaskStage::Kept { branch } => {
            format!("Task {number} is kept as the branch {}.", line_of(branch))
        }
        TaskStage::ThrownAway => format!("Task {number} is thrown away."),
        _ => format!("Task {number} is closed."),
    }
}

/// Why nothing was done, and what the person can do about it.
pub(in crate::cli::commands) fn not_done(
    project: &FoundProject,
    number: Option<u32>,
    why: &TaskError,
) -> String {
    let program = program_name();
    let key = &project.key;
    let number = number.map_or_else(|| "NUMBER".to_string(), |number| number.to_string());
    let said = make_safe(&why.to_string());
    match why {
        TaskError::NoSuchTask => {
            format!("{key} has no task {number}. `{program} task list --all` lists them")
        }
        TaskError::NotItsFolder { .. } => {
            format!("{said}. `{program} project show {key}` lists its folders")
        }
        TaskError::NoAgent { .. } => format!(
            "{said}. `{program} agent list` lists your agents, and `{program} project show {key}` \
             says who is on the team"
        ),
        TaskError::MayNotSee { .. } => {
            format!("{said}. `{program} project edit {key} --providers NAMES` changes that")
        }
        TaskError::NewPlace(place) => {
            let [was, _] = place_said(&format!("Task {number}"), place);
            format!(
                "{was} This message would take the whole chat to {}. Nothing was sent. \
                 `--elsewhere` sends it there",
                who_answers(place)
            )
        }
        TaskError::OpenElsewhere => {
            format!("{said}. Wait until its agent has answered there, or stop it there")
        }
        TaskError::IsOver => format!(
            "you are done with task {number} already. `{program} task show {number}` says what \
             became of it"
        ),
        TaskError::HasBegun => {
            format!("{said}. `{program} task say {number} \"...\"` tells its agent more")
        }
        TaskError::HasChange => format!(
            "{said}. `{program} task merge {number}`, `keep` or `throw-away` does one of these"
        ),
        TaskError::NotABranch(NotKept::NobodyToCommitAs)
        | TaskError::NotMerged(NotMerged::NobodyToCommitAs) => {
            format!("{said}. Set `user.name` and `user.email` in git")
        }
        _ => said,
    }
}

/// A line of a difference, for a terminal.
pub(super) fn diff_line(line: &str) -> String {
    // A tab is one that is seen as such, and not a sign that nobody sees.
    make_safe(&line.replace('\t', "    "))
}
