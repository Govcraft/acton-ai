//! The project's command says whether a task's work is right.
#![cfg(unix)]

#[path = "project_tasks/shop.rs"]
mod shop;

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use acton_ai::accounting::SpendCarried;
use acton_ai::agents::{AgentFile, AgentSource, SaveAgent, SaveAgentTo};
use acton_ai::agreements::Answer;
use acton_ai::approval::desk;
use acton_ai::prelude::*;
use acton_ai::projects::work::{
    AnswerCheck, CheckFailure, CheckOutcome, CheckStep, CheckTask, EnterProject, FitTask,
    LookAtChecks, ProjectView, StopTrials, TaskCheck, TaskError, TaskNow, TaskStage, TryCheck,
    Undecided,
};
use acton_ai::projects::CheckCommands;
use acton_ai::session::asked::AnswerCall;
use acton_ai::session::row::{AskedBy, What};

use acton_sandbox::{ProcessSandbox, ProcessSandboxConfig};
use serde_json::json;
use shop::*;

/// Fails on a bad file, and says how to put it right.
const NOT_BAD: &str = "! grep bad note.txt || { echo 'do: write note.txt good'; exit 1; }";

/// What runs the commands: this program's own `main` is the test harness's.
const WORKER: &str = env!("CARGO_BIN_EXE_acton-ai");

/// The same command where a person has a sandbox: in a process of its own.
#[tokio::test]
async fn in_the_sandbox_it_may_take_long_and_leaves_nothing_behind() {
    let dir = tempfile::tempdir().expect("a folder");
    let config = ProcessSandboxConfig {
        timeout: Duration::from_secs(30),
        ..ProcessSandboxConfig::default()
    };
    let runner = Path::new(env!("CARGO_BIN_EXE_acton-ai")).to_path_buf();
    let sandbox = ProcessSandbox::new(runner, config).leaving_nothing_behind();
    let run = |command: &str, millis: u64| {
        let asked = json!({ "command": command, "millis": millis });
        sandbox.execute_in(Some(dir.path()), "run_check", asked)
    };
    let behind = "(sleep 1; touch survived) & pwd; echo wrong >&2; exit 3";
    let ran = run(behind, 20_000).await.expect("it runs");
    assert_eq!(ran["end"], json!({ "exited": 3 }), "{ran}");
    let printed = ran["printed"].as_str().expect("text");
    let here = dunce::canonicalize(dir.path()).expect("it is there");
    assert!(printed.contains(&here.display().to_string()), "{printed}");
    assert!(printed.contains("wrong"), "{printed}");
    let ran = run("echo before; sleep 20", 500).await.expect("it runs");
    assert_eq!(ran["end"], json!("time_up"), "{ran}");
    assert_eq!(ran["printed"], json!("before\n"), "{ran}");
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(!dir.path().join("survived").exists());
}

impl Machine {
    /// An app whose project has this check, which the person agreed to.
    async fn checked_by(&self, command: &str) -> App {
        let app = self.not_agreed(command).await;
        let agreed = app.says(&self.shop(), command, Answer::Use).await;
        agreed.expect("it is kept");
        app
    }

    async fn not_agreed(&self, command: &str) -> App {
        let check = CheckCommands::One(command.to_string());
        let answers = self.root().join("agreed.jsonl");
        self.app_with(
            |project| project.check = Some(check),
            |config| config.agreed_in(answers).checks_run_by(WORKER),
        )
        .await
    }

    /// A command that says that it began, waits until `name` is there, and
    /// then does `more`.
    fn waits_for(&self, name: &str, more: &str) -> String {
        let root = self.root();
        let root = root.display();
        format!("touch '{root}/began'; until [ -e '{root}/{name}' ]; do sleep 0.02; done; {more}")
    }

    async fn began(&self) {
        let began = self.root().join("began");
        let begins = async {
            while !began.exists() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(PATIENCE, begins)
            .await
            .expect("the command begins");
    }

    fn lets(&self, name: &str) {
        std::fs::write(self.root().join(name), "").expect("written");
    }
}

impl App {
    async fn says(&self, folder: &Path, command: &str, answer: Answer) -> Result<(), TaskError> {
        let answer = AnswerCheck {
            folder: folder.to_path_buf(),
            command: command.to_string(),
            answer,
        };
        self.work.ask(answer).await.expect("it answers").result
    }

    async fn checks(&self, number: u32) -> Result<(), TaskError> {
        let checked = self.work.ask(CheckTask { number }).await;
        checked.expect("it answers").result.map(drop)
    }

    /// What came of the check of a task, once its agent has answered.
    async fn check_of(&self, number: u32) -> TaskCheck {
        let task = self.answered(number).await;
        task.check.expect("it was checked")
    }

    async fn is_checked(&self, number: u32) -> ProjectView {
        let is_checked = |view: &ProjectView| {
            view.task(number)
                .is_some_and(|one| matches!(one.now, TaskNow::Checking(_)))
        };
        self.once(is_checked).await
    }

    /// Who asked each question in a task's chat.
    async fn asked_by(&self, number: u32) -> Vec<AskedBy> {
        let runs = self.open(number).await.expect("it is open");
        let view = runs.session.view();
        let asked = view.rows.iter().filter_map(|row| match &row.what {
            What::Question(question) => Some(question.by),
            _ => None,
        });
        asked.collect()
    }
}

#[tokio::test]
async fn work_that_is_right_passes() {
    let machine = Machine::new();
    let app = machine
        .checked_by("echo looked; grep -q cocoa note.txt")
        .await;
    let one = app.hands_out("write note.txt cocoa").await;
    let check = app.check_of(one).await;
    assert_eq!(check.outcome, CheckOutcome::Passed);
    assert_eq!((check.printed.as_str(), check.sent_back), ("looked", 0));
    // It is about the change that the person can merge now.
    let change = app.change(one).await.expect("it is looked at");
    assert_eq!(check.of.as_ref(), Some(&change.id));
    assert!(check.wrote.is_empty());

    // What came of it stays when the person comes back to the task.
    app.stop(one).await.expect("its chat is closed");
    drop(app.open(one).await.expect("it is open again"));
    let is_open = |view: &ProjectView| {
        view.task(one)
            .is_some_and(|one| one.now == TaskNow::Open && one.runs.is_some())
    };
    app.once(is_open).await;
    // All that its chat says has been noted by then.
    let back = app.stop(one).await.expect("its chat is closed");
    assert_eq!(back.check.as_ref(), Some(&check));

    // Who changed nothing is not checked.
    let two = app.hands_out("hello").await;
    let check = app.check_of(two).await;
    assert_eq!(check.outcome, CheckOutcome::NothingToCheck);
    app.ends().await;
}

#[tokio::test]
async fn an_agent_whose_work_fails_puts_it_right() {
    let machine = Machine::new();
    let app = machine.checked_by(NOT_BAD).await;
    let one = app.hands_out("write note.txt bad").await;
    let check = app.check_of(one).await;
    assert_eq!(check.outcome, CheckOutcome::Passed, "{check:?}");
    assert_eq!(check.sent_back, 1);
    let told = machine
        .model
        .heard_last("The project's check")
        .expect("it was told");
    assert!(told.contains("ended with exit code 1"), "{told}");
    let by = app.asked_by(one).await;
    assert_eq!(by, [AskedBy::ThePerson, AskedBy::TheirCheck]);
    // The files were put back before it went on.
    let change = app.change(one).await.expect("it is looked at");
    assert_eq!(change.files.len(), 1);
    app.ends().await;
}

#[tokio::test]
async fn an_agent_is_sent_back_so_often_and_no_more() {
    let machine = Machine::new();
    let app = machine.checked_by("! grep -q bad note.txt").await;
    app.changes(|project| project.check_tries = Some(1)).await;
    let one = app.hands_out("write note.txt bad").await;
    let check = app.check_of(one).await;
    let failed = CheckOutcome::Failed(CheckFailure::Exited(1));
    assert_eq!((check.outcome, check.sent_back), (failed.clone(), 1));

    // A word of the person's begins it anew.
    app.follow_up(one, "write note.txt bad bad")
        .await
        .expect("it is told");
    let asked_by = [
        AskedBy::ThePerson,
        AskedBy::TheirCheck,
        AskedBy::ThePerson,
        AskedBy::TheirCheck,
    ];
    let is_asked = |view: &ProjectView| {
        let task = view
            .task(one)
            .map(|one| (one.now.clone(), one.task.clone()));
        task.is_some_and(|(now, task)| {
            now == TaskNow::Open && task.check.is_some() && task.later.len() == 1
        })
    };
    app.once(is_asked).await;
    assert_eq!(app.asked_by(one).await, asked_by);
    let check = app.check_of(one).await;
    assert_eq!((check.outcome, check.sent_back), (failed, 1));
    app.ends().await;
}

#[tokio::test]
async fn a_check_that_fails_without_the_change_too_decides_nothing() {
    let machine = Machine::new();
    let app = machine
        .checked_by("cat note.txt shop.txt; echo made > made.txt; exit 3")
        .await;
    let one = app.hands_out("write note.txt cocoa").await;
    let check = app.check_of(one).await;
    let why = Undecided::FailsWithoutToo(CheckFailure::Exited(3));
    assert_eq!(check.outcome, CheckOutcome::Undecided(why));
    assert!(check.printed.contains("cocoa"), "{}", check.printed);
    let without = check.printed_without.expect("it ran without it");
    assert!(
        without.contains("tea") && !without.contains("cocoa"),
        "{without}"
    );
    assert_eq!(check.sent_back, 0);
    assert_eq!(app.asked_by(one).await, [AskedBy::ThePerson]);
    // All is there again, and it says which file the agent did not write.
    let folder = app.open(one).await.expect("it is open").folder;
    let note = std::fs::read_to_string(folder.join("note.txt")).expect("read");
    assert_eq!(note.trim(), "cocoa");
    assert_eq!(check.wrote, [Path::new("made.txt")]);
    app.ends().await;
}

#[tokio::test]
async fn a_command_runs_once_the_person_agreed() {
    let machine = Machine::new();
    let ran = machine.root().join("ran");
    let command = format!("touch '{}'", ran.display());
    let app = machine.not_agreed(&command).await;
    let one = app.hands_out("write note.txt cocoa").await;
    let check = app.check_of(one).await;
    let not_agreed = CheckOutcome::Undecided(Undecided::NotAgreed);
    assert_eq!(check.outcome, not_agreed);
    assert!(!ran.exists());

    let looked = app.work.ask(LookAtChecks).await.expect("it answers");
    let commands = looked.result.expect("they are known");
    assert_eq!(commands.len(), 1);
    assert_eq!(
        (&commands[0].command, &commands[0].answer),
        (&command, &None)
    );
    // An answer about another command says nothing about this one.
    let folder = machine.shop();
    let other = app.says(&folder, "true", Answer::Use).await;
    assert_eq!(other, Err(TaskError::NoCheck));
    app.says(&folder, &command, Answer::Use)
        .await
        .expect("it is kept");
    app.checks(one).await.expect("it is checked");
    let passed = |view: &ProjectView| {
        let task = view.task(one).map(|one| one.task.check.clone());
        task.flatten()
            .is_some_and(|check| check.outcome == CheckOutcome::Passed)
    };
    app.once(passed).await;
    assert!(ran.exists());

    // Another command is another question.
    let next = CheckCommands::One("exit 1".to_string());
    app.changes(|project| project.check = Some(next)).await;
    let two = app.hands_out("write note.txt cocoa").await;
    assert_eq!(app.check_of(two).await.outcome, not_agreed);
    app.changes(|project| project.check = None).await;
    assert_eq!(app.checks(two).await.err(), Some(TaskError::NoCheck));
    app.ends().await;
}

#[tokio::test]
async fn a_message_waits_until_the_check_is_over() {
    let machine = Machine::new();
    let command = machine.waits_for("go", "true");
    let app = machine.checked_by(&command).await;
    let one = app.hands_out("write note.txt cocoa").await;
    machine.began().await;
    let view = app.is_checked(one).await;
    let task = &view.task(one).expect("it is there").task;
    // Nobody is told that it answered while it isn't known.
    assert_eq!(task.stage, TaskStage::Working);
    let heard = machine.model.heard.lock().expect("a lock").len();
    app.follow_up(one, "hello").await.expect("it is taken");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(machine.model.heard.lock().expect("a lock").len(), heard);
    machine.lets("go");
    machine.model.hears(heard + 1).await;
    let is_over = |view: &ProjectView| {
        let task = view.task(one);
        task.is_some_and(|one| one.now == TaskNow::Open && one.task.later == ["hello"])
    };
    app.once(is_over).await;
    assert_eq!(app.check_of(one).await.outcome, CheckOutcome::Passed);
    app.ends().await;
}

#[tokio::test]
async fn a_check_that_is_stopped_puts_the_files_back() {
    let machine = Machine::new();
    // It fails with the change, and then waits without it.
    let wait = machine.waits_for("never", "true");
    let command = format!("! grep -q cocoa note.txt && {{ {wait}; }}");
    let app = machine.checked_by(&command).await;
    let one = app.hands_out("write note.txt cocoa").await;
    machine.began().await;
    // The person is told why it takes so long.
    let is_without = |view: &ProjectView| {
        let task = view.task(one);
        task.is_some_and(|one| one.now == TaskNow::Checking(CheckStep::WithoutTheChange))
    };
    app.once(is_without).await;
    let task = app.stop(one).await.expect("it is stopped");
    // It had failed by then, and that is not lost.
    let stopped = CheckOutcome::Undecided(Undecided::NotKnownWithout {
        failed: CheckFailure::Exited(1),
        why: "it was stopped".to_string(),
    });
    assert_eq!(task.check.map(|check| check.outcome), Some(stopped));
    assert!(matches!(task.stage, TaskStage::Answered { .. }));
    // Who hears that it stopped finds the agent's files.
    let change = app.change(one).await.expect("it is looked at");
    assert_eq!(change.files.len(), 1);
    app.ends().await;
}

/// A check that was cut off after the command had failed.
fn has_failed() -> CheckOutcome {
    let failed = Some(CheckFailure::Exited(1));
    CheckOutcome::Undecided(Undecided::NotFinished { failed })
}

#[tokio::test]
async fn a_program_that_dies_while_it_checks_checks_again() {
    let machine = Machine::new();
    let wait = machine.waits_for("go", "true");
    let command = format!("! grep -q cocoa note.txt && {{ {wait}; }}");
    let app = machine.checked_by(&command).await;
    let one = app.hands_out("write note.txt cocoa").await;
    machine.began().await;
    let heard = machine.model.heard.lock().expect("a lock").len();
    app.ai.shutdown().await.expect("it stops");

    machine.lets("go");
    let app = machine.checked_by(&command).await;
    let is_broken = |view: &ProjectView| {
        let task = view.task(one);
        task.is_some_and(|one| one.task.stage == TaskStage::BrokenOff)
    };
    loop {
        if is_broken(&app.look().await) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let view = app.look().await;
    let cut_off = view.task(one).and_then(|one| one.task.check.as_ref());
    assert_eq!(cut_off.map(|check| &check.outcome), Some(&has_failed()));
    app.work.ask(EnterProject).await.expect("it answers");
    let task = app.answered(one).await;
    let failed = CheckOutcome::Failed(CheckFailure::Exited(1));
    // The agent had answered: only the check runs again, and its files are
    // there for that.
    assert_eq!(task.check.map(|check| check.outcome), Some(failed));
    let told = machine.model.heard_last("The project's check");
    assert!(told.is_some());
    assert!(machine.model.heard.lock().expect("a lock").len() > heard);
    app.ends().await;
}

impl App {
    /// Has `name` look at what the others changed.
    async fn is_looked_at_by(&self, name: &str) {
        let mut reviewer = AgentFile::new("reviewer", "Looks closely");
        reviewer.provider = Some("near".to_string());
        // It names what it works with, and not what it says its verdict with.
        reviewer.tools = Some(vec!["read_file".to_string(), "bash".to_string()]);
        let text = reviewer.to_text().expect("it can be written");
        let to = SaveAgentTo::New(AgentSource::Own);
        let saved = self.agents.ask(SaveAgent { to, text }).await;
        saved.expect("it answers").result.expect("it is saved");
        let name = name.to_string();
        self.changes(|project| project.checker = Some(name)).await;
    }
}

#[tokio::test]
async fn a_second_agent_sends_work_back_and_says_why() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.is_looked_at_by("reviewer").await;
    let one = app.hands_out("write note.txt bad").await;
    let check = app.check_of(one).await;
    assert_eq!(check.outcome, CheckOutcome::Passed, "{check:?}");
    assert_eq!((check.command.as_ref(), check.sent_back), (None, 1));
    let said = check.by_agent.expect("it was asked");
    assert_eq!((&*said.agent, &*said.why), ("reviewer", "It is fine."));
    let told = machine.model.heard_last("Another agent, reviewer, looked");
    assert!(told
        .expect("it was told")
        .contains("do: write note.txt good"));

    // It could change nothing, and was told what it is about.
    let asked = machine.model.asked.lock().expect("a lock").clone();
    let mut its = asked
        .iter()
        .filter(|(_, tools)| tools.iter().any(|tool| tool == "verdict"));
    let (system, tools) = its.next_back().expect("it was asked");
    assert_eq!(tools.len(), 3, "{tools:?}");
    assert!(!tools.iter().any(|tool| tool == "bash"), "{tools:?}");
    for part in [
        "Sell tea.",
        "Be kind to customers.",
        "no reason for `failed`",
    ] {
        assert!(system.contains(part), "{part}: {system}");
    }

    // What it used is known apart, and counts for the task.
    let view = app.look().await;
    let task = &view.task(one).expect("it is there").task;
    let tokens = |spent: &SpendCarried| -> u64 {
        spent
            .providers
            .values()
            .map(|used| used.output_tokens)
            .sum()
    };
    let (last, checks) = (tokens(&said.spent), tokens(&task.spent_on_checks));
    // It looked twice, and each verdict alone is 7.
    assert!(last >= 7 && checks >= last + 7, "{last} of {checks}");
    // They count for the task, whose file says so a moment later.
    let used = view.task(one).expect("it is there").spending.tokens;
    assert!(used > checks, "{used} of {checks}");
    // Its copies are gone.
    let copies = std::fs::read_dir(machine.root().join("worktrees")).expect("read");
    let copies = copies.flat_map(|of| {
        std::fs::read_dir(of.expect("read").path())
            .into_iter()
            .flatten()
    });
    let copies: Vec<_> = copies.map(|one| one.expect("read").file_name()).collect();
    let copies = copies
        .iter()
        .filter(|name| name.to_string_lossy().starts_with("worktree_"));
    assert_eq!(copies.count(), 1);
    app.ends().await;
}

#[tokio::test]
async fn a_second_agent_looks_at_what_the_command_has_passed() {
    let machine = Machine::new();
    let app = machine.checked_by("! grep wrong note.txt").await;
    app.is_looked_at_by("reviewer").await;
    app.changes(|project| project.check_tries = Some(0)).await;
    let one = app.hands_out("write note.txt wrong").await;
    let check = app.check_of(one).await;
    let failed = CheckOutcome::Failed(CheckFailure::Exited(1));
    assert_eq!((&check.outcome, &check.by_agent), (&failed, &None));
    let two = app.hands_out("write note.txt bad").await;
    let check = app.check_of(two).await;
    assert_eq!(check.outcome, CheckOutcome::Failed(CheckFailure::SaidSo));
    assert_eq!(check.sent_back, 0);

    // Who says nothing decides nothing, and nobody checks their own work.
    let three = app.hands_out("write note.txt shrug").await;
    let check = app.check_of(three).await;
    let undecided = CheckOutcome::Undecided(Undecided::NoVerdict);
    assert_eq!(check.outcome, undecided);
    let builder = Some("builder".to_string());
    app.changes(|project| project.checker = builder).await;
    let four = app.hands_out("write note.txt good").await;
    let check = app.check_of(four).await;
    let undecided = CheckOutcome::Undecided(Undecided::SameAgent);
    assert_eq!((check.outcome, check.by_agent), (undecided, None));
    app.ends().await;
}

#[tokio::test]
async fn work_that_did_not_change_is_not_looked_at_again_unasked() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.is_looked_at_by("reviewer").await;
    let looks = || {
        let asked = machine.model.asked.lock().expect("a lock");
        let by_it = asked.iter().filter(|(_, tools)| {
            let mut tools = tools.iter();
            tools.any(|tool| tool == "verdict")
        });
        by_it.count()
    };
    let one = app.hands_out("write note.txt good").await;
    let first = app.check_of(one).await;
    assert_eq!(first.outcome, CheckOutcome::Passed);
    let (once, spent) = (looks(), app.answered(one).await.spent_on_checks);

    // They only ask it something.
    let has_answered = |times: usize| {
        move |view: &ProjectView| {
            view.task(one).is_some_and(|one| {
                let is_over = matches!(one.now, TaskNow::Open | TaskNow::AtRest);
                is_over && one.task.later.len() == times
            })
        }
    };
    app.follow_up(one, "why?").await.expect("it is told");
    app.once(has_answered(1)).await;
    let task = app.answered(one).await;
    assert_eq!(task.check.as_ref(), Some(&first));
    assert_eq!((looks(), &task.spent_on_checks), (once, &spent));

    // It looks where they ask for that, and at other work.
    app.checks(one).await.expect("it is checked");
    app.is_checked(one).await;
    assert_eq!(app.check_of(one).await.outcome, CheckOutcome::Passed);
    let twice = looks();
    assert!(twice > once, "{twice} after {once}");
    app.follow_up(one, "write note.txt better")
        .await
        .expect("it is told");
    app.once(has_answered(2)).await;
    let check = app.check_of(one).await;
    assert_ne!(check.of, first.of);
    assert!(looks() > twice);
    app.ends().await;
}

#[tokio::test]
async fn a_second_agent_is_reminded_of_its_verdict_once() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.is_looked_at_by("reviewer").await;
    let one = app.hands_out("write note.txt mumble").await;
    let check = app.check_of(one).await;
    assert_eq!(check.outcome, CheckOutcome::Passed);
    let said = check.by_agent.expect("it was asked");
    assert_eq!(said.why, "It is fine, as I said.");

    let two = app.hands_out("write note.txt shrug").await;
    let check = app.check_of(two).await;
    assert_eq!(check.outcome, CheckOutcome::Undecided(Undecided::NoVerdict));
    let last = machine.model.heard.lock().expect("a lock").last().cloned();
    let last = last.expect("it was asked");
    assert_eq!(last.matches("You have not called `verdict` yet").count(), 1);
    app.ends().await;
}

/// What the branch has by then is among the files that are checked.
#[tokio::test]
async fn a_fitted_change_is_checked_with_what_the_branch_has() {
    let machine = Machine::new();
    let app = machine
        .checked_by("test -e beans.txt && ! grep sour shop.txt")
        .await;
    let one = app.hands_out("solve shop.txt coffee").await;
    let check = app.check_of(one).await;
    assert!(matches!(
        check.outcome,
        CheckOutcome::Undecided(Undecided::FailsWithoutToo(_))
    ));
    let shop = machine.shop();
    std::fs::write(shop.join("beans.txt"), "fresh\n").expect("written");
    std::fs::write(shop.join("shop.txt"), "tea and beans\n").expect("written");
    git(&shop, &["add", "."]);
    git(
        &shop,
        &["commit", "--quiet", "-m", "do: solve shop.txt both"],
    );
    let change = app.change(one).await.expect("read");
    let fit = FitTask {
        number: one,
        change: change.id.clone(),
        agreed: false,
    };
    let fits = app.work.ask(fit).await.expect("it answers").result;
    fits.expect("it is fitted");
    let passes = |view: &ProjectView| {
        let task = view.task(one).map(|one| &one.task);
        let check = task.and_then(|task| task.check.as_ref());
        check.is_some_and(|check| check.outcome == CheckOutcome::Passed)
    };
    app.once(passes).await;
    let change = app.change(one).await.expect("read");
    let task = app.answered(one).await;
    assert!(change.fitted.as_ref().is_some_and(|it| it.has_answer));
    assert!(!task.is_fitted_untested(&change), "the command ran");
    app.ends().await;
}

/// The second agent names a file as its tools take it, and so does the person
/// whose folder it is. That may be a new one, which git doesn't know.
#[tokio::test]
async fn places_are_named_from_the_projects_own_folder() {
    let machine = Machine::new();
    let counter = machine.shop().join("counter");
    std::fs::create_dir(&counter).expect("made");
    let app = machine.app(|project| project.folders = vec![counter]).await;
    app.is_looked_at_by("reviewer").await;
    let one = app.hands_out("write note.txt gives in").await;
    let said = app.check_of(one).await.by_agent.expect("it was asked");
    assert_eq!(said.taken_back, ["note.txt, line 1: +gives in"]);
    let told = machine.model.heard_last("Is the work right?");
    assert!(told.is_some_and(|told| told.contains("for the place `note.txt`")));
    app.ends().await;
}

/// A `passed` counts once it has a word on every place, and none that nobody
/// asked for it. It goes back twice at most, and what it took back is shown.
#[tokio::test]
async fn a_second_agent_answers_for_every_place_that_changed() {
    let machine = Machine::new();
    let app = machine.app(|_| {}).await;
    app.is_looked_at_by("reviewer").await;
    let one = app.hands_out("write note.txt gives in").await;
    let check = app.check_of(one).await;
    assert_eq!(check.outcome, CheckOutcome::Passed);
    let said = check.by_agent.expect("it was asked");
    assert_eq!(said.taken_back, ["note.txt, line 1: +gives in"]);
    assert!(!said.by_file);
    let told = machine.model.heard_last("the verdict is `failed`");
    assert!(told.is_some());

    let two = app.hands_out("write note.txt insists").await;
    let check = app.check_of(two).await;
    let why = "also says that the task did not ask for this: note.txt, line 1: +insists";
    let why = why.to_string();
    assert_eq!(
        check.outcome,
        CheckOutcome::Undecided(Undecided::NotWhole { why })
    );
    assert_eq!(check.sent_back, 0);
    app.ends().await;
}

/// The person sees what a command says of their own files. It needs no word of
/// theirs and no place in the project's file.
#[tokio::test]
async fn a_command_is_tried_in_the_folder_as_it_is() {
    let machine = Machine::new();
    let app = machine.not_agreed(NOT_BAD).await;
    let shop = machine.shop();
    let tries = |folder: &Path, command: &str| {
        let (folder, command) = (folder.to_path_buf(), command.to_string());
        app.work.ask(TryCheck { folder, command })
    };
    let tried = tries(&shop, "pwd; echo it; touch made; exit 3").await;
    let tried = tried.expect("it answers").result.expect("it runs");
    let failed = CheckOutcome::Failed(CheckFailure::Exited(3));
    assert_eq!(tried.outcome, failed);
    let here = dunce::canonicalize(&shop).expect("it is there");
    assert_eq!(tried.printed, format!("{}\nit", here.display()));
    assert!(shop.join("made").exists());
    let tried = tries(&shop, "true").await.expect("it answers").result;
    assert_eq!(tried.expect("it runs").outcome, CheckOutcome::Passed);

    let elsewhere = tries(&machine.root(), "true").await;
    let elsewhere = elsewhere.expect("it answers").result.map(|_| ());
    let folder = machine.root();
    assert_eq!(elsewhere, Err(TaskError::NotItsFolder { folder }));

    let waits = machine.waits_for("never", "true");
    let stops = async {
        machine.began().await;
        app.work.send(StopTrials).await;
    };
    let (tried, ()) = tokio::join!(tries(&shop, &waits), stops);
    let tried = tried.expect("it answers").result.expect("it ran");
    let stopped = CheckOutcome::Undecided(Undecided::Stopped);
    assert_eq!(tried.outcome, stopped);
    app.ends().await;
}

#[tokio::test]
async fn work_in_the_folder_itself_is_not_checked() {
    let machine = Machine::without_git();
    let app = machine.checked_by("exit 1").await;
    let one = app.hands_out("write note.txt cocoa").await;
    // Nobody writes there without a yes.
    let asks = |view: &ProjectView| {
        view.task(one)
            .is_some_and(|one| one.now == TaskNow::Asks(1))
    };
    app.once(asks).await;
    let runs = app.open(one).await.expect("it is open");
    let ticket = runs.session.view().asked_calls[0].ticket;
    let chat = runs.session.running().await.expect("it runs");
    let yes = AnswerCall::new(ticket, desk::Answer::Yes);
    assert!(chat.ask(yes).await.expect("it answers").taken);
    let check = app.check_of(one).await;
    let why = Undecided::NoWorktree;
    assert_eq!(check.outcome, CheckOutcome::Undecided(why));
    app.ends().await;
}

/// Set for this program, started once more, to be the one that is killed. It
/// names the folder of the machine.
const DIES_AT: &str = "ACTON_AI_TEST_DIES_AT";

/// Fails on `note.txt`, and without it goes on and on, writing in it: by
/// itself and in a process group of its own.
fn goes_on(root: &Path) -> String {
    let root = root.display();
    format!(
        "[ -e note.txt ] && exit 1; \
         each() {{ while :; do printf x | tee -a note.txt >> $1; sleep 0.05; done; }}; \
         export -f each; timeout 60 bash -c \"each '{root}/apart'\" & \
         each '{root}/front'"
    )
}

/// Not a test by itself: the program that the other one kills.
#[tokio::test]
async fn the_program_that_is_killed() {
    let Some(root) = std::env::var_os(DIES_AT) else {
        return;
    };
    let machine = Machine::over(root.into());
    let app = machine.checked_by(&goes_on(&machine.root())).await;
    let one = app.hands_out("write note.txt cocoa").await;
    let check = app.check_of(one).await;
    panic!("it ended by itself: {check:?}");
}

#[tokio::test]
async fn a_program_killed_while_the_change_is_out_leaves_it_to_the_next() {
    let machine = Machine::new();
    let root = machine.root();
    let mut program = Command::new(std::env::current_exe().expect("this program"))
        .args(["--exact", "the_program_that_is_killed"])
        .env(DIES_AT, &root)
        .stdout(Stdio::null())
        .spawn()
        .expect("started");
    let written = |name: &str| std::fs::metadata(root.join(name)).map_or(0, |it| it.len());
    let both = || [written("front"), written("apart")];
    let since = Instant::now();
    while both().iter().any(|letters| *letters < 3) {
        assert_eq!(program.try_wait().expect("known"), None, "it ended");
        assert!(since.elapsed() < PATIENCE, "it does not run");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // `kill -9`.
    program.kill().expect("killed");
    program.wait().expect("gone");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let then = both();
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(both(), then, "a command goes on");

    let app = machine.checked_by(&goes_on(&root)).await;
    let change = app.change(1).await.expect("it is looked at");
    assert_eq!(change.files.len(), 1);
    let folder = app.open(1).await.expect("it is open").folder;
    let note = std::fs::read_to_string(folder.join("note.txt")).expect("read");
    assert_eq!(note.trim(), "cocoa");
    // Who only opens it has not had it checked.
    let opened = app.once(|view| {
        let task = view.task(1).map(|one| &one.task.stage);
        matches!(task, Some(TaskStage::Answered { .. }))
    });
    let view = opened.await;
    let check = view.task(1).and_then(|one| one.task.check.as_ref());
    assert_eq!(check.map(|check| &check.outcome), Some(&has_failed()));
    app.ends().await;
}
