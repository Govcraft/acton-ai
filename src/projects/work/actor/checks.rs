//! What the person says of the command that checks the tasks' work.

use super::super::check::{answered, shown, CheckStep};
use super::super::messages::{
    AnswerCheck, CheckAnswered, CheckCommand, CheckTask, ChecksLooked, LookAtChecks,
};
use super::super::runs::CheckAgain;
use super::*;
use crate::agreements::{self, FileShown};

impl ProjectWork {
    /// The command of each of the project's folders that has one, and how the
    /// person was shown it.
    fn check_commands(&self) -> Vec<(CheckCommand, FileShown)> {
        let (Some(project), Some(how)) = (&self.project, &self.how) else {
            return Vec::new();
        };
        let file = &project.shown.path;
        let commands = project.project.checks_at(&how.home).into_iter();
        commands
            .map(|(folder, command)| {
                let is_shown = shown(file, &folder, command);
                let command = CheckCommand {
                    folder,
                    command: command.to_string(),
                    answer: None,
                };
                (command, is_shown)
            })
            .collect()
    }
}

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.act_on::<LookAtChecks>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let store = actor.model.how.as_ref().and_then(|how| how.agreed.clone());
        let commands = actor.model.check_commands();
        Reply::pending(async move {
            let mut checks = Vec::new();
            let mut failed = None;
            for (mut command, is_shown) in commands {
                match answered(store.clone(), is_shown).await {
                    Ok(answer) => command.answer = answer,
                    Err(why) => failed = Some(TaskError::NotKept { why }),
                }
                checks.push(command);
            }
            let result = failed.map_or(Ok(checks), Err);
            tell::the_asker(&asker, ChecksLooked { result }).await;
        })
    });
    work.act_on::<AnswerCheck>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let AnswerCheck {
            folder,
            command,
            answer,
        } = ctx.message().clone();
        let store = actor.model.how.as_ref().and_then(|how| how.agreed.clone());
        let now = actor.model.how.as_ref().map(|how| how.time.now());
        let commands = actor.model.check_commands().into_iter();
        let mut found = commands.filter(|(of, _)| of.folder == folder && of.command == command);
        let found = found.next().map(|(_, is_shown)| is_shown);
        Reply::pending(async move {
            let result = match (found, store, now) {
                // The file says something else by now.
                (None, ..) => Err(TaskError::NoCheck),
                (Some(is_shown), Some(store), Some(now)) => {
                    let keeping = move || agreements::record_in(&store, &is_shown, answer, now);
                    let kept = runtime::task::spawn_blocking(keeping).await;
                    let kept = kept.map_err(|error| error.to_string());
                    let kept = kept.and_then(|kept| kept.map_err(|error| error.to_string()));
                    kept.map_err(|why| TaskError::NotKept { why })
                }
                _ => Err(TaskError::NotKept {
                    why: "the application keeps no answers".to_string(),
                }),
            };
            tell::the_asker(&asker, CheckAnswered { result }).await;
        })
    });
    work.mutate_on_sync::<CheckTask>(|actor, ctx| {
        let (number, asker) = (ctx.message().number, ctx.reply_envelope());
        let asker = Asker::Opens(asker);
        if let Err(why) = may_be_checked(actor, number) {
            return hear(actor, vec![asker], &Err(why));
        }
        if let Some(entry) = actor.model.tasks.get_mut(&number) {
            entry.is_to_check = true;
        }
        open(actor, number, false, None, asker);
        begins(actor, number);
    });
}

fn may_be_checked(actor: &Work, number: u32) -> Result<(), TaskError> {
    let model = &actor.model;
    let entry = model.tasks.get(&number).ok_or(TaskError::NoSuchTask)?;
    if let Some(why) = why_not(entry) {
        return Err(why);
    }
    let task = &entry.task;
    let home = model.how.as_ref().map(|how| how.home.as_path());
    let commands = model.project.as_ref().zip(home);
    let commands = commands.map(|(project, home)| project.project.checks_at(home));
    let mut commands = commands.into_iter().flatten();
    let has_checker =
        (model.project.as_ref()).is_some_and(|project| project.project.checker.is_some());
    let has_command = commands.any(|(folder, _)| folder == task.folder);
    if !task.writes || !(has_command || has_checker) {
        return Err(TaskError::NoCheck);
    }
    if entry.now.is_at_work() {
        return Err(TaskError::AtWork);
    }
    match task.stage {
        TaskStage::Answered { .. } => Ok(()),
        _ => Err(TaskError::NotAnswered),
    }
}

/// Has the task's actor check its work once its chat is open, when the person
/// said so.
pub(super) fn begins(actor: &mut Work, number: u32) {
    let Some(entry) = actor.model.tasks.get_mut(&number) else {
        return;
    };
    let child = entry.child.as_ref().and_then(|(_, child)| child.current());
    let Some(child) = child.filter(|_| entry.runs.is_some() && !entry.rest.lets_go) else {
        return;
    };
    if std::mem::take(&mut entry.is_to_check) {
        entry.now = TaskNow::Checking(CheckStep::Command);
        entry.hears_of_check = true;
        actor.handle().tracker().spawn(async move {
            tell::while_running(&child, CheckAgain).await;
        });
        actor.model.publish();
    }
}
