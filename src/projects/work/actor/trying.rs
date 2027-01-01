//! Runs a command that is to check the tasks' work once, for the person.

use super::super::check::{Trial, USUAL_MINUTES};
use super::super::messages::{CheckTried, StopTrials, TryCheck};
use super::*;

pub(super) fn handlers(work: &mut ManagedActor<Idle, ProjectWork, Supervising>) {
    work.mutate_on_sync::<TryCheck>(|actor, ctx| {
        let asker = ctx.reply_envelope();
        let TryCheck { folder, command } = ctx.message().clone();
        let trial = trial(&actor.model, folder, command);
        // Beside the mailbox: it may take minutes.
        actor.handle().tracker().spawn(async move {
            let result = match trial {
                Ok(trial) => Ok(trial.run().await),
                Err(why) => Err(why),
            };
            tell::the_asker(&asker, CheckTried { result }).await;
        });
    });
    work.act_on_sync::<StopTrials>(|actor, _| {
        actor.model.trials.send_modify(|stopped| *stopped += 1);
    });
}

fn trial(model: &ProjectWork, folder: PathBuf, command: String) -> Result<Trial, TaskError> {
    let (Some(how), Some(project)) = (model.how.clone(), &model.project) else {
        return Err(TaskError::NotItsFolder { folder });
    };
    let file = &project.project;
    let folders = file.folders_at(&how.home).into_iter();
    let (own, others): (Vec<_>, Vec<_>) = folders.partition(|one| *one == folder);
    if own.is_empty() {
        return Err(TaskError::NotItsFolder { folder });
    }
    Ok(Trial {
        how,
        folder,
        others: others.into_iter().filter(|one| one.is_dir()).collect(),
        command,
        minutes: file.check_minutes.unwrap_or(USUAL_MINUTES),
        stops: model.trials.subscribe(),
    })
}
