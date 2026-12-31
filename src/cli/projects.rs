//! The person's projects, as the commands use them.
//!
//! Which projects there are is the library's to know, in the
//! [`ProjectKeeper`]. Here is how one is found by what the person typed or by
//! the folder they are in, and what a terminal says about one.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::chat_ui::{grouped, usd};
use super::error::CliError;
use super::program_name;
use super::settings::tilde;
use crate::accounting::Allowance;
use crate::approval::make_safe;
use crate::projects::work::default_place;
use crate::projects::{
    own_folder, FoundProject, LookAtProjects, ProjectChangeError, ProjectFile, ProjectKeeper,
    ProjectList, SaveProject, SaveProjectTo,
};

/// How long the keeper gets for a look or a change. The files are small and
/// on this machine.
const KEEPER_REPLY: Duration = Duration::from_secs(10);

/// The person's projects, for one run of a command.
#[derive(Debug, Clone)]
pub(crate) struct ProjectDesk {
    keeper: ActorHandle,
}

impl ProjectDesk {
    /// Starts the keeper over the person's projects.
    ///
    /// # Errors
    ///
    /// When there is no home folder to have them in.
    pub(crate) async fn open(runtime: &mut ActorRuntime) -> Result<Self, CliError> {
        let folder = own_folder().ok_or_else(|| {
            CliError::configuration("there is no home folder to keep projects in")
        })?;
        let tasks = default_place()
            .ok_or_else(|| CliError::configuration("there is no data folder to keep tasks in"))?;
        Ok(Self {
            keeper: ProjectKeeper::spawn(runtime, folder, tasks).await,
        })
    }

    /// Asks the keeper one thing.
    pub(crate) async fn ask<M>(&self, request: M) -> Result<M::Response, CliError>
    where
        M: Request + ActonMessage + 'static,
    {
        let answer = self.keeper.ask_with_timeout(request, KEEPER_REPLY).await;
        answer.map_err(|error| {
            CliError::request(format!("the projects could not be looked at: {error}"))
        })
    }

    /// The projects as their files are now.
    pub(crate) async fn look(&self) -> Result<Arc<ProjectList>, CliError> {
        Ok(self.ask(LookAtProjects).await?.now)
    }

    /// The project that the person calls `name`.
    ///
    /// # Errors
    ///
    /// Says why there is none.
    pub(crate) async fn find(&self, name: &str) -> Result<FoundProject, CliError> {
        let now = self.look().await?;
        named(&now, name)
            .cloned()
            .ok_or_else(|| not_one(&now, name))
    }

    /// Saves `changed` over the file of the project that was `found`.
    ///
    /// # Errors
    ///
    /// When it can't be written, as when somebody else changed it meanwhile.
    pub(crate) async fn change(
        &self,
        found: FoundProject,
        changed: &ProjectFile,
    ) -> Result<FoundProject, CliError> {
        let text = changed.written_into(&found.text);
        let text = text.map_err(|error| CliError::request(error.to_string()))?;
        let to = SaveProjectTo::Over(found.shown);
        let saved = self.ask(SaveProject { to, text }).await?.result;
        saved.map_err(|why| not_saved(&why))
    }

    /// The project that the person calls `name`, or else the one that is
    /// about `folder`, the folder they are in.
    ///
    /// # Errors
    ///
    /// Says why there is none, or that there are several.
    pub(crate) async fn chosen(
        &self,
        name: Option<&str>,
        folder: &Path,
    ) -> Result<FoundProject, CliError> {
        if let Some(name) = name {
            return self.find(name).await;
        }
        let now = self.look().await?;
        let home = dirs::home_dir().unwrap_or_default();
        let here = make_safe(&tilde(folder));
        match now.about(folder, &home)[..] {
            [only] => Ok(only.clone()),
            [] => Err(CliError::request(format!(
                "no project is about {here}. Name one with --project, or make one here with \
                 `{} project new NAME`",
                program_name()
            ))),
            ref several => {
                let keys: Vec<_> = several.iter().map(|found| found.key.as_str()).collect();
                Err(CliError::request(format!(
                    "several projects are about {here}. Say which with --project: {}",
                    keys.join(", ")
                )))
            }
        }
    }
}

/// The project whose file is called `name`, or the only one that has it for
/// a name.
fn named<'a>(list: &'a ProjectList, name: &str) -> Option<&'a FoundProject> {
    list.get(name).or_else(|| {
        let mut called = list.iter().filter(|found| found.project.name == name);
        called.next().filter(|_| called.next().is_none())
    })
}

/// Why a project's file is as it was.
pub(crate) fn not_saved(why: &ProjectChangeError) -> CliError {
    CliError::request(format!(
        "nothing was saved: {}",
        make_safe(&why.to_string())
    ))
}

/// Why the person's word `name` is no project.
pub(crate) fn not_one(list: &ProjectList, name: &str) -> CliError {
    let file = format!("{name}.md");
    let mut problems = list.problems().iter();
    if let Some(problem) = problems.find(|problem| problem.path.ends_with(&file)) {
        let path = make_safe(&tilde(&problem.path));
        let why = make_safe(&problem.why.to_string());
        return CliError::request(format!("{path} is not used: {why}"));
    }
    let keys: Vec<_> = list
        .iter()
        .filter(|found| found.project.name == name)
        .map(|found| found.key.as_str())
        .collect();
    if !keys.is_empty() {
        let keys = keys.join(", ");
        return CliError::request(format!(
            "several projects are called that. Say one of {keys}"
        ));
    }
    CliError::request(format!(
        "there is no project '{}'. `{} project list` lists yours",
        make_safe(name),
        program_name()
    ))
}

/// Where a project's folder is, for the person to read. `None` when it
/// names none.
pub(crate) fn folders(found: &FoundProject) -> Option<String> {
    let folders = found.project.folders.iter();
    let folders: Vec<_> = folders.map(|folder| make_safe(&tilde(folder))).collect();
    (!folders.is_empty()).then(|| folders.join(", "))
}

/// Which of a project's folders are not on this machine.
pub(crate) fn missing(found: &FoundProject) -> Vec<String> {
    let home = dirs::home_dir().unwrap_or_default();
    let folders = found.project.folders_at(&home).into_iter();
    let gone = folders.filter(|folder| !folder.is_dir());
    gone.map(|folder| make_safe(&tilde(&folder)).to_string())
        .collect()
}

/// A limit in words, as in `$2.50 or 2,000,000 tokens`. `None` for no limit.
pub(crate) fn limit(most: Allowance) -> Option<String> {
    let dollars = most.microusd.map(usd);
    let tokens = most
        .tokens
        .map(|tokens| format!("{} tokens", grouped(tokens)));
    let both: Vec<_> = dollars.into_iter().chain(tokens).collect();
    (!both.is_empty()).then(|| both.join(" or "))
}

/// Reads an amount such as `2.50`.
pub(crate) fn parse_dollars(typed: &str) -> Result<f64, String> {
    let amount = typed.strip_prefix('$').unwrap_or(typed).parse::<f64>();
    let amount = amount.ok().filter(|dollars| dollars.is_finite());
    amount
        .filter(|dollars| *dollars > 0.0)
        .ok_or_else(|| "expected an amount in dollars above zero, such as 5 or 2.50".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_amount_is_above_zero() {
        assert_eq!(parse_dollars("2.50"), Ok(2.5));
        assert_eq!(parse_dollars("$5"), Ok(5.0));
        for wrong in ["", "0", "-1", "2,50", "NaN", "inf", "five"] {
            assert!(parse_dollars(wrong).is_err(), "{wrong}");
        }
    }
}
