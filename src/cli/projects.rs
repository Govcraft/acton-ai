//! The person's projects, as the commands use them.
//!
//! Which projects there are is the library's to know, in the
//! [`ProjectKeeper`]. Here is how one is found by what the person typed or by
//! the folder they are in, and what a terminal says about one.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::chat_ui::{grouped, usd};
use super::error::CliError;
use super::program_name;
use super::settings::tilde;
use crate::accounting::{dollars_to_microusd, Allowance};
use crate::approval::make_safe;
use crate::projects::work::{default_place, ProjectView, Spending};
use crate::projects::{
    own_folder, FolderTrouble, FoundProject, LookAtProjects, ProjectChangeError, ProjectFile,
    ProjectKeeper, ProjectList, SaveProject, SaveProjectTo,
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

/// What is wrong with a project's folders, a line for each thing.
pub(crate) fn amiss(found: &FoundProject) -> Vec<String> {
    let home = dirs::home_dir().unwrap_or_default();
    let all = found.project.unusable_folders(&home);
    let (gone, others): (Vec<_>, Vec<_>) = all
        .iter()
        .partition(|one| one.why == FolderTrouble::Missing);
    let gone: Vec<_> = gone.iter().map(|one| tilde(&one.folder)).collect();
    let gone = (!gone.is_empty()).then(|| {
        let gone = make_safe(&gone.join(", "));
        format!("There is no folder {gone} on this machine.")
    });
    let others = others.iter().map(|one| {
        let why = make_safe(&one.to_string());
        format!("No task begins in a folder of it: {why}.")
    });
    gone.into_iter().chain(others).collect()
}

/// The folder of a project that `here` is in, where it has several. `None`
/// leaves it to the project, which takes its first.
pub(crate) fn folder_around(found: &FoundProject, here: &Path) -> Option<PathBuf> {
    let home = dirs::home_dir().unwrap_or_default();
    let whole = |path: &Path| dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let here = whole(here);
    let folders = found.project.folders_at(&home);
    let several = folders.len() > 1;
    let mut around = folders.into_iter().filter(|_| several);
    around.find(|folder| here.starts_with(whole(folder)))
}

/// The folder that the person calls `said`: one of the project's by its
/// name, or else a path from where they are.
pub(crate) fn folder_called(found: &FoundProject, said: &Path) -> Result<PathBuf, CliError> {
    let mut folders = found.project.folders.iter();
    if folders.any(|folder| folder.file_name() == Some(said.as_os_str())) {
        return Ok(said.to_path_buf());
    }
    let whole = whole(said)?;
    Ok(match (whole.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => whole,
    })
}

/// `folder` as a whole path. One that begins with `~` stays as it is: a
/// project's file can have that.
pub(crate) fn whole(folder: &Path) -> Result<PathBuf, CliError> {
    if folder.starts_with("~") {
        return Ok(folder.to_path_buf());
    }
    // Without the `..` in it, where the folder is there to be asked.
    Ok(dunce::canonicalize(folder).or_else(|_| std::path::absolute(folder))?)
}

/// What to call the folder of a task in a list, where the project has
/// several: its own name, unless another has that too.
pub(crate) fn folder_in(view: &ProjectView, folder: &Path) -> Option<String> {
    if view.folders.len() < 2 {
        return None;
    }
    let name = folder.file_name()?;
    let same = view.folders.iter();
    let same = same.filter(|one| one.path != folder && one.path.file_name() == Some(name));
    Some(match same.count() {
        0 => make_safe(&name.to_string_lossy()),
        _ => make_safe(&tilde(folder)),
    })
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

/// What to say where all of a project's tasks together have used up what they
/// may. `raises` is the command that allows as much as it is given. `None`
/// while something is left.
pub(crate) fn used_up(
    spending: &Spending,
    raises: impl FnOnce(Allowance) -> String,
) -> Option<String> {
    let higher = |used: u64, most: u64, unit: u64| {
        let twice = most.saturating_mul(2);
        let enough = if twice > used {
            twice
        } else {
            used.saturating_mul(2)
        };
        enough.div_ceil(unit).max(1).saturating_mul(unit)
    };
    let over = |used: u64, most: Option<u64>| most.filter(|most| used >= *most);
    let dollars = over(spending.microusd, spending.budget.microusd);
    let tokens = over(spending.tokens, spending.budget.tokens);
    let used = Allowance {
        microusd: dollars,
        tokens,
    };
    let most = limit(used)?;
    let enough = Allowance {
        microusd: dollars.map(|most| higher(spending.microusd, most, 1_000_000)),
        tokens: tokens.map(|most| higher(spending.tokens, most, 1_000)),
    };
    Some(format!(
        "The project's limit of {most} is used up. Until it is higher, no task goes on and the \
         coordinator can't answer. `{}` raises it.",
        raises(enough)
    ))
}

/// The same in a shell, for the project called `key`.
pub(crate) fn used_up_in_a_shell(spending: &Spending, key: &str) -> Option<String> {
    used_up(spending, |enough| {
        let dollars = enough.microusd.map(|most| most / 1_000_000);
        let dollars = dollars.map(|most| format!(" --budget-usd {most}"));
        let tokens = (enough.tokens).map(|most| format!(" --budget-tokens {most}"));
        let (dollars, tokens) = (dollars.unwrap_or_default(), tokens.unwrap_or_default());
        format!("{} project edit {key}{dollars}{tokens}", program_name())
    })
}

/// The same in the project's own chat, where `/limit` sets one limit at a
/// time.
pub(crate) fn used_up_in_the_chat(spending: &Spending) -> Option<String> {
    used_up(spending, |enough| match (enough.microusd, enough.tokens) {
        (Some(most), _) => format!("/limit {}", most / 1_000_000),
        (None, most) => format!("/limit {} tokens", grouped(most.unwrap_or_default())),
    })
}

/// Reads a limit such as `5`, `$2.50` or `2,000,000 tokens`.
pub(crate) fn parse_limit(typed: &str) -> Result<Allowance, String> {
    let wrong = || {
        "The limit is an amount in dollars, such as 5 or 2.50, or in tokens, such as 2,000,000 \
         tokens."
            .to_string()
    };
    if let Some(tokens) = typed.strip_suffix("tokens") {
        let digits = tokens.trim().replace([',', '_'], "");
        let tokens = digits.parse().ok().filter(|tokens: &u64| *tokens > 0);
        return Ok(Allowance {
            microusd: None,
            tokens: Some(tokens.ok_or_else(wrong)?),
        });
    }
    let dollars = parse_dollars(typed).map_err(|_| wrong())?;
    Ok(Allowance {
        microusd: Some(dollars_to_microusd(dollars)),
        tokens: None,
    })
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
    fn a_limit_is_in_dollars_or_in_tokens() {
        let most = |microusd, tokens| Ok(Allowance { microusd, tokens });
        assert_eq!(parse_limit("$2.50"), most(Some(2_500_000), None));
        assert_eq!(parse_limit("2,000,000 tokens"), most(None, Some(2_000_000)));
        assert_eq!(parse_limit("500tokens"), most(None, Some(500)));
        for wrong in [
            "",
            "0",
            "tokens",
            "0 tokens",
            "-3 tokens",
            "much",
            "5 dollars",
        ] {
            let why = parse_limit(wrong).expect_err(wrong);
            assert!(why.contains("2,000,000 tokens"), "{why}");
        }
    }

    #[test]
    fn what_raises_a_limit_is_above_what_was_used() {
        let spending = |microusd, tokens, budget| Spending {
            microusd,
            tokens,
            budget,
            ..Spending::default()
        };
        let most = |microusd, tokens| Allowance { microusd, tokens };
        let both = most(Some(5_000_000), Some(1_000));
        assert_eq!(used_up_in_the_chat(&spending(4_999_999, 999, both)), None);
        assert_eq!(used_up_in_the_chat(&spending(1, 1, most(None, None))), None);
        let said = |spending: Spending| used_up_in_the_chat(&spending).expect("it is used up");
        let dollars = said(spending(5_030_000, 9, both));
        assert!(dollars.contains("limit of $5.00 is used up"), "{dollars}");
        assert!(dollars.contains("`/limit 10` raises it"), "{dollars}");
        let tokens = said(spending(0, 9_100, both));
        assert!(tokens.contains("`/limit 19,000 tokens`"), "{tokens}");
        let shell = used_up_in_a_shell(&spending(20_000_000, 1_500, both), "shop");
        let shell = shell.expect("it is used up");
        let raises = "project edit shop --budget-usd 40 --budget-tokens 2000`";
        assert!(shell.contains(raises), "{shell}");
    }

    #[test]
    fn an_amount_is_above_zero() {
        assert_eq!(parse_dollars("2.50"), Ok(2.5));
        assert_eq!(parse_dollars("$5"), Ok(5.0));
        for wrong in ["", "0", "-1", "2,50", "NaN", "inf", "five"] {
            assert!(parse_dollars(wrong).is_err(), "{wrong}");
        }
    }
}
