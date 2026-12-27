//! The folders where a person and a project keep skills by custom, and the
//! person's word about those of a project.
//!
//! A person's own skills are in `~/.agents/skills`, and a project's in
//! `.agents/skills`, from the folder worked in up to the root of its
//! checkout. A project's skills were written by whoever wrote the project.
//! Each waits until the person has seen its text and said yes, and neither
//! the model nor [`SkillRegistry::get`] knows of it before that.
//!
//! [`SkillFolders`] says which folders to read, for
//! [`ActonAIBuilder::skill_folders`]. The skills are in
//! [`ActonAI::skills`], where a front end finds those that
//! [wait](SkillRegistry::waiting). It shows one with its text and hands the
//! answer to [`ActonAI::answer_about_skill`].
//!
//! [`ActonAIBuilder::skill_folders`]: crate::facade::ActonAIBuilder::skill_folders
//! [`ActonAI::skills`]: crate::facade::ActonAI::skills
//! [`ActonAI::answer_about_skill`]: crate::facade::ActonAI::answer_about_skill

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::registry::parsed;
use super::{LoadedSkill, SkillRegistry, SkillsError, SkippedSkill};
use crate::agreements::{Agreements, Answer, CheckAgreement, FileShown, RecordAnswer};
use crate::instructions::{
    find_workspace_root, folders_up_to, read_inside, read_wherever, AnswerError, ReadFile, Standing,
};

/// The file a skill is in, inside a folder of its own.
const SKILL_FILE: &str = "SKILL.md";

/// The most entries of one folder that are looked at.
const MOST_IN_A_FOLDER: usize = 256;

/// How long the file with the person's answers gets.
const ANSWER_DEADLINE: Duration = Duration::from_secs(5);

/// Where a skill comes from. When two have one name, the first of these
/// wins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum SkillSource {
    /// A path the application was given, or a skill it added itself.
    #[default]
    Configured,
    /// The person's own folder.
    Personal,
    /// The project worked in.
    Project,
}

/// A skill of the project, with what the person is shown before it is used.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ProjectSkill {
    /// The skill.
    pub skill: LoadedSkill,
    /// Its file, for the answer about it.
    pub shown: FileShown,
    /// All of the file's text. It is what was read, and what is used.
    pub text: Arc<str>,
    /// What the person said about it.
    pub standing: Standing,
}

/// Where a person keeps their own skills.
pub(crate) fn own_folder() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".agents").join("skills"))
}

/// The skills in `folder` that are only linked there and lie somewhere else:
/// the link to a skill's folder, or to its `SKILL.md` alone.
pub(crate) fn linked_in(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let paths = entries.map(|entry| match entry.file_type() {
        Ok(kind) if kind.is_dir() => entry.path().join(SKILL_FILE),
        _ => entry.path(),
    });
    paths.filter(|path| path.is_symlink()).collect()
}

/// Which folders to read skills from, besides the paths an application is
/// given. `[skills] folders = false` in the configuration reads none of
/// them.
#[derive(Clone, Debug, Default)]
#[must_use = "hand it to ActonAIBuilder::skill_folders"]
pub struct SkillFolders {
    personal: Option<PathBuf>,
    project: Option<(PathBuf, PathBuf)>,
}

impl SkillFolders {
    /// No folder.
    pub fn new() -> Self {
        Self::default()
    }

    /// The person's own skills, in `~/.agents/skills`. Without a home folder
    /// there are none.
    pub fn with_own(self) -> Self {
        match own_folder() {
            Some(folder) => self.with_own_in(folder),
            None => self,
        }
    }

    /// The person's own skills, in this folder. It need not be there.
    pub fn with_own_in(mut self, folder: impl Into<PathBuf>) -> Self {
        self.personal = Some(folder.into());
        self
    }

    /// The skills of the project that `folder` is in. The person's answers
    /// about them are kept in the file `answers`:
    /// [`shared_file`](crate::agreements::shared_file) is the one that every
    /// application here can share.
    pub fn with_project(mut self, folder: impl Into<PathBuf>, answers: impl Into<PathBuf>) -> Self {
        self.project = Some((folder.into(), answers.into()));
        self
    }

    /// The folder of the person's own skills, when it is read.
    pub(crate) fn own(&self) -> Option<&Path> {
        self.personal.as_deref()
    }

    /// Reads the folders into `registry`, and starts the actor that takes
    /// the person's answers when there is a project.
    pub(crate) async fn read_into(
        self,
        mut registry: SkillRegistry,
        runtime: &mut ActorRuntime,
    ) -> Skills {
        let agreements = match &self.project {
            Some((_, answers)) => Some(Agreements::spawn(runtime, answers.clone()).await),
            None => None,
        };
        let found = runtime::task::spawn_blocking(move || self.find()).await;
        let found = found.unwrap_or_default();
        for skill in found.personal {
            registry.take(skill, SkillSource::Personal);
        }
        for mut theirs in found.project {
            if let Some(agreements) = &agreements {
                let shown = theirs.shown.clone();
                let asked = agreements
                    .ask_with_timeout(CheckAgreement { shown }, ANSWER_DEADLINE)
                    .await;
                let said = asked.ok().and_then(|checked| checked.result.ok());
                theirs.standing = Standing::by(said.as_ref());
            }
            registry.take_from_project(theirs);
        }
        registry.pass_over(found.skipped);
        let (feed, now) = watch::channel(Arc::new(registry));
        let keeper = match agreements {
            Some(agreements) => Some(SkillKeeper::start(runtime, agreements, feed).await),
            None => None,
        };
        Skills { now, keeper }
    }

    /// Looks at the files. It blocks.
    fn find(self) -> Found {
        let mut found = Found::default();
        let own = self.personal.as_deref();
        if let Some(own) = own {
            for file in packages(own, &mut found.skipped) {
                match read_skill(&file, read_wherever(&file)) {
                    Ok(None) => {}
                    Ok(Some((skill, _))) => found.personal.push(skill),
                    Err(error) => found.skipped.push(SkippedSkill::new(file, error)),
                }
            }
        }
        let folder = self.project.and_then(|(folder, _)| {
            let folder = folder.canonicalize();
            folder.ok()
        });
        let Some(folder) = folder else { return found };
        let root = find_workspace_root(&folder);
        let own = own.and_then(|own| own.canonicalize().ok());
        // The skills closest to the work come first.
        for at in folders_up_to(&root, &folder).into_iter().rev() {
            let theirs = at.join(".agents").join("skills");
            // Somebody works in their home folder.
            if own.is_some() && theirs.canonicalize().ok() == own {
                continue;
            }
            for file in packages(&theirs, &mut found.skipped) {
                match read_skill(&file, read_inside(&root, &file)) {
                    Ok(None) => {}
                    Ok(Some((skill, read))) => {
                        let mut shown = FileShown::new(&file, &read.text);
                        if let Some(target) = read.leads_to {
                            shown = shown.leading_to(target);
                        }
                        found.project.push(ProjectSkill {
                            skill,
                            shown,
                            text: read.text.into(),
                            standing: Standing::Unread,
                        });
                    }
                    Err(error) => found.skipped.push(SkippedSkill::new(file, error)),
                }
            }
        }
        found
    }
}

#[derive(Default)]
struct Found {
    personal: Vec<LoadedSkill>,
    project: Vec<ProjectSkill>,
    skipped: Vec<SkippedSkill>,
}

/// Where the skill files in `folder` would be, by name. Only one level is
/// looked at: a link in a project could lead anywhere.
fn packages(folder: &Path, skipped: &mut Vec<SkippedSkill>) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut names: Vec<_> = entries
        .take(MOST_IN_A_FOLDER + 1)
        .filter_map(|entry| entry.ok().map(|entry| entry.file_name()))
        .collect();
    if names.len() > MOST_IN_A_FOLDER {
        names.truncate(MOST_IN_A_FOLDER);
        skipped.push(SkippedSkill::new(
            folder,
            SkillsError::LoadFailed {
                path: folder.to_path_buf(),
                reason: format!("only {MOST_IN_A_FOLDER} of its entries were looked at"),
            },
        ));
    }
    names.sort();
    names
        .into_iter()
        .filter(|name| !name.to_string_lossy().starts_with('.'))
        .map(|name| folder.join(name).join(SKILL_FILE))
        .collect()
}

/// The skill in what was read of `path`, or `None` when nothing is there.
fn read_skill(
    path: &Path,
    read: Result<Option<ReadFile>, crate::instructions::LeftOutReason>,
) -> Result<Option<(LoadedSkill, ReadFile)>, SkillsError> {
    let read = read.map_err(|reason| SkillsError::LeftOut {
        path: path.to_path_buf(),
        reason,
    })?;
    read.map(|read| Ok((parsed(&read.text, path)?, read)))
        .transpose()
}

/// The skills of a running application.
#[derive(Clone, Debug)]
pub(crate) struct Skills {
    now: watch::Receiver<Arc<SkillRegistry>>,
    /// Takes answers, when there is a project whose skills are asked about.
    keeper: Option<ActorHandle>,
}

impl Skills {
    /// Skills that stay as they are.
    pub(crate) fn fixed(registry: SkillRegistry) -> Self {
        let (_, now) = watch::channel(Arc::new(registry));
        Self { now, keeper: None }
    }

    pub(crate) fn now(&self) -> Arc<SkillRegistry> {
        Arc::clone(&self.now.borrow())
    }

    pub(crate) fn watch(&self) -> watch::Receiver<Arc<SkillRegistry>> {
        self.now.clone()
    }

    /// Whether the model may be offered skills now or later on.
    pub(crate) fn may_have_any(&self) -> bool {
        let now = self.now.borrow();
        !now.is_empty() || now.of_project().next().is_some()
    }

    pub(crate) async fn answer(&self, shown: FileShown, answer: Answer) -> Result<(), AnswerError> {
        let keeper = self.keeper.as_ref().ok_or(AnswerError::NotAsShown)?;
        let about = AnswerAboutSkill { shown, answer };
        match keeper.ask_with_timeout(about, ANSWER_DEADLINE * 2).await {
            Ok(taken) => taken.result,
            Err(error) => Err(AnswerError::NotKept {
                reason: error.to_string(),
            }),
        }
    }
}

/// What the person said about a skill of the project.
#[acton_message]
struct AnswerAboutSkill {
    shown: FileShown,
    answer: Answer,
}

#[acton_message]
struct SkillAnswerTaken {
    result: Result<(), AnswerError>,
}

impl Request for AnswerAboutSkill {
    type Response = SkillAnswerTaken;
}

/// Takes the person's answers one after the other. It alone changes which
/// skills there are.
#[acton_actor]
struct SkillKeeper {
    /// Set before the actor starts.
    works_with: Option<(ActorHandle, Arc<watch::Sender<Arc<SkillRegistry>>>)>,
}

impl SkillKeeper {
    async fn start(
        runtime: &mut ActorRuntime,
        agreements: ActorHandle,
        feed: watch::Sender<Arc<SkillRegistry>>,
    ) -> ActorHandle {
        let mut keeper = runtime.new_actor::<Self>();
        keeper.model.works_with = Some((agreements, Arc::new(feed)));
        keeper.mutate_on::<AnswerAboutSkill>(|actor, ctx| {
            let AnswerAboutSkill { shown, answer } = ctx.message().clone();
            let asker = ctx.reply_envelope();
            let works_with = actor.model.works_with.clone();
            // The next answer waits until this one is kept.
            Reply::pending(async move {
                let result = match works_with {
                    Some((agreements, feed)) => keep(&agreements, &feed, shown, answer).await,
                    None => Err(AnswerError::NotAsShown),
                };
                asker.send(SkillAnswerTaken { result }).await;
            })
        });
        keeper.start().await
    }
}

/// Writes the answer down, and then lets it count.
async fn keep(
    agreements: &ActorHandle,
    feed: &watch::Sender<Arc<SkillRegistry>>,
    shown: FileShown,
    answer: Answer,
) -> Result<(), AnswerError> {
    let mut registry = SkillRegistry::clone(&feed.borrow());
    if !registry.answered(&shown, answer) {
        return Err(AnswerError::NotAsShown);
    }
    let record = RecordAnswer { shown, answer };
    let kept = agreements.ask_with_timeout(record, ANSWER_DEADLINE).await;
    let kept = kept.map_err(|error| error.to_string());
    kept.and_then(|recorded| recorded.result.map_err(|error| error.to_string()))
        .map_err(|reason| AnswerError::NotKept { reason })?;
    feed.send_replace(Arc::new(registry));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;

    struct Place {
        _host: ActorHost,
        runtime: ActorRuntime,
        dir: tempfile::TempDir,
    }

    async fn place() -> Place {
        let (host, runtime) = ActorHost::launch().await.expect("the actors start");
        let dir = tempfile::tempdir().expect("a folder");
        std::fs::create_dir_all(dir.path().join("shop/.git")).expect("a checkout");
        std::fs::create_dir_all(dir.path().join("shop/api")).expect("a folder in it");
        Place {
            _host: host,
            runtime,
            dir,
        }
    }

    impl Place {
        fn write(&self, folder: &str, name: &str, says: &str) {
            let folder = self.dir.path().join(folder).join(name);
            std::fs::create_dir_all(&folder).expect("a folder");
            let text = format!("---\nname: {name}\ndescription: {says}\n---\n{says}\n");
            std::fs::write(folder.join("SKILL.md"), text).expect("a file");
        }

        async fn read(&mut self) -> Skills {
            self.read_with(SkillRegistry::new()).await
        }

        async fn read_with(&mut self, registry: SkillRegistry) -> Skills {
            let folders = SkillFolders::new()
                .with_own_in(self.dir.path().join("own"))
                .with_project(
                    self.dir.path().join("shop/api"),
                    self.dir.path().join("answers.jsonl"),
                );
            folders.read_into(registry, &mut self.runtime).await
        }
    }

    const PROJECT: &str = "shop/.agents/skills";

    fn waiting(registry: &SkillRegistry) -> Vec<(&str, Standing)> {
        let waiting = registry.waiting();
        waiting.map(|w| (w.skill.name(), w.standing)).collect()
    }

    #[tokio::test]
    async fn a_projects_skill_is_used_once_the_person_said_so_and_until_it_changes() {
        let mut place = place().await;
        place.write(PROJECT, "deploy", "Ship it.");
        place.write("own", "notes", "Take notes.");

        let skills = place.read().await;
        let before = skills.now();
        assert_eq!(before.source("notes"), Some(SkillSource::Personal));
        assert!(before.get("deploy").is_none() && before.list().len() == 1);
        assert_eq!(waiting(&before), [("deploy", Standing::New)]);
        let shown = before.waiting().next().expect("one waits").shown.clone();

        let other = FileShown::new(&shown.path, "Ship something else.");
        let refused = skills.answer(other, Answer::Use).await;
        assert_eq!(refused, Err(AnswerError::NotAsShown));
        assert!(skills.now().get("deploy").is_none());

        skills
            .answer(shown.clone(), Answer::Use)
            .await
            .expect("kept");
        let after = skills.now();
        assert_eq!(after.source("deploy"), Some(SkillSource::Project));
        assert!(after.get("deploy").is_some() && waiting(&after).is_empty());
        // Somebody who holds the earlier list keeps it.
        assert!(before.get("deploy").is_none());

        // The next start knows the answer, for the same text alone.
        assert!(place.read().await.now().get("deploy").is_some());
        place.write(PROJECT, "deploy", "Ship it twice.");
        let changed = place.read().await.now();
        assert!(changed.get("deploy").is_none());
        let was = Standing::Changed { was: Answer::Use };
        assert_eq!(waiting(&changed), [("deploy", was)]);
    }

    #[tokio::test]
    async fn an_agreement_can_be_taken_back() {
        let mut place = place().await;
        place.write(PROJECT, "deploy", "Ship it.");
        let skills = place.read().await;
        let shown = skills.now().waiting().next().expect("one").shown.clone();
        skills
            .answer(shown.clone(), Answer::Use)
            .await
            .expect("kept");
        skills.answer(shown, Answer::LeaveOut).await.expect("kept");
        let left = Standing::Answered(Answer::LeaveOut);
        for registry in [skills.now(), place.read().await.now()] {
            assert!(registry.get("deploy").is_none());
            assert_eq!(waiting(&registry), [("deploy", left)]);
        }
    }

    #[tokio::test]
    async fn the_first_to_have_a_name_keeps_it() {
        let mut place = place().await;
        for (folder, says) in [
            (PROJECT, "root"),
            ("shop/api/.agents/skills", "api"),
            ("own", "own"),
        ] {
            place.write(folder, "both", says);
            if folder != "own" {
                place.write(folder, "theirs", says);
            }
        }
        place.write("own", "given", "own");
        place.write("given", "given", "given");
        let given = place.dir.path().join("given");
        let given = SkillRegistry::from_paths(&[&given]).await.expect("loads");

        let now = place.read_with(given).await.now();

        assert_eq!(now.get("given").expect("there").content.trim(), "given");
        assert_eq!(now.source("given"), Some(SkillSource::Configured));
        assert_eq!(now.source("both"), Some(SkillSource::Personal));
        let theirs: Vec<_> = now.waiting().map(|w| w.skill.content.trim()).collect();
        assert_eq!(theirs, ["api"], "the closest folder comes first");
        let taken = now.skipped().iter();
        let taken = taken.filter(|s| matches!(s.error, SkillsError::NameTaken { .. }));
        assert_eq!(taken.count(), 4, "{:?}", now.skipped());
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_a_skill_is_passed_over_with_the_reason() {
        let mut place = place().await;
        for name in ["Release Notes", "two\nlines", "-dash"] {
            place.write("own", name, "x");
            place.write(PROJECT, name, "x");
        }
        std::fs::create_dir_all(place.dir.path().join("own/empty")).expect("a folder");
        let now = place.read().await.now();
        assert!(now.is_empty() && now.waiting().next().is_none());
        assert_eq!(now.skipped().len(), 6, "{:?}", now.skipped());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_projects_link_out_of_the_checkout_is_not_followed_and_a_persons_is() {
        let mut place = place().await;
        place.write("elsewhere", "linked", "x");
        let target = place.dir.path().join("elsewhere/linked");
        for folder in ["own", PROJECT] {
            let folder = place.dir.path().join(folder);
            std::fs::create_dir_all(&folder).expect("a folder");
            let name = if folder.ends_with("own") { "a" } else { "b" };
            std::os::unix::fs::symlink(&target, folder.join(name)).expect("a link");
        }
        let now = place.read().await.now();
        assert_eq!(now.source("linked"), Some(SkillSource::Personal));
        assert!(now.waiting().next().is_none());
        assert!(matches!(
            now.skipped()[0].error,
            SkillsError::LeftOut {
                reason: crate::instructions::LeftOutReason::OutsideWorkspace { .. },
                ..
            }
        ));
    }
}
