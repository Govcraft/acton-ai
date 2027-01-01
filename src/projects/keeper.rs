//! The actor that owns which projects there are.
//!
//! It does one thing after the other, a look at the folder or a change to a
//! file, as work beside the mailbox that comes back as one message. Each ends
//! with a look, so what is known afterwards is what the files say.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use acton_reactive::prelude::*;

use super::file::ProjectFile;
use super::folder::{FoundProject, ProjectChangeError, ProjectFolder, ProjectList, SaveProjectTo};
use super::work::shown_check as shown;
use crate::agreements::{self, Answer, FileShown};
use crate::clock::TimeSource;
use crate::tell;

/// Asks for the projects as their files are now.
///
/// Nobody watches the folder. Ask before you show the person which projects
/// there are, and before work on one begins.
#[acton_message]
pub struct LookAtProjects;

/// Reply to [`LookAtProjects`].
#[acton_message]
pub struct ProjectsLooked {
    /// The projects, as a look found them that began after it was asked for.
    pub now: Arc<ProjectList>,
}

impl Request for LookAtProjects {
    type Response = ProjectsLooked;
}

/// Saves a project's file, for the person.
///
/// What a form changed goes through
/// [`ProjectFile::written_into`](super::ProjectFile::written_into) first.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct SaveProject {
    /// Where to.
    pub to: SaveProjectTo,
    /// All of the file's text.
    pub text: String,
}

/// Reply to [`SaveProject`].
#[acton_message]
pub struct ProjectSaved {
    /// The project as it is now, or why nothing was changed.
    pub result: Result<FoundProject, ProjectChangeError>,
}

impl Request for SaveProject {
    type Response = ProjectSaved;
}

/// Deletes a project's file, for the person. It is gone for good. The
/// project's folders stay as they are.
///
/// Refused with [`ProjectChangeError::HasTasks`] while a task of the project
/// is at work, or has a worktree that the person did not merge, keep or throw
/// away. The tasks that are finished stay where they are kept, and no new
/// project takes them over.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct RemoveProject {
    /// The file, as the person was shown it.
    pub shown: FileShown,
}

/// Reply to [`RemoveProject`].
#[acton_message]
pub struct ProjectRemoved {
    /// Why the file is still there, if it is.
    pub result: Result<(), ProjectChangeError>,
}

impl Request for RemoveProject {
    type Response = ProjectRemoved;
}

/// Notes that the person agreed to the commands that check a project's tasks,
/// as far as they typed them: into a form, an editor or on a command line.
/// Send it each time they saved a project.
///
/// - A command that no version had before is theirs, for each folder it is for.
/// - One that was there before may be somebody else's, also where it is for
///   more folders now. What they agreed to for one folder holds for a new one
///   too. About the rest they are asked, with
///   [`AnswerCheck`](super::work::AnswerCheck).
///
/// No tool a model is given sends this.
#[acton_message]
pub struct AgreeToChecks {
    /// The project's file.
    pub file: PathBuf,
    /// The project as they saved it.
    pub saved: Box<ProjectFile>,
    /// What the file said before, in each version that they saw while they
    /// typed. Empty when all commands in it are theirs: in a project that they
    /// made, or after they gave them again. Send nothing where they saw a
    /// version that can't be read: a command may be in it.
    pub before: Vec<ProjectFile>,
    /// Their home folder, which `~` in the project stands for.
    pub home: PathBuf,
    /// Where the answers are kept: the file that the tasks are given with
    /// [`WorkConfig::agreed_in`](super::work::WorkConfig::agreed_in).
    pub kept_in: PathBuf,
}

/// Reply to [`AgreeToChecks`].
#[acton_message]
pub struct ChecksAgreed {
    /// Why it isn't kept, if it is not.
    pub result: Result<(), ProjectChangeError>,
}

impl Request for AgreeToChecks {
    type Response = ChecksAgreed;
}

/// The projects are others than before.
///
/// Broadcast after a look or a change that made a difference. A task that
/// runs goes on with what it began with.
#[acton_message]
#[non_exhaustive]
pub struct ProjectsChanged {
    /// The projects as they are now.
    pub now: Arc<ProjectList>,
}

/// To the keeper: what was under way is done.
#[acton_message]
struct WorkDone {
    now: ProjectList,
    answers: Vec<(OutboundEnvelope, Said)>,
}

/// What was asked for.
#[derive(Clone, Debug)]
enum Asked {
    Look,
    Save(SaveProject),
    Remove(RemoveProject),
    Agree(AgreeToChecks),
}

/// What is said to whoever asked.
#[derive(Clone, Debug)]
enum Said {
    Looked,
    Saved(Box<Result<FoundProject, ProjectChangeError>>),
    Removed(Result<(), ProjectChangeError>),
    Agreed(Result<(), ProjectChangeError>),
}

/// Reads and writes the projects that a person keeps in files.
///
/// ```rust,ignore
/// let folder = acton_ai::projects::own_folder().ok_or("no home folder")?;
/// let tasks = acton_ai::projects::work::default_place().ok_or("no data folder")?;
/// let keeper = ProjectKeeper::spawn(&mut runtime, folder, tasks).await;
///
/// let mut project = ProjectFile::new("stats-lib 1.0");
/// project.folders = vec!["~/code/stats-lib".into()];
/// let (to, text) = (SaveProjectTo::New, project.to_text()?);
/// let made = keeper.ask(SaveProject { to, text }).await?.result?;
/// assert_eq!(made.key, "stats-lib-1-0");
/// ```
#[acton_actor]
pub struct ProjectKeeper {
    folder: Option<Arc<ProjectFolder>>,
    /// What the last look found.
    now: Arc<ProjectList>,
    waiting: VecDeque<(Asked, OutboundEnvelope)>,
    is_at_work: bool,
}

impl ProjectKeeper {
    /// Starts the actor over `folder`, which need not be there:
    /// [`own_folder`](super::own_folder) is the one that every application
    /// shares. `tasks` is where the projects' tasks are kept, as in
    /// [`WorkConfig::new`](super::work::WorkConfig::new):
    /// [`default_place`](super::work::default_place) is what they share. It
    /// reads nothing before it is asked to.
    pub async fn spawn(
        runtime: &mut ActorRuntime,
        folder: impl Into<PathBuf>,
        tasks: impl Into<PathBuf>,
    ) -> ActorHandle {
        let mut keeper = runtime.new_actor_with_name::<Self>("projects".to_string());
        keeper.model.folder = Some(Arc::new(ProjectFolder {
            files: folder.into(),
            tasks: tasks.into(),
        }));
        keeper
            .mutate_on_sync::<LookAtProjects>(|actor, ctx| {
                take(actor, Asked::Look, ctx.reply_envelope());
            })
            .mutate_on_sync::<SaveProject>(|actor, ctx| {
                let asked = Asked::Save(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on_sync::<RemoveProject>(|actor, ctx| {
                let asked = Asked::Remove(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on_sync::<AgreeToChecks>(|actor, ctx| {
                let asked = Asked::Agree(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on::<WorkDone>(|actor, ctx| {
                let WorkDone { now, answers } = ctx.message().clone();
                let is_new = now != *actor.model.now;
                if is_new {
                    actor.model.now = Arc::new(now);
                }
                actor.model.is_at_work = false;
                go_on(actor);
                let now = Arc::clone(&actor.model.now);
                let broker = actor.broker().clone();
                Reply::pending(async move {
                    if is_new {
                        let now = Arc::clone(&now);
                        broker.broadcast(ProjectsChanged { now }).await;
                    }
                    for (asker, said) in answers {
                        tell_asker(&asker, said, &now).await;
                    }
                })
            });
        keeper.start().await
    }
}

async fn tell_asker(asker: &OutboundEnvelope, said: Said, now: &Arc<ProjectList>) {
    match said {
        Said::Looked => {
            let now = Arc::clone(now);
            tell::the_asker(asker, ProjectsLooked { now }).await;
        }
        Said::Saved(result) => {
            let result = *result;
            tell::the_asker(asker, ProjectSaved { result }).await;
        }
        Said::Removed(result) => tell::the_asker(asker, ProjectRemoved { result }).await,
        Said::Agreed(result) => tell::the_asker(asker, ChecksAgreed { result }).await,
    }
}

fn take(actor: &mut ManagedActor<Started, ProjectKeeper>, asked: Asked, asker: OutboundEnvelope) {
    actor.model.waiting.push_back((asked, asker));
    go_on(actor);
}

/// Begins what was asked for next, unless something is under way.
fn go_on(actor: &mut ManagedActor<Started, ProjectKeeper>) {
    let model = &mut actor.model;
    if model.is_at_work {
        return;
    }
    let Some(folder) = model.folder.clone() else {
        return;
    };
    let Some((asked, asker)) = model.waiting.pop_front() else {
        return;
    };
    let mut askers = vec![asker];
    if matches!(asked, Asked::Look) {
        // One look answers all who wait for one next.
        let more = model.waiting.iter();
        let more = more.take_while(|(asked, _)| matches!(asked, Asked::Look));
        let more = more.count();
        askers.extend(model.waiting.drain(..more).map(|(_, asker)| asker));
    }
    model.is_at_work = true;
    let before = Arc::clone(&model.now);
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let failing = asked.clone();
        let done = runtime::task::spawn_blocking(move || do_it(&folder, asked)).await;
        let (now, said) = done.unwrap_or_else(|_| (before.as_ref().clone(), failing.cut_off()));
        let answers = askers.into_iter().map(|asker| (asker, said.clone()));
        let answers = answers.collect();
        tell::while_running(&keeper, WorkDone { now, answers }).await;
    });
}

fn do_it(folder: &ProjectFolder, asked: Asked) -> (ProjectList, Said) {
    match asked {
        Asked::Look => (folder.find(), Said::Looked),
        Asked::Save(SaveProject { to, text }) => {
            let saved = folder.save(&to, &text);
            let now = folder.find();
            let saved = saved.and_then(|shown| {
                let saved = now.iter().find(|found| found.shown == shown);
                // Somebody else may have been at it since.
                saved.cloned().ok_or(ProjectChangeError::NotFound)
            });
            (now, Said::Saved(Box::new(saved)))
        }
        Asked::Remove(RemoveProject { shown }) => {
            let removed = folder.remove(&shown);
            (folder.find(), Said::Removed(removed))
        }
        Asked::Agree(agree) => (folder.find(), Said::Agreed(agreed(&agree))),
    }
}

fn agreed(to: &AgreeToChecks) -> Result<(), ProjectChangeError> {
    let failed = |error: std::io::Error| ProjectChangeError::Failed {
        path: to.kept_in.clone(),
        reason: error.to_string(),
    };
    let before = to.before.iter().flat_map(|one| one.checks_at(&to.home));
    let before: Vec<_> = before.collect();
    let now = TimeSource::system().now();
    for check in to.saved.checks_at(&to.home) {
        if before.contains(&check) {
            continue;
        }
        let (folder, command) = check;
        let mut same = before.iter().filter(|(_, had)| *had == command).peekable();
        let is_typed = same.peek().is_none();
        let may = is_typed
            || same.try_fold(false, |may, (had, _)| {
                let is_shown = shown(&to.file, had, command);
                let answer = agreements::state_in(&to.kept_in, &is_shown).map_err(failed)?;
                Ok(may || answer.answer() == Some(Answer::Use))
            })?;
        if may {
            let is_shown = shown(&to.file, &folder, command);
            let kept = agreements::record_in(&to.kept_in, &is_shown, Answer::Use, now);
            kept.map_err(failed)?;
        }
    }
    Ok(())
}

impl Asked {
    /// The work ended without a result.
    fn cut_off(self) -> Said {
        let why = ProjectChangeError::Failed {
            path: PathBuf::new(),
            reason: "the work was cut off".to_string(),
        };
        match self {
            Self::Look => Said::Looked,
            Self::Save(_) => Said::Saved(Box::new(Err(why))),
            Self::Remove(_) => Said::Removed(Err(why)),
            Self::Agree(_) => Said::Agreed(Err(why)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::instructions::LeftOutReason;
    use crate::projects::WhyNoProject;

    struct Place {
        _host: ActorHost,
        runtime: ActorRuntime,
        _dir: tempfile::TempDir,
        root: PathBuf,
        keeper: ActorHandle,
    }

    async fn place() -> Place {
        let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let dir = tempfile::tempdir().expect("a folder");
        let root = dir.path().canonicalize().expect("it is there");
        let keeper =
            ProjectKeeper::spawn(&mut runtime, root.join("projects"), root.join("tasks")).await;
        Place {
            _host: host,
            runtime,
            _dir: dir,
            root,
            keeper,
        }
    }

    impl Place {
        async fn look(&self) -> Arc<ProjectList> {
            let looked = self.keeper.ask(LookAtProjects).await;
            looked.expect("an answer").now
        }

        async fn save(
            &self,
            to: SaveProjectTo,
            text: &str,
        ) -> Result<FoundProject, ProjectChangeError> {
            let text = text.to_string();
            let saved = self.keeper.ask(SaveProject { to, text }).await;
            saved.expect("an answer").result
        }

        async fn remove(&self, shown: &FileShown) -> Result<(), ProjectChangeError> {
            let shown = shown.clone();
            let removed = self.keeper.ask(RemoveProject { shown }).await;
            removed.expect("an answer").result
        }
    }

    #[tokio::test]
    async fn a_project_is_made_changed_and_deleted() {
        let mut place = place().await;
        let (heard, mut news) = tokio::sync::mpsc::unbounded_channel();
        let mut listener = place
            .runtime
            .new_actor_with_name::<Heard>("heard".to_string());
        listener.act_on_sync::<ProjectsChanged>(move |_, ctx| {
            let _ = heard.send(ctx.message().now.iter().count());
        });
        listener.handle().subscribe::<ProjectsChanged>().await;
        let _listener = listener.start().await;
        assert_eq!(*place.look().await, ProjectList::default());

        let new = ProjectFile::new("Tea shop").to_text().expect("written");
        let made = place.save(SaveProjectTo::New, &new).await.expect("saved");
        assert_eq!(made.key, "tea-shop");
        assert_eq!(made.shown.path, place.root.join("projects/tea-shop.md"));
        let other = place.save(SaveProjectTo::New, &new).await.expect("saved");
        assert_eq!(other.key, "tea-shop-2");
        place.remove(&other.shown).await.expect("removed");

        // It keeps its key, whatever it is called.
        let mut project = made.project.clone();
        project.name = "Tea and cake".to_string();
        let text = project.written_into(&made.text).expect("written");
        let over = SaveProjectTo::Over(made.shown.clone());
        let saved = place.save(over.clone(), &text).await.expect("saved");
        assert_eq!((saved.key.as_str(), &saved.project), ("tea-shop", &project));

        // What the person was shown is not what is there now.
        let not = place.save(over, &new).await.expect_err("it was changed");
        assert_eq!(not, ProjectChangeError::ChangedSince { text: text.into() });
        place.remove(&made.shown).await.expect_err("the same");
        place.remove(&saved.shown).await.expect("removed");
        assert_eq!(*place.look().await, ProjectList::default());
        for wanted in [1, 2, 1, 1, 0] {
            assert_eq!(news.recv().await, Some(wanted));
        }
        assert!(
            news.try_recv().is_err(),
            "nobody hears of what changed nothing"
        );
    }

    #[acton_actor]
    struct Heard;

    #[tokio::test]
    async fn only_what_the_person_typed_is_agreed_to() {
        let place = place().await;
        let (file, home) = (place.root.join("shop.md"), place.root.clone());
        let kept_in = place.root.join("agreed/files.jsonl");
        let project = |check: &str, folders: &[&str]| {
            let folders = folders.join(", ");
            let text = format!("---\nfolders: [{folders}]\ncheck: {check}\n---\n");
            ProjectFile::parse(&text, "shop").expect("a project")
        };
        let saves = async |saved: ProjectFile, before: &[&ProjectFile]| {
            let agree = AgreeToChecks {
                file: file.clone(),
                saved: Box::new(saved),
                before: before.iter().copied().cloned().collect(),
                home: home.clone(),
                kept_in: kept_in.clone(),
            };
            let agreed = place.keeper.ask(agree).await.expect("an answer").result;
            agreed.expect("it is kept");
        };
        let may = |folder: &str, command: &str| {
            let is_shown = shown(&file, &home.join(folder), command);
            let state = agreements::state_in(&kept_in, &is_shown).expect("read");
            state.answer() == Some(Answer::Use)
        };
        // A command of somebody else's stays that when a folder is added.
        let theirs = project("make theirs", &["~/shop"]);
        let more = project("make theirs", &["~/shop", "~/web"]);
        saves(more.clone(), &[&theirs]).await;
        assert!(!may("shop", "make theirs") && !may("web", "make theirs"));
        // One for its own folder is typed, and the other is as it was.
        let mixed = project("{web: make mine, shop: make theirs}", &["~/shop", "~/web"]);
        saves(mixed, &[&more]).await;
        assert!(may("web", "make mine") && !may("shop", "make theirs"));

        // What they agreed to goes along to another folder.
        let mine = project("make mine", &["~/web"]);
        let wide = project("make mine", &["~/web", "~/api"]);
        saves(wide.clone(), &[&mine]).await;
        assert!(may("api", "make mine") && !may("shop", "make mine"));
        // Nothing was there before, or they gave it again.
        saves(theirs, &[]).await;
        assert!(may("shop", "make theirs") && !may("web", "make theirs"));
    }

    #[tokio::test]
    async fn a_project_with_an_unfinished_task_stays() {
        let place = place().await;
        let new = ProjectFile::new("Shop").to_text().expect("written");
        let made = place.save(SaveProjectTo::New, &new).await.expect("saved");
        let tasks = place.root.join("tasks/shop");
        std::fs::create_dir_all(&tasks).expect("made");
        let task = tasks.join("0001.json");
        std::fs::write(&task, "{}").expect("written");
        let not = place.remove(&made.shown).await.expect_err("it has a task");
        assert!(
            matches!(not, ProjectChangeError::HasTasks(has) if has.unreadable == 1),
            "{not:?}"
        );
        assert!(place.look().await.get("shop").is_some());

        // Somebody deletes the file by hand. Another project of that name
        // doesn't get the tasks of the first.
        std::fs::remove_file(&made.shown.path).expect("gone");
        let other = place.save(SaveProjectTo::New, &new).await.expect("saved");
        assert_eq!(other.key, "shop-2");
        place.remove(&other.shown).await.expect("removed");
        std::fs::remove_file(&task).expect("gone");
        let again = place.save(SaveProjectTo::New, &new).await.expect("saved");
        assert_eq!(again.key, "shop");
        place.remove(&again.shown).await.expect("removed");
    }

    #[tokio::test]
    async fn a_file_that_is_no_project_is_said_with_why() {
        let place = place().await;
        let folder = place.root.join("projects");
        std::fs::create_dir(&folder).expect("made");
        let broken = "---\ntasks_at_once: many\n---\n";
        std::fs::write(folder.join("broken.md"), broken).expect("written");
        std::fs::write(folder.join("notes.txt"), "no project").expect("written");
        std::fs::write(folder.join("Fine One.md"), "---\n---\n").expect("written");
        let list = place.look().await;
        let keys: Vec<_> = list.iter().map(|found| found.key.as_str()).collect();
        assert_eq!(keys, ["Fine One"]);
        let [problem] = list.problems() else {
            panic!("one is broken: {list:?}");
        };
        assert!(matches!(&problem.why, WhyNoProject::NotAProject(why) if why.line == Some(2)));

        // The person puts it right in the app.
        let (shown, text) = problem.read.clone().expect("it was read");
        let not = place.save(SaveProjectTo::Over(shown.clone()), &text).await;
        assert!(matches!(not, Err(ProjectChangeError::NotAProject(_))));
        let right = broken.replace("many", "2");
        let saved = place.save(SaveProjectTo::Over(shown), &right).await;
        assert_eq!(saved.expect("saved").project.tasks_at_once, Some(2));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_that_a_tool_could_change_is_left_out() {
        use std::os::unix::fs::{symlink, PermissionsExt as _};
        let place = place().await;
        let new = ProjectFile::new("Shop").to_text().expect("written");
        let made = place.save(SaveProjectTo::New, &new).await.expect("saved");
        let about = std::fs::metadata(&made.shown.path).expect("there");
        assert_eq!(about.permissions().mode() & 0o777, 0o600);

        let outside = place.root.join("checkout.md");
        std::fs::write(&outside, &new).expect("written");
        symlink(&outside, place.root.join("projects/linked.md")).expect("linked");
        let list = place.look().await;
        assert!(list.get("linked").is_none());
        let why = &list.problems()[0].why;
        let is_outside =
            |why: &LeftOutReason| matches!(why, LeftOutReason::OutsideWorkspace { .. });
        assert!(matches!(why, WhyNoProject::LeftOut(why) if is_outside(why)));
        let shown = FileShown::new(&outside, &new);
        let not = place.remove(&shown).await;
        assert_eq!(not, Err(ProjectChangeError::NotFound));
        assert!(outside.exists());
    }
}
