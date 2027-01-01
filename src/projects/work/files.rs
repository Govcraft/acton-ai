//! The files that tasks are kept in, and the actor that writes them.
//!
//! Each task is a JSON file, `<project>/<number>.json`. Several programs can
//! have the same project open, so nobody writes back what they read earlier:
//! a [`Changed`] says what is different, and the file is read again under the
//! folder's lock just before it is written. A file that has something in it
//! this version doesn't know, as a newer one writes it, is never written.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use acton_reactive::prelude::*;

use super::check::TaskCheck;
use super::task::{EndedBy, Task, TaskStage, COORDINATOR};
use super::TaskError;
use crate::accounting::{Allowance, SpendCarried};
use crate::owner_only;
use crate::session::note::AnsweredBy;
use crate::tell;
use crate::types::{ConversationId, ProjectVisitId, WorktreeId};
use crate::worktrees::write_whole;

const ENDING: &str = "json";

/// A task's file that this version can't read. It stays as it is, and so
/// does its worktree.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnreadableTask {
    /// The task's number.
    pub number: u32,
    /// Its file.
    pub path: PathBuf,
    /// What is in the way.
    pub why: String,
}

/// Every task of a project, by number.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct TaskList {
    pub(super) tasks: Vec<Task>,
    pub(super) unreadable: Vec<UnreadableTask>,
    /// What is kept of the project's coordinator, when it has one that this
    /// version can read.
    pub(super) coordinator: Option<Task>,
}

/// The tasks of a project that something is still to become of: each is
/// counted once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnfinishedTasks {
    /// Those that an agent works on, or that wait for one. A task that was at
    /// work when its program was killed is among them until the project is
    /// opened again.
    pub at_work: usize,
    /// Others with a worktree that the person did not merge, keep or throw
    /// away. There may be a change in it.
    pub undecided: usize,
    /// Those whose file this version can't read.
    pub unreadable: usize,
}

impl UnfinishedTasks {
    /// How many there are.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.at_work + self.undecided + self.unreadable
    }

    /// Counts `task`, unless nothing is to become of it any more.
    pub(super) fn add(&mut self, task: &Task) {
        match task.stage {
            TaskStage::Waiting | TaskStage::Working => self.at_work += 1,
            _ if task.stage.is_over() => {}
            _ => self.undecided += usize::from(task.worktree.is_some()),
        }
    }
}

/// Does `then` unless a task kept in `folder` is unfinished. No program
/// hands one out or changes one meanwhile.
pub(in crate::projects) fn unless_unfinished<T>(
    folder: &Path,
    then: impl FnOnce() -> T,
) -> io::Result<Result<T, UnfinishedTasks>> {
    // Nothing is made for a project that never had a task.
    let _held = folder.try_exists()?.then(|| lock(folder)).transpose()?;
    let mut unfinished = UnfinishedTasks::default();
    for (_, path) in numbered(folder)? {
        match read(&path) {
            Ok(task) => unfinished.add(&task),
            Err(TaskError::NoSuchTask) => {}
            Err(_) => unfinished.unreadable += 1,
        }
    }
    Ok(match unfinished.count() {
        0 => Ok(then()),
        _ => Err(unfinished),
    })
}

/// Whether tasks are kept in `folder`, finished ones too, or the chat of a
/// coordinator.
pub(in crate::projects) fn has_tasks(folder: &Path) -> io::Result<bool> {
    Ok(!numbered(folder)?.is_empty() || file_of(folder, COORDINATOR).try_exists()?)
}

/// To the [`TaskFiles`]: read them all.
#[acton_message]
pub(super) struct ReadTasks;

#[acton_message]
pub(super) struct TasksRead {
    pub(super) result: Result<Arc<TaskList>, TaskError>,
}

impl Request for ReadTasks {
    type Response = TasksRead;
}

/// How the file of a task was: its size, and when it was written.
type Stamp = (u64, Option<SystemTime>);

/// That of each task, by its number.
pub(super) type Stamps = BTreeMap<u32, Stamp>;

/// To the [`TaskFiles`]: read the tasks whose files are not as they were
/// `seen`.
#[acton_message]
pub(super) struct SeekTasks {
    pub(super) seen: Arc<Stamps>,
}

/// Reply to [`SeekTasks`].
#[acton_message]
pub(super) struct TasksSought {
    pub(super) result: Result<Sought, TaskError>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Sought {
    /// How the files are now.
    pub(super) seen: Arc<Stamps>,
    /// The tasks in those that are different or new.
    pub(super) changed: Vec<Task>,
}

impl Request for SeekTasks {
    type Response = TasksSought;
}

/// To the [`TaskFiles`]: keep this one. It gets its number.
#[acton_message]
pub(super) struct AddTask(pub(super) Task);

/// To the [`TaskFiles`]: this is the project's coordinator, unless there is
/// one. The answer is the one there is.
#[acton_message]
pub(super) struct KeepCoordinator(pub(super) Task);

/// To the [`TaskFiles`]: this is different about a task.
#[acton_message]
pub(super) struct ChangeTask {
    pub(super) number: u32,
    pub(super) change: Changed,
}

/// What is different about a task.
#[derive(Clone, Debug)]
pub(super) enum Changed {
    /// Nothing: only what the file says now is wanted.
    Nothing,
    Stage(TaskStage),
    /// The person decided this, and it is about to be carried out. `None`
    /// when that came to nothing.
    EndsAs(Option<TaskStage>),
    /// The person wanted to merge it, and that came to nothing, because of
    /// this.
    MergeRefused(String),
    /// What it is only when an agent worked on it until now.
    StageIfWorking(TaskStage),
    /// The program that worked on it, or was about to go on with it, ended
    /// like this.
    BreaksOff(EndedBy),
    /// An agent takes it up where it stopped, by itself or because somebody
    /// said so.
    GoesOn {
        by_itself: bool,
    },
    /// Its agent did not get to work after all, and it is as it was.
    GoesBack(Broke),
    /// This model takes it up.
    WorksWith(AnsweredBy),
    /// It stays broken off.
    PutOff,
    Worktree(WorktreeId),
    /// This came of checking its work. `said` is the end of its answer, and
    /// `None` when the agent goes back to work for it. Without a `check`,
    /// what is known from the last one holds.
    Checked {
        check: Option<Box<TaskCheck>>,
        said: Option<String>,
    },
    /// A check of its work is so far, and goes on.
    CheckedSoFar(Box<TaskCheck>),
    /// Its chat was opened, and ends with this answer. Nobody worked on it
    /// since, so what is known of the work stays known.
    FoundAnswered(TaskStage),
    /// Its change was fitted to the branch, and nobody has checked that.
    Fitted,
    /// The other version of its change is in its worktree now.
    Swapped,
    /// This program has its chat open now.
    OpensIn(ProjectVisitId),
    /// Its chat begins.
    Begins(ConversationId),
    Title(String),
    /// This was said to its agent after what was asked first.
    Later(Vec<String>),
    /// It may use this.
    Budget(Option<Allowance>),
    /// It used this as well.
    Spent(SpendCarried),
    /// This one answers from now on, on this provider.
    AnsweredBy(Option<String>, String),
    /// The coordinator was told this of the tasks.
    Knows(BTreeMap<u32, String>),
}

/// How far a task was before an agent was to take it up.
#[derive(Clone, Debug)]
pub(super) struct Broke {
    stage: TaskStage,
    ended_by: Option<EndedBy>,
    went_on: bool,
}

impl Broke {
    pub(super) fn of(task: &Task) -> Self {
        Self {
            stage: task.stage.clone(),
            ended_by: task.ended_by,
            went_on: task.went_on,
        }
    }
}

/// The task as its file says from now on.
#[acton_message]
pub(super) struct TaskKept {
    pub(super) result: Result<Task, TaskError>,
}

impl Request for AddTask {
    type Response = TaskKept;
}

impl Request for KeepCoordinator {
    type Response = TaskKept;
}

impl Request for ChangeTask {
    type Response = TaskKept;
}

/// Keeps the tasks of one project in their files, one change after the other.
#[acton_actor]
pub(super) struct TaskFiles {
    folder: Option<Arc<Path>>,
}

impl TaskFiles {
    pub(super) async fn start(runtime: &mut ActorRuntime, folder: PathBuf) -> ActorHandle {
        let mut files = runtime.new_actor_with_name::<Self>("task_files".to_string());
        files.model.folder = Some(folder.into());
        files
            .mutate_on::<ReadTasks>(|actor, ctx| {
                let asker = ctx.reply_envelope();
                let work = actor.model.beside(read_all);
                Reply::pending(async move {
                    let result = work.await.map(Arc::new);
                    tell::the_asker(&asker, TasksRead { result }).await;
                })
            })
            .mutate_on::<SeekTasks>(|actor, ctx| {
                let asker = ctx.reply_envelope();
                let seen = Arc::clone(&ctx.message().seen);
                let work = actor.model.beside(move |folder| seek(folder, &seen));
                Reply::pending(async move {
                    let result = work.await;
                    tell::the_asker(&asker, TasksSought { result }).await;
                })
            })
            .mutate_on::<AddTask>(|actor, ctx| {
                let asker = ctx.reply_envelope();
                let task = ctx.message().0.clone();
                let work = actor.model.beside(move |folder| add(folder, task));
                Reply::pending(async move {
                    let result = work.await;
                    tell::the_asker(&asker, TaskKept { result }).await;
                })
            })
            .mutate_on::<KeepCoordinator>(|actor, ctx| {
                let asker = ctx.reply_envelope();
                let task = ctx.message().0.clone();
                let work = actor
                    .model
                    .beside(move |folder| keep_coordinator(folder, task));
                Reply::pending(async move {
                    let result = work.await;
                    tell::the_asker(&asker, TaskKept { result }).await;
                })
            })
            .mutate_on::<ChangeTask>(|actor, ctx| {
                let asker = ctx.reply_envelope();
                let ChangeTask { number, change } = ctx.message().clone();
                let work = actor
                    .model
                    .beside(move |folder| make_change(folder, number, change));
                Reply::pending(async move {
                    let result = work.await;
                    tell::the_asker(&asker, TaskKept { result }).await;
                })
            });
        files.start().await
    }

    /// Does `work`, which blocks, off the threads that the actors run on.
    fn beside<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Path) -> Result<T, TaskError> + Send + 'static,
    ) -> impl std::future::Future<Output = Result<T, TaskError>> + Send + 'static {
        let folder = self.folder.clone().unwrap_or_else(|| Path::new("").into());
        async move {
            let done = runtime::task::spawn_blocking(move || work(&folder)).await;
            done.unwrap_or_else(|error| Err(not_kept(&io::Error::other(error))))
        }
    }
}

fn not_kept(error: &io::Error) -> TaskError {
    TaskError::NotKept {
        why: error.to_string(),
    }
}

fn file_of(folder: &Path, number: u32) -> PathBuf {
    if number == COORDINATOR {
        return folder.join(format!("coordinator.{ENDING}"));
    }
    folder.join(format!("{number:04}.{ENDING}"))
}

fn read(path: &Path) -> Result<Task, TaskError> {
    let text = match std::fs::read(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Err(TaskError::NoSuchTask),
        Err(error) => return Err(not_kept(&error)),
    };
    let read = serde_json::from_slice(&text);
    read.map_err(|error| TaskError::NotReadable {
        why: error.to_string(),
    })
}

/// The files with a number for a name, by that.
fn numbered(folder: &Path) -> io::Result<Vec<(u32, PathBuf)>> {
    let entries = match std::fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut numbered = Vec::new();
    for entry in entries {
        let path = entry?.path();
        let is_ours = path.extension().is_some_and(|ending| ending == ENDING);
        let stem = path.file_stem().and_then(|stem| stem.to_str());
        if let Some(number) = stem.filter(|_| is_ours).and_then(|stem| stem.parse().ok()) {
            numbered.push((number, path));
        }
    }
    numbered.sort();
    Ok(numbered)
}

fn seek(folder: &Path, seen: &Arc<Stamps>) -> Result<Sought, TaskError> {
    let files = numbered(folder).map_err(|error| not_kept(&error))?;
    let stamped = files.into_iter().filter_map(|(number, path)| {
        let about = path.metadata().ok()?;
        Some((number, path, (about.len(), about.modified().ok())))
    });
    let (mut now, mut changed) = (Stamps::new(), Vec::new());
    for (number, path, stamp) in stamped {
        if seen.get(&number) != Some(&stamp) {
            // What can't be read is shown by the next look at all of them.
            changed.extend(read(&path).ok().filter(|task| task.number == number));
        }
        now.insert(number, stamp);
    }
    let seen = match now == **seen {
        true => Arc::clone(seen),
        false => Arc::new(now),
    };
    Ok(Sought { seen, changed })
}

fn read_all(folder: &Path) -> Result<TaskList, TaskError> {
    let mut list = TaskList::default();
    for (number, path) in numbered(folder).map_err(|error| not_kept(&error))? {
        match read(&path) {
            Ok(task) if task.number == number => list.tasks.push(task),
            Ok(_) => list.unreadable.push(UnreadableTask {
                number,
                path,
                why: "its number is not the one of its file".to_string(),
            }),
            // It went a moment ago.
            Err(TaskError::NoSuchTask) => {}
            Err(why) => list.unreadable.push(UnreadableTask {
                number,
                path,
                why: why.to_string(),
            }),
        }
    }
    list.coordinator = match read(&file_of(folder, COORDINATOR)) {
        Ok(task) => Some(task),
        Err(TaskError::NoSuchTask) => None,
        Err(why) => {
            tracing::warn!(%why, "the project's coordinator can't be read");
            None
        }
    };
    Ok(list)
}

/// Holds the folder's lock until it is dropped. Whoever has it writes one
/// small file.
fn lock(folder: &Path) -> io::Result<File> {
    owner_only::create_dir_all(folder)?;
    let file = owner_only::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(folder.join("lock"))?;
    match file.lock() {
        // There is nothing to lock with on some network folders.
        Err(error) if error.kind() == io::ErrorKind::Unsupported => {}
        locked => locked?,
    }
    Ok(file)
}

fn add(folder: &Path, task: Task) -> Result<Task, TaskError> {
    numbered_anew(folder, task).map_err(|error| not_kept(&error))
}

fn numbered_anew(folder: &Path, mut task: Task) -> io::Result<Task> {
    let _held = lock(folder)?;
    let last = numbered(folder)?.last().map_or(0, |(number, _)| *number);
    task.number = last.saturating_add(1);
    // The end of its id, so that no chat of the person's has the name.
    let id = task.id.to_string();
    let end = id.get(id.len().saturating_sub(4)..).unwrap_or_default();
    task.chat = format!("{}-{}-{end}", task.chat, task.number);
    save(folder, &task)?;
    Ok(task)
}

fn keep_coordinator(folder: &Path, task: Task) -> Result<Task, TaskError> {
    let _held = lock(folder).map_err(|error| not_kept(&error))?;
    match read(&file_of(folder, COORDINATOR)) {
        Err(TaskError::NoSuchTask) => {
            save(folder, &task).map_err(|error| not_kept(&error))?;
            Ok(task)
        }
        // It looks from where the project is now.
        Ok(known) if known.folder != task.folder => {
            let known = Task {
                folder: task.folder,
                revision: known.revision + 1,
                ..known
            };
            save(folder, &known).map_err(|error| not_kept(&error))?;
            Ok(known)
        }
        known => known,
    }
}

fn save(folder: &Path, task: &Task) -> io::Result<()> {
    write_whole(
        &file_of(folder, task.number),
        &serde_json::to_vec_pretty(task)?,
    )
}

/// Notes how far a task is. What is known of how it broke off is over.
fn is_at(task: &mut Task, stage: TaskStage) {
    task.stage = stage;
    task.ended_by = None;
    task.put_off = false;
    task.merge_refused = None;
}

fn make_change(folder: &Path, number: u32, change: Changed) -> Result<Task, TaskError> {
    let _held = lock(folder).map_err(|error| not_kept(&error))?;
    let was = read(&file_of(folder, number))?;
    let mut task = was.clone();
    match change {
        Changed::Nothing => {}
        Changed::Title(title) => task.title = title,
        Changed::Later(words) => task.later = words,
        Changed::Spent(more) => task.spent.add(&more),
        _ if task.stage.is_over() => return Err(TaskError::IsOver),
        // Its chat was opened again and still ends with that answer. What is
        // known of the work stays known.
        Changed::Stage(stage @ TaskStage::Answered { .. }) if task.stage == stage => {
            task.ends_as = None;
        }
        Changed::FoundAnswered(stage) => {
            task.went_on = false;
            is_at(&mut task, stage);
            task.ends_as = None;
        }
        Changed::CheckedSoFar(check) => task.check = Some(*check),
        Changed::Stage(stage) => {
            let still_works = task.stage == stage && stage == TaskStage::Working;
            task.went_on &= still_works;
            if matches!(stage, TaskStage::Answered { .. }) {
                // That was of what it had answered before.
                task.check = None;
            }
            is_at(&mut task, stage);
            task.ends_as = None;
        }
        Changed::BreaksOff(how) => {
            if matches!(task.stage, TaskStage::Working | TaskStage::BrokenOff) {
                is_at(&mut task, TaskStage::BrokenOff);
                task.ended_by = Some(how);
            }
        }
        Changed::GoesOn { by_itself } => {
            is_at(&mut task, TaskStage::Working);
            task.went_on = by_itself;
        }
        Changed::GoesBack(before) => {
            if task.stage == TaskStage::Working {
                is_at(&mut task, before.stage);
                task.ended_by = before.ended_by;
                task.went_on = before.went_on;
            }
        }
        Changed::Checked { check, said } => {
            if let Some(check) = check {
                if let Some(by_agent) = &check.by_agent {
                    task.spent_on_checks.add(&by_agent.spent);
                }
                task.check = Some(*check);
            }
            if let Some(said) = said {
                task.went_on = false;
                is_at(&mut task, TaskStage::Answered { said });
                task.ends_as = None;
            }
        }
        Changed::Fitted => {
            task.other_check = task.check.take();
            task.merge_refused = None;
        }
        Changed::Swapped => {
            std::mem::swap(&mut task.check, &mut task.other_check);
            task.merge_refused = None;
        }
        Changed::WorksWith(model) => task.worked_with = Some(model),
        Changed::PutOff => task.put_off = task.stage == TaskStage::BrokenOff,
        Changed::EndsAs(stage) => task.ends_as = stage,
        Changed::MergeRefused(why) => {
            task.ends_as = None;
            task.merge_refused = Some(why);
        }
        Changed::StageIfWorking(stage) => {
            if task.stage == TaskStage::Working {
                is_at(&mut task, stage);
            }
        }
        Changed::Budget(budget) => task.budget = budget,
        Changed::AnsweredBy(agent, provider) => {
            task.agent = agent;
            task.provider = provider;
        }
        Changed::Knows(knows) => task.knows = knows,
        Changed::OpensIn(visit) => task.opened_in = Some(visit),
        Changed::Worktree(worktree) => task.worktree = Some(worktree),
        Changed::Begins(conversation) => {
            task.conversation = Some(conversation);
            is_at(&mut task, TaskStage::Working);
        }
    }
    if task != was {
        task.revision = task.revision.saturating_add(1);
        save(folder, &task).map_err(|error| not_kept(&error))?;
    }
    Ok(task)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::projects::work::HandedOutBy;
    use crate::types::ProjectTaskId;

    pub(in super::super) fn a_task(words: &str) -> Task {
        Task {
            id: ProjectTaskId::new(),
            number: 0,
            title: super::super::task::title_of(words),
            words: words.to_string(),
            later: Vec::new(),
            agent: None,
            by: HandedOutBy::default(),
            knows: BTreeMap::new(),
            provider: "local".to_string(),
            writes: true,
            folder: PathBuf::from("/work/shop"),
            from_task: None,
            worktree: None,
            chat: "shop".to_string(),
            conversation: None,
            budget: None,
            spent: SpendCarried::new(),
            spent_on_checks: SpendCarried::new(),
            made_at: 0,
            stage: TaskStage::Waiting,
            check: None,
            other_check: None,
            merge_refused: None,
            opened_in: None,
            ends_as: None,
            ended_by: None,
            went_on: false,
            worked_with: None,
            put_off: false,
            revision: 0,
        }
    }

    #[test]
    fn only_what_changed_is_read_again() {
        let dir = tempfile::tempdir().expect("a folder");
        let folder = dir.path().join("shop");
        let first = seek(&folder, &Arc::default()).expect("there is nothing");
        assert!(first.seen.is_empty() && first.changed.is_empty());
        for words in ["milk", "tea"] {
            add(&folder, a_task(words)).expect("kept");
        }
        let numbers = |sought: &Sought| -> Vec<u32> {
            let changed = sought.changed.iter();
            changed.map(|task| task.number).collect()
        };
        let both = seek(&folder, &first.seen).expect("looked at");
        assert_eq!(numbers(&both), [1, 2]);
        let none = seek(&folder, &both.seen).expect("looked at");
        assert!(Arc::ptr_eq(&none.seen, &both.seen) && none.changed.is_empty());

        let title = Changed::Title("Green tea".to_string());
        make_change(&folder, 2, title).expect("changed");
        let one = seek(&folder, &none.seen).expect("looked at");
        assert_eq!(numbers(&one), [2]);
        assert_eq!(one.changed[0].title, "Green tea");
    }

    #[test]
    fn a_file_says_how_its_task_broke_off_and_went_on() {
        let dir = tempfile::tempdir().expect("a folder");
        let folder = dir.path().join("shop");
        let number = add(&folder, a_task("One")).expect("kept").number;
        let change = |what| make_change(&folder, number, what).expect("kept");
        let said = |task: &Task| (task.ended_by, task.went_on, task.put_off);

        // Nothing is asked about one that never broke off.
        assert!(!change(Changed::PutOff).put_off);
        change(Changed::Stage(TaskStage::Working));
        let broken = change(Changed::BreaksOff(EndedBy::Died));
        assert_eq!(broken.stage, TaskStage::BrokenOff);
        assert_eq!(said(&broken), (Some(EndedBy::Died), false, false));
        assert!(change(Changed::PutOff).put_off);

        // Its chat did not take it up, so it waits as before.
        let before = Broke::of(&change(Changed::Nothing));
        change(Changed::GoesOn { by_itself: true });
        let back = change(Changed::GoesBack(before.clone()));
        assert_eq!(back.stage, TaskStage::BrokenOff);
        assert_eq!(said(&back), (Some(EndedBy::Died), false, false));

        let goes_on = change(Changed::GoesOn { by_itself: true });
        assert_eq!(goes_on.stage, TaskStage::Working);
        assert_eq!(said(&goes_on), (None, true, false));
        // It counts until the task has ended, also when that is by dying.
        assert!(change(Changed::Stage(TaskStage::Working)).went_on);
        assert!(change(Changed::BreaksOff(EndedBy::Died)).went_on);
        assert!(!change(Changed::GoesOn { by_itself: false }).went_on);
        change(Changed::GoesOn { by_itself: true });
        let said_so = "Done.".to_string();
        let answered = change(Changed::Stage(TaskStage::Answered { said: said_so }));
        assert_eq!(said(&answered), (None, false, false));
        // It has gone further meanwhile.
        let stays = change(Changed::GoesBack(before));
        assert_eq!(stays.stage, answered.stage);
    }

    #[test]
    fn what_is_known_of_an_answer_stays_when_its_chat_is_opened_again() {
        let dir = tempfile::tempdir().expect("a folder");
        let folder = dir.path().join("shop");
        let number = add(&folder, a_task("One")).expect("kept").number;
        let change = |what| make_change(&folder, number, what).expect("kept");
        let answered = || TaskStage::Answered {
            said: "Done.".to_string(),
        };
        change(Changed::Stage(answered()));
        let refused = change(Changed::MergeRefused("It clashes.".to_string()));
        assert!(refused.merge_refused.is_some());

        let again = change(Changed::Stage(answered()));
        assert_eq!(again.merge_refused, refused.merge_refused);
        // The same words after more work are another answer.
        change(Changed::Stage(TaskStage::Working));
        let later = change(Changed::Stage(answered()));
        assert_eq!(later.merge_refused, None);
    }

    #[test]
    fn what_another_program_changed_meanwhile_stays() {
        let dir = tempfile::tempdir().expect("a folder");
        let folder = dir.path().join("shop");
        assert_eq!(read_all(&folder), Ok(TaskList::default()));
        let one = add(&folder, a_task("One")).expect("kept");
        let two = add(&folder, a_task("Two")).expect("kept");
        assert_eq!((one.number, two.number), (1, 2));
        assert!(two.chat.starts_with("shop-2-"), "{}", two.chat);

        // One program names it, and another says how far it is.
        make_change(&folder, 1, Changed::Title("Renamed".to_string())).expect("kept");
        let working = make_change(&folder, 1, Changed::Stage(TaskStage::Working));
        let working = working.expect("kept");
        assert_eq!(working.title, "Renamed");
        assert_eq!(working.revision, 2);

        // What the person decided is not taken back by an agent's end.
        make_change(&folder, 1, Changed::Stage(TaskStage::ThrownAway)).expect("kept");
        let late = make_change(&folder, 1, Changed::StageIfWorking(TaskStage::Stopped));
        assert_eq!(late, Err(TaskError::IsOver));
        let list = read_all(&folder).expect("read");
        assert_eq!(list.tasks[0].stage, TaskStage::ThrownAway);
        assert_eq!(list.tasks[1], two);
    }

    #[test]
    fn what_is_still_to_be_decided_is_counted() {
        let dir = tempfile::tempdir().expect("a folder");
        let folder = dir.path().join("shop");
        let ask = || unless_unfinished(&folder, || "done").expect("read");
        assert_eq!(ask(), Ok("done"));
        assert!(!folder.exists(), "nothing is made for it");
        assert!(!has_tasks(&folder).expect("read"));

        let has_worktree = |number| {
            let worktree = Changed::Worktree(WorktreeId::new());
            make_change(&folder, number, worktree).expect("kept");
        };
        let is_now = |number, stage| {
            make_change(&folder, number, Changed::Stage(stage)).expect("kept");
        };
        for number in 1..=5 {
            add(&folder, a_task("One")).expect("kept");
            has_worktree(number);
        }
        // It only looked, and has nothing to decide about.
        add(&folder, a_task("Six")).expect("kept");
        for number in [3, 6] {
            let said = "Yes.".to_string();
            is_now(number, TaskStage::Answered { said });
        }
        is_now(2, TaskStage::Working);
        is_now(4, TaskStage::Stopped);
        is_now(5, TaskStage::ThrownAway);
        std::fs::write(file_of(&folder, 7), "{}").expect("written");
        let unfinished = UnfinishedTasks {
            at_work: 2,
            undecided: 2,
            unreadable: 1,
        };
        assert_eq!(ask(), Err(unfinished));

        for number in 1..=4 {
            is_now(number, TaskStage::ThrownAway);
        }
        std::fs::remove_file(file_of(&folder, 7)).expect("gone");
        assert_eq!(ask(), Ok("done"));
        assert!(has_tasks(&folder).expect("read"));
    }

    #[test]
    fn the_file_of_a_newer_version_is_left_as_it_is() {
        let dir = tempfile::tempdir().expect("a folder");
        let task = add(dir.path(), a_task("One")).expect("kept");
        let path = file_of(dir.path(), 1);
        let text = std::fs::read_to_string(&path).expect("read");
        for newer in [
            text.replacen('{', "{\n  \"cap\": 5,", 1),
            text.replace("\"waiting\"", "\"dreaming\""),
        ] {
            assert_ne!(newer, text);
            std::fs::write(&path, &newer).expect("written");
            let list = read_all(dir.path()).expect("read");
            assert_eq!(list.tasks, []);
            assert_eq!(list.unreadable[0].number, 1);
            let not = make_change(dir.path(), 1, Changed::Stage(TaskStage::Stopped));
            assert!(matches!(not, Err(TaskError::NotReadable { .. })), "{not:?}");
            assert_eq!(std::fs::read_to_string(&path).expect("read"), newer);
        }
        // Its number is not given to another.
        assert_eq!(add(dir.path(), task).expect("kept").number, 2);
    }
}
