//! Keeps the records of chat turns within a size.
//!
//! A chat writes a record of every turn, and a record holds every tool
//! result of its turn in full, so the folder of records only grows. The
//! shelf is the actor that removes the oldest of them once together they
//! take more than the limit. It is the one thing in a program that removes a
//! record, as a run's keeper is the one thing that writes it.
//!
//! What it never removes is a record of a conversation that is open, here
//! or in another process: receipts and the setup of the last turn are read
//! from those. So one very long conversation can pass the limit on its own,
//! and is tidied once it is no longer open.
//!
//! Whoever has a conversation open holds a lock on a file in its folder,
//! the [mark](OpenMark), and a pass leaves alone every folder whose mark is
//! held. The operating system lets the lock go when the process ends,
//! however it ends, so a chat that was killed spares nothing afterwards.
//! Some file systems lock nothing, so whoever asks for a pass also names
//! the folders it has open.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::*;

const MIB: u64 = 1024 * 1024;

/// How long a chat waits to hear what a pass removed. The pass goes on
/// without it.
const LONGEST_WAIT: Duration = Duration::from_secs(5);

/// The file in a conversation's folder that a chat holds a lock on while
/// it is open.
pub(crate) const MARK: &str = "open.lock";

/// How often a chat tries to take its mark, and how long it waits between
/// tries. A pass holds a mark for an instant when it clears out a folder.
const MARK_TRIES: usize = 5;
const MARK_WAIT: Duration = Duration::from_millis(20);

/// A conversation's folder held open by this process. Dropping it lets
/// the folder's records be removed like any other's.
#[derive(Debug)]
pub(crate) struct OpenMark {
    /// Held for its lock, never read or written.
    _file: File,
}

impl OpenMark {
    /// Marks `folder` as open in this process. `None` when the mark could
    /// not be taken: the folder cannot be written, the file system does
    /// not lock files, or another process holds it, in which case the
    /// folder is spared for that process's sake.
    pub(crate) fn take(folder: &Path) -> Option<Self> {
        let path = folder.join(MARK);
        // The folder is made on every try: a chat that is closing may
        // remove it, with its own mark, while this one waits.
        let open = || {
            crate::owner_only::create_dir_all(folder)?;
            crate::owner_only::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
        };
        for _ in 0..MARK_TRIES {
            let file = open().ok()?;
            match file.try_lock() {
                Ok(()) => {
                    // A pass may have removed the file between the open
                    // and the lock. Then the lock is on a file nobody can
                    // find. The file at the path now is the one to hold:
                    // if it is this one, a second lock on it is refused.
                    return match open().ok().map(|again| (again.try_lock(), again)) {
                        Some((Ok(()), again)) => Some(Self { _file: again }),
                        _ => Some(Self { _file: file }),
                    };
                }
                Err(TryLockError::WouldBlock) => std::thread::sleep(MARK_WAIT),
                Err(TryLockError::Error(_)) => return None,
            }
        }
        None
    }
}

/// Removes `folder` when the chat that held `mark` on it wrote no record
/// there, so that a chat opened and closed without a turn leaves nothing.
/// The mark goes while it is still held: nobody else can have taken it.
pub(crate) fn leave(folder: &Path, mark: &OpenMark) {
    let _held = mark;
    let only_the_mark = std::fs::read_dir(folder).is_ok_and(|entries| {
        entries
            .flatten()
            .all(|entry| entry.file_name().to_str() == Some(MARK))
    });
    if only_the_mark {
        let _ = std::fs::remove_file(folder.join(MARK));
        // Fails, as it should, when a record arrived meanwhile.
        let _ = std::fs::remove_dir(folder);
    }
}

/// Removes every record in a conversation's `folder`, and the folder with
/// them, because the conversation is gone. Returns how many there were.
///
/// `held` is this process's own mark on it, when it has one. Without one
/// the folder is marked first, so that nothing opens the conversation
/// meanwhile, and nothing goes when another process has it open. A file
/// that is not a record stays, and so does a folder that holds one.
pub(crate) fn remove(folder: &Path, held: Option<&OpenMark>) -> std::io::Result<usize> {
    match std::fs::symlink_metadata(folder) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
        // What a link leads to is not this program's to remove.
        Ok(about) if !about.is_dir() => {
            return Err(std::io::Error::other("it is not a folder"));
        }
        Ok(_) => {}
    }
    let taken = if held.is_none() {
        OpenMark::take(folder)
    } else {
        None
    };
    if held.is_none() && taken.is_none() && open_elsewhere(folder) {
        return Err(std::io::Error::other(
            "the conversation is open in another program",
        ));
    }
    let mut removed = 0;
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // A record that was being written when its program was killed has
        // the name of its turn too.
        if name.starts_with("turn_") && entry.file_type()?.is_file() {
            std::fs::remove_file(entry.path())?;
            removed += usize::from(is_a_record(&name));
        }
    }
    if let Some(mark) = held.or(taken.as_ref()) {
        leave(folder, mark);
    } else {
        forget(folder);
    }
    Ok(removed)
}

/// Takes `mark` off `folder`, and removes the folder when nothing else is
/// in it.
pub(crate) fn unmark(folder: &Path, mark: OpenMark) {
    // While it is still held: nobody else can have taken it.
    let _ = std::fs::remove_file(folder.join(MARK));
    drop(mark);
    let _ = std::fs::remove_dir(folder);
}

/// The turns with a record in a conversation's `folder`, by the names of
/// their files.
pub(crate) fn turns_in(folder: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| is_a_record(name))
        .filter_map(|name| Some(name.strip_suffix(".json")?.to_string()))
        .collect()
}

/// Whether somebody has `folder` open, in this process or another: its mark
/// is there and the lock on it is held.
pub(crate) fn open_elsewhere(folder: &Path) -> bool {
    File::options()
        .write(true)
        .open(folder.join(MARK))
        .is_ok_and(|mark| matches!(mark.try_lock(), Err(TryLockError::WouldBlock)))
}

/// Removes a conversation's folder once no record is left in it. A mark
/// nobody holds goes with it, removed while this pass holds it, so that a
/// chat opening the conversation at that instant takes a new one.
pub(crate) fn forget(folder: &Path) {
    let only_the_mark = std::fs::read_dir(folder).is_ok_and(|entries| {
        entries
            .flatten()
            .all(|entry| entry.file_name().to_str() == Some(MARK))
    });
    if only_the_mark {
        let path = folder.join(MARK);
        if let Ok(mark) = File::options().write(true).open(&path) {
            if mark.try_lock().is_err() {
                return;
            }
            let _ = std::fs::remove_file(&path);
        }
    }
    // Fails, as it should, while the folder holds anything.
    let _ = std::fs::remove_dir(folder);
}

/// One record on the shelf.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Kept {
    path: PathBuf,
    bytes: u64,
}

/// The records to remove so that the rest fit in `limit` bytes: the oldest
/// first, and none from `open`, the folders of the conversations that are
/// open, in this chat or another.
///
/// A record is named by its turn's id, and an id sorts by when the turn
/// began, so the order of the names is the order the turns ran in,
/// whichever conversations they belong to.
fn to_remove(mut kept: Vec<Kept>, open: &[PathBuf], limit: u64) -> Vec<Kept> {
    let mut total: u64 = kept.iter().map(|record| record.bytes).sum();
    kept.retain(|record| {
        !record
            .path
            .parent()
            .is_some_and(|folder| open.iter().any(|open| open == folder))
    });
    kept.sort_by(|a, b| a.path.file_name().cmp(&b.path.file_name()));
    let mut going = Vec::new();
    for record in kept {
        if total <= limit {
            break;
        }
        total = total.saturating_sub(record.bytes);
        going.push(record);
    }
    going
}

/// Whether a file in a conversation's folder is a turn's record.
fn is_a_record(name: &str) -> bool {
    name.starts_with("turn_") && name.ends_with(".json")
}

/// Every turn's record under `root`, which holds a folder per conversation.
///
/// Only real folders and real files are looked at. A link is not followed,
/// so nothing outside `root` is ever counted or removed.
fn records_under(root: &Path) -> Vec<Kept> {
    let mut kept = Vec::new();
    let Ok(conversations) = std::fs::read_dir(root) else {
        return kept;
    };
    for conversation in conversations.flatten() {
        if !conversation.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let Ok(turns) = std::fs::read_dir(conversation.path()) else {
            continue;
        };
        for turn in turns.flatten() {
            let is_file = turn.file_type().is_ok_and(|kind| kind.is_file());
            let named = turn.file_name().to_str().is_some_and(is_a_record);
            if let (true, true, Ok(about)) = (is_file, named, turn.metadata()) {
                kept.push(Kept {
                    path: turn.path(),
                    bytes: about.len(),
                });
            }
        }
    }
    kept
}

/// One pass over the shelf: removes what is over the limit and says what
/// went.
pub(crate) fn sweep(root: &Path, open: &[PathBuf], limit: u64) -> Tidied {
    let mut tidied = Tidied::default();
    let kept = records_under(root);
    // What the caller has open, and every conversation with a held mark.
    let mut spared = open.to_vec();
    for folder in kept.iter().filter_map(|record| record.path.parent()) {
        if !spared.iter().any(|known| known == folder) && open_elsewhere(folder) {
            spared.push(folder.to_path_buf());
        }
    }
    for record in to_remove(kept, &spared, limit) {
        // Another chat may have removed it first. Then it is not counted.
        if std::fs::remove_file(&record.path).is_ok() {
            tidied.removed += 1;
            tidied.bytes += record.bytes;
            // A conversation with no record left needs no folder.
            if let Some(folder) = record.path.parent() {
                forget(folder);
            }
        }
    }
    tidied
}

/// Asks the shelf to make room. Answered with what was removed.
#[acton_message]
pub(crate) struct Tidy {
    /// Folders nothing is removed from, whether or not they are marked.
    pub(crate) spare: Vec<PathBuf>,
}

impl Request for Tidy {
    type Response = Tidied;
}

/// What a pass removed.
#[acton_message]
#[derive(Default, PartialEq, Eq)]
pub(crate) struct Tidied {
    /// How many records.
    pub(crate) removed: usize,
    /// How many bytes they took.
    pub(crate) bytes: u64,
}

/// A pass ended.
#[acton_message]
struct Swept {
    tidied: Tidied,
}

/// One pass under a root: removes the oldest until the rest fit in this
/// many bytes, sparing what is in these folders, and says what went.
pub(crate) type Sweep = fn(&Path, &[PathBuf], u64) -> Tidied;

/// The actor that removes old records.
///
/// One pass runs at a time, off the mailbox. Whoever asks while a pass is
/// running is answered by the next one, which starts when that one ends:
/// the record they asked about may not have been counted by the pass in
/// progress.
#[acton_actor]
struct Shelf {
    /// The folder that holds a folder of records per conversation.
    root: PathBuf,
    /// How a pass is made. Set before the actor starts.
    sweep: Option<Sweep>,
    limit: u64,
    /// The folders the next pass removes nothing from.
    spare: Vec<PathBuf>,
    /// Whether a pass is running.
    sweeping: bool,
    /// Who the running pass answers.
    asked: Vec<OutboundEnvelope>,
    /// Who the next pass answers.
    waiting: Vec<OutboundEnvelope>,
}

/// Starts the shelf for what is kept under `root`, which `sweep` knows how
/// to go through. `limit_mb` is not 0.
pub(crate) async fn shelf(
    runtime: &mut ActorRuntime,
    root: PathBuf,
    limit_mb: u64,
    sweep: Sweep,
) -> ActorHandle {
    let mut shelf = runtime.new_actor::<Shelf>();
    shelf.model.root = root;
    shelf.model.sweep = Some(sweep);
    shelf.model.limit = limit_mb.saturating_mul(MIB);

    shelf.mutate_on_sync::<Tidy>(|actor, ctx| {
        let who = ctx.reply_envelope();
        actor.model.spare.extend_from_slice(&ctx.message().spare);
        if actor.model.sweeping {
            actor.model.waiting.push(who);
        } else {
            actor.model.asked.push(who);
            sweep_next(actor);
        }
    });
    shelf.mutate_on::<Swept>(|actor, ctx| {
        let tidied = ctx.message().tidied.clone();
        actor.model.sweeping = false;
        let answered = std::mem::take(&mut actor.model.asked);
        if !actor.model.waiting.is_empty() {
            actor.model.asked = std::mem::take(&mut actor.model.waiting);
            sweep_next(actor);
        }
        Reply::pending(async move {
            for who in answered {
                who.send(tidied.clone()).await;
            }
        })
    });

    shelf.start().await
}

/// Starts a pass, on a thread that may block. It reports back with a
/// [`Swept`].
fn sweep_next(actor: &mut ManagedActor<Started, Shelf>) {
    let Some(sweep) = actor.model.sweep else {
        return;
    };
    actor.model.sweeping = true;
    let spare = std::mem::take(&mut actor.model.spare);
    let (root, limit) = (actor.model.root.clone(), actor.model.limit);
    let shelf = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let tidied = tokio::task::spawn_blocking(move || sweep(&root, &spare, limit))
            .await
            .unwrap_or_default();
        shelf.send(Swept { tidied }).await;
    });
}

/// Has the shelf make room, and returns what it removed. Nothing when the
/// shelf does not answer in time: the pass still runs.
pub(crate) async fn tidy(shelf: &ActorHandle, spare: Vec<PathBuf>) -> Tidied {
    shelf
        .ask_with_timeout(Tidy { spare }, LONGEST_WAIT)
        .await
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ActorHost;

    fn kept(conversation: &str, turn: &str, bytes: u64) -> Kept {
        Kept {
            path: Path::new("turns")
                .join(conversation)
                .join(format!("{turn}.json")),
            bytes,
        }
    }

    fn names(records: &[Kept]) -> Vec<String> {
        records
            .iter()
            .filter_map(|record| record.path.file_stem()?.to_str().map(str::to_string))
            .collect()
    }

    #[test]
    fn nothing_goes_while_the_records_fit() {
        let records = vec![
            kept("conv_a", "turn_01", 400),
            kept("conv_b", "turn_02", 600),
        ];
        assert!(to_remove(records, &[PathBuf::from("turns/conv_b")], 1_000).is_empty());
    }

    #[test]
    fn the_oldest_go_first_whichever_conversation_they_are_in() {
        let records = vec![
            kept("conv_b", "turn_03", 300),
            kept("conv_a", "turn_01", 300),
            kept("conv_c", "turn_05", 300),
            kept("conv_a", "turn_04", 300),
            kept("conv_b", "turn_02", 300),
        ];
        let open = Path::new("turns").join("conv_c");
        // 1,500 bytes against 700: three must go to get under.
        assert_eq!(
            names(&to_remove(records, std::slice::from_ref(&open), 700)),
            ["turn_01", "turn_02", "turn_03"]
        );
    }

    #[test]
    fn a_record_of_the_open_conversation_never_goes() {
        let records = vec![
            kept("conv_open", "turn_01", 900),
            kept("conv_old", "turn_02", 100),
            kept("conv_open", "turn_03", 900),
        ];
        let open = Path::new("turns").join("conv_open");
        // Over the limit even with the other conversation gone: its record
        // goes, and the open conversation keeps all of its own.
        assert_eq!(
            names(&to_remove(records, std::slice::from_ref(&open), 500)),
            ["turn_02"]
        );
    }

    #[test]
    fn only_a_turns_record_counts_as_one() {
        assert!(is_a_record("turn_01maqgm5z0e9nv59tdwh9edd1r.json"));
        assert!(!is_a_record("notes.json"));
        assert!(!is_a_record("turn_01maqgm5z0e9nv59tdwh9edd1r.json.tmp"));
    }

    /// Writes a record of `bytes` bytes and returns where.
    fn write(root: &Path, conversation: &str, turn: &str, bytes: usize) -> PathBuf {
        let folder = root.join(conversation);
        std::fs::create_dir_all(&folder).expect("a folder");
        let path = folder.join(format!("{turn}.json"));
        std::fs::write(&path, vec![b'x'; bytes]).expect("a record");
        path
    }

    #[test]
    fn a_chat_open_in_another_process_keeps_its_records() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path();
        let elsewhere = write(root, "conv_a", "turn_01", 600)
            .parent()
            .map(Path::to_path_buf);
        let elsewhere = elsewhere.expect("a folder");
        write(root, "conv_b", "turn_02", 600);
        let own = write(root, "conv_c", "turn_03", 600)
            .parent()
            .map(Path::to_path_buf);
        let own = own.expect("a folder");

        // The other chat holds its mark. Its record is the oldest, and
        // stays: the next oldest goes in its place.
        let held = OpenMark::take(&elsewhere).expect("the mark is taken");
        let tidied = sweep(root, std::slice::from_ref(&own), 1_300);
        assert_eq!(tidied.removed, 1);
        assert!(elsewhere.join("turn_01.json").exists());
        assert!(!root.join("conv_b").exists());

        // Once that chat has ended, however it ended, its records are
        // like any other's, and a folder left with only a mark goes.
        drop(held);
        let tidied = sweep(root, std::slice::from_ref(&own), 700);
        assert_eq!(tidied.removed, 1);
        assert!(!elsewhere.exists(), "the folder and its mark are gone");
        assert!(own.join("turn_03.json").exists());
    }

    #[test]
    fn leaving_a_conversation_without_a_turn_leaves_no_folder() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let quiet = dir.path().join("conv_a");
        let mark = OpenMark::take(&quiet).expect("the mark is taken");
        leave(&quiet, &mark);
        assert!(!quiet.exists(), "nothing is left of a chat without a turn");

        // A conversation with a record keeps its folder and its mark's
        // file, which nobody holds afterwards.
        let record = write(dir.path(), "conv_b", "turn_01", 10);
        let busy = dir.path().join("conv_b");
        let mark = OpenMark::take(&busy).expect("the mark is taken");
        leave(&busy, &mark);
        drop(mark);
        assert!(record.exists());
        assert!(!open_elsewhere(&busy));
    }

    #[test]
    fn removing_a_conversations_records_leaves_what_is_not_one() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let gone = dir.path().join("conv_a");
        write(dir.path(), "conv_a", "turn_01", 10);
        write(dir.path(), "conv_a", "turn_02", 10);
        std::fs::write(gone.join("turn_03.json.partial"), "{").expect("a file");
        let other = write(dir.path(), "conv_b", "turn_04", 10);
        let notes = dir.path().join("conv_b").join("notes.txt");
        std::fs::write(&notes, "mine").expect("a file");

        assert_eq!(remove(&gone, None).expect("removed"), 2);
        assert!(!gone.exists());
        // Nothing is there any more, which is what was wanted.
        assert_eq!(remove(&gone, None).expect("removed"), 0);
        assert!(!gone.exists(), "nor is a folder made for the mark");

        // One that another program has open keeps everything.
        let folder = dir.path().join("conv_b");
        let held = OpenMark::take(&folder).expect("the mark is taken");
        assert!(remove(&folder, None).is_err());
        assert!(other.exists());
        // Its own program removes the records and leaves the person's file.
        assert_eq!(remove(&folder, Some(&held)).expect("removed"), 1);
        assert!(!other.exists() && notes.exists());
    }

    #[test]
    fn a_mark_is_held_once_and_is_no_record() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = dir.path().join("conv_a");

        let held = OpenMark::take(&folder).expect("the folder is made and marked");
        assert!(open_elsewhere(&folder));
        // Nobody else gets it while it is held.
        assert!(OpenMark::take(&folder).is_none());
        assert!(records_under(dir.path()).is_empty());
        assert!(!is_a_record(MARK));

        drop(held);
        assert!(!open_elsewhere(&folder));
        // A folder that was never marked is not open anywhere.
        assert!(!open_elsewhere(&dir.path().join("conv_b")));
    }

    #[tokio::test]
    async fn the_shelf_removes_the_oldest_records_and_says_what_went() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path().join("turns");
        let half = 512 * 1024;
        let oldest = write(&root, "conv_old", "turn_01", half);
        let older = write(&root, "conv_old", "turn_02", half);
        let other = write(&root, "conv_other", "turn_03", half);
        let ours = write(&root, "conv_open", "turn_04", half);
        // Not a record, so not the shelf's to count or remove.
        let notes = root.join("conv_old").join("notes.txt");
        std::fs::write(&notes, "mine").expect("a file");

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let shelf = shelf(&mut runtime, root.clone(), 1, sweep).await;
        let tidy = || tidy(&shelf, vec![root.join("conv_open")]);

        // 2 MiB of records against 1 MiB: the two oldest go.
        let tidied = tidy().await;
        assert_eq!(
            tidied,
            Tidied {
                removed: 2,
                bytes: 1024 * 1024
            }
        );
        assert!(!oldest.exists() && !older.exists());
        assert!(other.exists() && ours.exists());
        // The folder still holds a file of the person's, so it stays.
        assert!(notes.exists());

        // Nothing is over the limit now.
        assert_eq!(tidy().await, Tidied::default());

        // The open conversation grows past the limit on its own. The other
        // conversation's record goes, with its folder, and ours stay.
        let newer = write(&root, "conv_open", "turn_05", 2 * half);
        assert_eq!(tidy().await.removed, 1);
        assert!(!other.exists() && !root.join("conv_other").exists());
        assert!(ours.exists() && newer.exists());
        assert_eq!(tidy().await, Tidied::default());

        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn everyone_who_asks_at_once_is_answered() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path().join("turns");
        write(&root, "conv_old", "turn_01", 2 * 1024 * 1024);
        write(&root, "conv_open", "turn_02", 16);

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let shelf = shelf(&mut runtime, root.clone(), 1, sweep).await;
        let tidy = || tidy(&shelf, vec![root.join("conv_open")]);
        let (first, second, third) = tokio::join!(tidy(), tidy(), tidy());
        // One pass removed it, and nobody is told of a record twice.
        let removed = first.removed + second.removed + third.removed;
        assert_eq!(removed, 1);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
