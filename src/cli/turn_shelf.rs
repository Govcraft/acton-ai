//! Keeps the records of chat turns within a size.
//!
//! A chat writes a record of every turn, and a record holds every tool
//! result of its turn in full, so the folder of records only grows. The
//! shelf is the actor that removes the oldest of them once together they
//! take more than the limit. It is the one thing in a chat that removes a
//! record, as a run's keeper is the one thing that writes it.
//!
//! What it never removes is a record of its own chat's conversation: the
//! chat's `/receipt` and the setup of its last turn are read from those.
//! So one very long conversation can pass the limit on its own, and is
//! tidied when another conversation is open.
//!
//! Nor does it remove a record of a chat that is open in another process.
//! A chat holds a lock on a file in its conversation's folder, the
//! [mark](OpenMark), for as long as it is open, and a pass leaves alone
//! every folder whose mark is held. The operating system lets the lock go
//! when the chat ends, however it ends, so a chat that was killed spares
//! nothing afterwards.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::Duration;

use acton_reactive::prelude::*;

/// What the records of every chat's turns may take together, in MiB, when
/// the config does not say.
pub(crate) const DEFAULT_LIMIT_MB: u64 = crate::config::list::DEFAULT_RECORDS_LIMIT_MB;

const MIB: u64 = 1024 * 1024;

/// How long a chat waits to hear what a pass removed. The pass goes on
/// without it.
const LONGEST_WAIT: Duration = Duration::from_secs(5);

/// The file in a conversation's folder that a chat holds a lock on while
/// it is open.
const MARK: &str = "open.lock";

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
fn leave(folder: &Path, mark: &OpenMark) {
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

/// Whether a chat in another process has `folder` open: its mark is
/// there and the lock on it is held.
fn open_elsewhere(folder: &Path) -> bool {
    File::options()
        .write(true)
        .open(folder.join(MARK))
        .is_ok_and(|mark| matches!(mark.try_lock(), Err(TryLockError::WouldBlock)))
}

/// Removes a conversation's folder once no record is left in it. A mark
/// nobody holds goes with it, removed while this pass holds it, so that a
/// chat opening the conversation at that instant takes a new one.
fn forget(folder: &Path) {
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
fn sweep(root: &Path, open: &Path, limit: u64) -> Tidied {
    let mut tidied = Tidied::default();
    let kept = records_under(root);
    // This chat's conversation, and every one a chat elsewhere has open.
    let mut spared = vec![open.to_path_buf()];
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
pub(crate) struct Tidy;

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

impl Tidied {
    /// What a person is told, when anything was removed.
    pub(crate) fn said(&self, limit_mb: u64) -> Option<String> {
        let records = match self.removed {
            0 => return None,
            1 => "1 older turn record".to_string(),
            n => format!("{n} older turn records"),
        };
        Some(format!(
            "Removed {records}, {}, to keep the records under {limit_mb} MB (record_chat_max_mb).",
            megabytes(self.bytes),
        ))
    }
}

/// A size as a person reads it: `48 MB`, or `0.2 MB` for less than one.
fn megabytes(bytes: u64) -> String {
    if bytes >= MIB {
        format!("{} MB", (bytes + MIB / 2) / MIB)
    } else {
        // Tenths, and never nothing for something.
        let tenths = (bytes.saturating_mul(10) + MIB / 2) / MIB;
        format!("0.{} MB", tenths.clamp(1, 9))
    }
}

/// A pass ended.
#[acton_message]
struct Swept {
    tidied: Tidied,
}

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
    /// The open conversation's folder.
    open: PathBuf,
    /// What tells other chats' shelves that it is open. Held for as long
    /// as this actor is, which is as long as the chat.
    mark: Option<OpenMark>,
    limit: u64,
    /// Whether a pass is running.
    sweeping: bool,
    /// Who the running pass answers.
    asked: Vec<OutboundEnvelope>,
    /// Who the next pass answers.
    waiting: Vec<OutboundEnvelope>,
}

/// Starts the shelf for a chat. `open` is the folder of the conversation
/// the chat is on, under `root`. `limit_mb` is not 0.
pub(crate) async fn shelf(
    runtime: &mut ActorRuntime,
    root: PathBuf,
    open: PathBuf,
    limit_mb: u64,
) -> ActorHandle {
    let mut shelf = runtime.new_actor::<Shelf>();
    shelf.model.root = root;
    // Taken here and not in a handler: it is the chat's from its first
    // moment, before any record of it could be in another pass's way.
    shelf.model.mark = OpenMark::take(&open);
    shelf.model.open = open;
    shelf.model.limit = limit_mb.saturating_mul(MIB);

    shelf.mutate_on_sync::<Tidy>(|actor, ctx| {
        let who = ctx.reply_envelope();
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

    // A chat that ends without a turn has a folder with only its mark in
    // it, which no pass would ever see, because it holds no record.
    shelf.after_stop(|actor| {
        if let Some(mark) = &actor.model.mark {
            leave(&actor.model.open, mark);
        }
        Reply::ready()
    });

    shelf.start().await
}

/// Starts a pass, on a thread that may block. It reports back with a
/// [`Swept`].
fn sweep_next(actor: &mut ManagedActor<Started, Shelf>) {
    actor.model.sweeping = true;
    let (root, open, limit) = (
        actor.model.root.clone(),
        actor.model.open.clone(),
        actor.model.limit,
    );
    let shelf = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let tidied = tokio::task::spawn_blocking(move || sweep(&root, &open, limit))
            .await
            .unwrap_or_default();
        shelf.send(Swept { tidied }).await;
    });
}

/// Has the shelf make room, and returns what it removed. Nothing when the
/// shelf does not answer in time: the pass still runs.
pub(crate) async fn tidy(shelf: &ActorHandle) -> Tidied {
    shelf
        .ask_with_timeout(Tidy, LONGEST_WAIT)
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

    #[test]
    fn what_was_removed_is_said_in_megabytes() {
        let none = Tidied::default();
        assert_eq!(none.said(1024), None);
        let one = Tidied {
            removed: 1,
            bytes: 200 * 1024,
        };
        assert_eq!(
            one.said(1024).as_deref(),
            Some("Removed 1 older turn record, 0.2 MB, to keep the records under 1024 MB (record_chat_max_mb).")
        );
        let many = Tidied {
            removed: 12,
            bytes: 48 * MIB + 10,
        };
        assert_eq!(
            many.said(64).as_deref(),
            Some("Removed 12 older turn records, 48 MB, to keep the records under 64 MB (record_chat_max_mb).")
        );
        assert_eq!(megabytes(1), "0.1 MB");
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
        let tidied = sweep(root, &own, 1_300);
        assert_eq!(tidied.removed, 1);
        assert!(elsewhere.join("turn_01.json").exists());
        assert!(!root.join("conv_b").exists());

        // Once that chat has ended, however it ended, its records are
        // like any other's, and a folder left with only a mark goes.
        drop(held);
        let tidied = sweep(root, &own, 700);
        assert_eq!(tidied.removed, 1);
        assert!(!elsewhere.exists(), "the folder and its mark are gone");
        assert!(own.join("turn_03.json").exists());
    }

    #[tokio::test]
    async fn a_chat_closed_without_a_turn_leaves_no_folder() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path().to_path_buf();
        let quiet = root.join("conv_a");
        let busy = write(&root, "conv_b", "turn_01", 10)
            .parent()
            .map(Path::to_path_buf);
        let busy = busy.expect("a folder");

        let mut runtime = acton_reactive::prelude::ActonApp::launch_async().await;
        let first = shelf(&mut runtime, root.clone(), quiet.clone(), 1).await;
        let second = shelf(&mut runtime, root, busy.clone(), 1).await;
        assert!(quiet.join(MARK).exists());

        let _ = first.stop().await;
        let _ = second.stop().await;
        assert!(!quiet.exists(), "nothing is left of a chat without a turn");
        // A conversation with a record keeps its folder and its mark's
        // file, which nobody holds now.
        assert!(busy.join("turn_01.json").exists());
        assert!(!open_elsewhere(&busy));
        let _ = runtime.shutdown_all().await;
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
        let shelf = shelf(&mut runtime, root.clone(), root.join("conv_open"), 1).await;

        // 2 MiB of records against 1 MiB: the two oldest go.
        let tidied = tidy(&shelf).await;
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
        assert_eq!(tidy(&shelf).await, Tidied::default());

        // The open conversation grows past the limit on its own. The other
        // conversation's record goes, with its folder, and ours stay.
        let newer = write(&root, "conv_open", "turn_05", 2 * half);
        assert_eq!(tidy(&shelf).await.removed, 1);
        assert!(!other.exists() && !root.join("conv_other").exists());
        assert!(ours.exists() && newer.exists());
        assert_eq!(tidy(&shelf).await, Tidied::default());

        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn everyone_who_asks_at_once_is_answered() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path().join("turns");
        write(&root, "conv_old", "turn_01", 2 * 1024 * 1024);
        write(&root, "conv_open", "turn_02", 16);

        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let shelf = shelf(&mut runtime, root.clone(), root.join("conv_open"), 1).await;
        let (first, second, third) = tokio::join!(tidy(&shelf), tidy(&shelf), tidy(&shelf));
        // One pass removed it, and nobody is told of a record twice.
        let removed = first.removed + second.removed + third.removed;
        assert_eq!(removed, 1);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
