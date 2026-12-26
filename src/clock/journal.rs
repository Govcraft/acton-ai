//! The event journal: one timeline, written once, read back in order.
//!
//! One JSON object per line:
//!
//! ```text
//! {"seq":1,"at":"2026-09-23T03:00:00.000000Z","kind":"tick","origin":"socket"}
//! {"seq":2,"at":"2026-09-23T03:30:00.000000Z","kind":"tick","origin":"socket"}
//! ```
//!
//! Ticks are the only kind of entry today. The `kind` tag is there because
//! they will not stay the only kind: replaying a process deterministically
//! means recording every input it could not have computed for itself — model
//! completions, tool results — on this same timeline, in this same order.
//!
//! # Invariants
//!
//! A journal that [`read_journal`] accepts has sequence numbers starting at 1
//! with no gaps, and timestamps that never decrease. Both are checked on read
//! rather than trusted, because a replay that silently skipped an entry or
//! reordered two would diverge from the run it claims to reproduce, and
//! nothing downstream could tell.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::clock::{ClockError, EventTime};

/// Permission bits for a newly created journal: owner read/write only.
///
/// The journal says when the process woke and why, which is an operator's
/// business and nobody else's.
pub const JOURNAL_MODE: u32 = 0o600;

/// Who asked for a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TickOrigin {
    /// A client on the introspection socket — normally `acton-ai tick`,
    /// fired by a systemd timer.
    Socket,
    /// Code in this process, through
    /// [`ActonAI::tick`](crate::facade::ActonAI::tick).
    InProcess,
}

impl TickOrigin {
    /// The name the journal and the wire use.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Socket => "socket",
            Self::InProcess => "in_process",
        }
    }
}

/// What happened at one point on the timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum JournalEvent {
    /// Time advanced, and anything that runs on rhythm should look again.
    Tick {
        /// Who asked for it.
        origin: TickOrigin,
    },
}

/// One line of the journal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntry {
    /// Position on the timeline, from 1, with no gaps.
    pub seq: u64,
    /// When it happened. Never earlier than the entry before it.
    pub at: EventTime,
    /// What happened.
    #[serde(flatten)]
    pub event: JournalEvent,
}

/// Reads and validates a whole journal.
///
/// A last line with no newline after it is left out. An append writes the
/// line and its newline together and acknowledges the tick only once both
/// are on disk, so an unterminated line is what a crash mid-write leaves
/// behind: a tick nobody was told about.
///
/// # Errors
///
/// Returns a journal I/O error when the file cannot be read, a corruption
/// error naming the line when one cannot be decoded, an out-of-sequence error
/// on a gap or repeat, and a time-went-backwards error when an entry is
/// earlier than the one before it.
pub fn read_journal(path: &Path) -> Result<Vec<JournalEntry>, ClockError> {
    let bytes =
        std::fs::read(path).map_err(|error| ClockError::journal_io(path, error.to_string()))?;
    let complete = complete_len(&bytes);
    if complete < bytes.len() {
        tracing::warn!(
            path = %path.display(),
            bytes = bytes.len() - complete,
            "ignoring an unfinished last line in the tick journal",
        );
    }
    parse_entries(path, &bytes[..complete])
}

/// How much of `bytes` is whole lines.
fn complete_len(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rposition(|&byte| byte == b'\n')
        .map_or(0, |newline| newline + 1)
}

/// Decodes and validates newline-terminated entries.
fn parse_entries(path: &Path, bytes: &[u8]) -> Result<Vec<JournalEntry>, ClockError> {
    let mut entries: Vec<JournalEntry> = Vec::new();
    for (index, line) in bytes.split(|&byte| byte == b'\n').enumerate() {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let entry: JournalEntry = serde_json::from_slice(line)
            .map_err(|error| ClockError::journal_corrupt(path, index + 1, error.to_string()))?;
        check_follows(entries.last(), &entry)?;
        entries.push(entry);
    }
    Ok(entries)
}

/// Checks that `next` may come straight after `previous` on one timeline.
///
/// # Errors
///
/// Out of sequence on a gap or repeat; time went backwards on an earlier
/// timestamp.
pub(crate) fn check_follows(
    previous: Option<&JournalEntry>,
    next: &JournalEntry,
) -> Result<(), ClockError> {
    let expected = previous.map_or(1, |entry| entry.seq + 1);
    if next.seq != expected {
        return Err(ClockError::out_of_sequence(expected, next.seq));
    }
    if let Some(previous) = previous {
        if next.at < previous.at {
            return Err(ClockError::time_went_backwards(previous.at, next.at));
        }
    }
    Ok(())
}

/// Appends entries to a journal file.
///
/// Each append is written and flushed to disk before it returns. Ticks arrive
/// minutes apart, so paying for an `fsync` on every one is cheap, and it is
/// what makes "the tick was acknowledged" mean "the tick will be replayed".
///
/// The writer holds the file open and claimed for as long as it lives, so one
/// journal has one writer: two processes numbering ticks into the same file
/// would each write sequence 1.
#[derive(Debug, Default)]
pub struct JournalWriter {
    path: PathBuf,
    /// The journal. `None` only in a default-built writer.
    file: Option<File>,
    /// The claim on the journal, where that is a file of its own; see
    /// [`claim`].
    _lock: Option<File>,
    /// Length of the file up to the last acknowledged entry.
    committed: u64,
    /// Why the writer refuses further entries, once it does.
    broken: Option<String>,
    #[cfg(test)]
    fail_next: bool,
}

impl JournalWriter {
    /// Opens `path` for appending, creating it if absent, and returns the
    /// entries already in it so the caller can continue the timeline.
    ///
    /// An unfinished last line — what a crash in the middle of an append
    /// leaves — is cut off, so the next entry starts on a line of its own.
    ///
    /// # Errors
    ///
    /// A journal-busy error when another process holds the journal, anything
    /// [`read_journal`] can return for an existing file, or a journal I/O
    /// error when the file cannot be created.
    pub fn open(path: &Path) -> Result<(Self, Vec<JournalEntry>), ClockError> {
        let io = |error: std::io::Error| ClockError::journal_io(path, error.to_string());

        let mut file = open_journal(path)?;
        let lock = claim(path, &file)?;

        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(io)?;
        let complete = complete_len(&bytes);
        let existing = parse_entries(path, &bytes[..complete])?;
        if complete < bytes.len() {
            tracing::warn!(
                path = %path.display(),
                bytes = bytes.len() - complete,
                "removing an unfinished last line from the tick journal",
            );
            file.set_len(complete as u64)
                .and_then(|()| file.sync_data())
                .map_err(io)?;
        }

        Ok((
            Self {
                path: path.to_path_buf(),
                file: Some(file),
                _lock: lock,
                committed: complete as u64,
                broken: None,
                #[cfg(test)]
                fail_next: false,
            },
            existing,
        ))
    }

    /// Where the journal lives.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes one entry and syncs it to disk.
    ///
    /// The caller is responsible for the entry following the last one: the
    /// next sequence number, and a time no earlier than the last entry's.
    ///
    /// # Errors
    ///
    /// A journal I/O error when the write or the sync fails. The entry is
    /// then not recorded: whatever part of it reached the file is cut off
    /// again, so the same sequence number can be used for the next entry. If
    /// that cannot be done either, the file may hold an entry nobody was told
    /// about, and the writer refuses every later append.
    pub fn append(&mut self, entry: &JournalEntry) -> Result<(), ClockError> {
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next) {
            return self.append_with(
                entry,
                |file, line| {
                    file.write_all(line)?;
                    Err(std::io::Error::other("sync failed"))
                },
                cut_back,
            );
        }
        self.append_with(entry, write_and_sync, cut_back)
    }

    /// Makes the next append fail after its line has reached the file.
    #[cfg(test)]
    pub(crate) fn fail_next_append(&mut self) {
        self.fail_next = true;
    }

    /// [`append`](Self::append), with the two file operations supplied, so a
    /// test can make either fail.
    fn append_with(
        &mut self,
        entry: &JournalEntry,
        write: impl FnOnce(&mut File, &[u8]) -> std::io::Result<()>,
        undo: impl FnOnce(&mut File, u64) -> std::io::Result<()>,
    ) -> Result<(), ClockError> {
        if let Some(reason) = &self.broken {
            return Err(ClockError::journal_io(
                &self.path,
                format!(
                    "an earlier write failed and could not be undone ({reason}), so no \
                     more ticks are recorded until the process restarts"
                ),
            ));
        }
        let Some(file) = self.file.as_mut() else {
            return Err(ClockError::journal_io(
                &self.path,
                "the journal is not open",
            ));
        };

        let mut line = serde_json::to_vec(entry)
            .map_err(|error| ClockError::journal_io(&self.path, error.to_string()))?;
        line.push(b'\n');

        let written = file
            .seek(SeekFrom::Start(self.committed))
            .and_then(|_| write(file, &line));
        match written {
            Ok(()) => {
                self.committed += line.len() as u64;
                Ok(())
            }
            Err(error) => {
                if let Err(undo_error) = undo(file, self.committed) {
                    self.broken = Some(format!("{error}; then {undo_error}"));
                }
                Err(ClockError::journal_io(&self.path, error.to_string()))
            }
        }
    }
}

fn write_and_sync(file: &mut File, line: &[u8]) -> std::io::Result<()> {
    file.write_all(line)?;
    file.sync_data()
}

fn cut_back(file: &mut File, committed: u64) -> std::io::Result<()> {
    file.set_len(committed)?;
    file.sync_data()
}

/// Takes the journal for this writer alone.
///
/// The claim lasts as long as the handle that holds it: the journal's own
/// handle on Unix, where the lock is advisory, and the returned handle on
/// Windows. Windows locks are mandatory, so a lock on the journal itself
/// would stop anything else reading it, [`read_journal`] included. There the
/// lock goes on a sibling `<journal>.lock` file instead, as the audit trail's
/// does.
///
/// # Errors
///
/// A journal-busy error when another writer holds the claim, or a journal
/// I/O error when the lock cannot be taken at all.
fn claim(path: &Path, journal: &File) -> Result<Option<File>, ClockError> {
    #[cfg(windows)]
    let own = {
        let _ = journal;
        let mut target = path.as_os_str().to_os_string();
        target.push(".lock");
        Some(
            crate::owner_only::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(target)
                .map_err(|error| ClockError::journal_io(path, error.to_string()))?,
        )
    };
    #[cfg(not(windows))]
    let own: Option<File> = None;

    match own.as_ref().unwrap_or(journal).try_lock() {
        Ok(()) => Ok(own),
        Err(TryLockError::WouldBlock) => Err(ClockError::journal_busy(path)),
        Err(TryLockError::Error(error)) => Err(ClockError::journal_io(path, error.to_string())),
    }
}

/// Opens the journal for reading and writing, creating it with owner-only
/// permissions, and its directory, if absent.
fn open_journal(path: &Path) -> Result<File, ClockError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        crate::owner_only::create_dir_all(parent)
            .map_err(|error| ClockError::journal_io(path, error.to_string()))?;
    }

    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(JOURNAL_MODE);
    }
    options
        .open(path)
        .map_err(|error| ClockError::journal_io(path, error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ClockErrorKind;

    fn at(text: &str) -> EventTime {
        EventTime::parse_rfc3339(text).unwrap()
    }

    fn tick(seq: u64, time: &str) -> JournalEntry {
        JournalEntry {
            seq,
            at: at(time),
            event: JournalEvent::Tick {
                origin: TickOrigin::Socket,
            },
        }
    }

    #[test]
    fn an_entry_is_one_flat_json_object() {
        let json = serde_json::to_string(&tick(1, "2026-09-23T03:00:00Z")).unwrap();
        assert_eq!(
            json,
            r#"{"seq":1,"at":"2026-09-23T03:00:00.000000Z","kind":"tick","origin":"socket"}"#
        );
    }

    #[test]
    fn appended_entries_read_back_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("ticks.jsonl");

        let (mut writer, existing) = JournalWriter::open(&path).unwrap();
        assert!(existing.is_empty());
        writer.append(&tick(1, "2026-09-23T03:00:00Z")).unwrap();
        writer.append(&tick(2, "2026-09-23T03:30:00Z")).unwrap();
        drop(writer);

        let (_, reopened) = JournalWriter::open(&path).unwrap();
        assert_eq!(
            reopened,
            vec![
                tick(1, "2026-09-23T03:00:00Z"),
                tick(2, "2026-09-23T03:30:00Z")
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_new_journal_is_private_to_its_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        JournalWriter::open(&path).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, JOURNAL_MODE);
    }

    #[test]
    fn a_gap_is_refused() {
        let error = check_follows(
            Some(&tick(1, "2026-09-23T03:00:00Z")),
            &tick(3, "2026-09-23T03:30:00Z"),
        )
        .unwrap_err();
        assert_eq!(
            error.kind(),
            &ClockErrorKind::OutOfSequence {
                expected: 2,
                found: 3
            }
        );
    }

    #[test]
    fn a_journal_must_start_at_one() {
        let error = check_follows(None, &tick(2, "2026-09-23T03:00:00Z")).unwrap_err();
        assert!(matches!(
            error.kind(),
            ClockErrorKind::OutOfSequence { expected: 1, .. }
        ));
    }

    #[test]
    fn time_running_backwards_is_refused_but_equal_times_are_not() {
        let first = tick(1, "2026-09-23T03:00:00Z");
        assert!(check_follows(Some(&first), &tick(2, "2026-09-23T03:00:00Z")).is_ok());
        let error = check_follows(Some(&first), &tick(2, "2026-09-23T02:00:00Z")).unwrap_err();
        assert!(matches!(
            error.kind(),
            ClockErrorKind::TimeWentBackwards { .. }
        ));
    }

    #[test]
    fn a_corrupt_line_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let good = serde_json::to_string(&tick(1, "2026-09-23T03:00:00Z")).unwrap();
        std::fs::write(&path, format!("{good}\n{{\"seq\":2,\"at\":\n")).unwrap();

        let error = read_journal(&path).unwrap_err();
        assert!(matches!(
            error.kind(),
            ClockErrorKind::JournalCorrupt { line: 2, .. }
        ));
    }

    #[test]
    fn an_unknown_kind_is_corrupt_rather_than_skipped() {
        // Skipping an entry a newer build wrote would replay a different
        // timeline from the one recorded, so it is refused instead.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        std::fs::write(
            &path,
            "{\"seq\":1,\"at\":\"2026-09-23T03:00:00Z\",\"kind\":\"completion\"}\n",
        )
        .unwrap();
        assert!(read_journal(&path).unwrap_err().is_journal_error());
    }

    #[test]
    fn blank_lines_are_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let good = serde_json::to_string(&tick(1, "2026-09-23T03:00:00Z")).unwrap();
        std::fs::write(&path, format!("\n{good}\n\n")).unwrap();
        assert_eq!(read_journal(&path).unwrap().len(), 1);
    }

    fn journal_with(dir: &tempfile::TempDir, contents: &str) -> PathBuf {
        let path = dir.path().join("ticks.jsonl");
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn line(seq: u64, time: &str) -> String {
        format!("{}\n", serde_json::to_string(&tick(seq, time)).unwrap())
    }

    #[test]
    fn a_crash_mid_append_does_not_stop_the_journal_opening_again() {
        // What a process killed halfway through writing tick 2 leaves.
        let dir = tempfile::tempdir().unwrap();
        let first = line(1, "2026-09-23T03:00:00Z");
        let path = journal_with(&dir, &format!("{first}{{\"seq\":2,\"at\":\"2026-09"));

        assert_eq!(read_journal(&path).unwrap().len(), 1);

        let (mut writer, existing) = JournalWriter::open(&path).unwrap();
        assert_eq!(existing, vec![tick(1, "2026-09-23T03:00:00Z")]);
        // The torn line is gone, so tick 2 lands on a line of its own.
        writer.append(&tick(2, "2026-09-23T03:30:00Z")).unwrap();
        drop(writer);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!("{first}{}", line(2, "2026-09-23T03:30:00Z"))
        );
    }

    #[test]
    fn a_whole_entry_with_no_newline_was_never_acknowledged() {
        let dir = tempfile::tempdir().unwrap();
        let first = line(1, "2026-09-23T03:00:00Z");
        let second = line(2, "2026-09-23T03:30:00Z");
        let path = journal_with(&dir, &format!("{first}{}", second.trim_end()));

        let (_writer, existing) = JournalWriter::open(&path).unwrap();
        assert_eq!(existing.len(), 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first);
    }

    #[test]
    fn a_partial_write_is_cut_off_before_the_next_entry() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let (mut writer, _) = JournalWriter::open(&path).unwrap();
        writer.append(&tick(1, "2026-09-23T03:00:00Z")).unwrap();

        // Half the line reaches the file, then the disk fills.
        let error = writer
            .append_with(
                &tick(2, "2026-09-23T03:30:00Z"),
                |file, line| {
                    file.write_all(&line[..line.len() / 2])?;
                    Err(std::io::Error::other("no space left on device"))
                },
                cut_back,
            )
            .unwrap_err();
        assert!(matches!(error.kind(), ClockErrorKind::JournalIo { .. }));

        // The next tick is not glued onto the half-written one.
        writer.append(&tick(2, "2026-09-23T04:00:00Z")).unwrap();
        drop(writer);
        assert_eq!(
            read_journal(&path).unwrap(),
            vec![
                tick(1, "2026-09-23T03:00:00Z"),
                tick(2, "2026-09-23T04:00:00Z")
            ]
        );
    }

    #[test]
    fn a_failed_sync_does_not_leave_a_sequence_number_used_twice() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let (mut writer, _) = JournalWriter::open(&path).unwrap();

        // The whole line lands, then the sync fails: the caller is told the
        // tick was not recorded, and will use sequence 1 again.
        writer
            .append_with(
                &tick(1, "2026-09-23T03:00:00Z"),
                |file, line| {
                    file.write_all(line)?;
                    Err(std::io::Error::other("sync failed"))
                },
                cut_back,
            )
            .unwrap_err();
        writer.append(&tick(1, "2026-09-23T03:30:00Z")).unwrap();
        drop(writer);

        let (_, reopened) = JournalWriter::open(&path).unwrap();
        assert_eq!(reopened, vec![tick(1, "2026-09-23T03:30:00Z")]);
    }

    #[test]
    fn a_write_that_cannot_be_undone_stops_the_journal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let (mut writer, _) = JournalWriter::open(&path).unwrap();

        writer
            .append_with(
                &tick(1, "2026-09-23T03:00:00Z"),
                |file, line| {
                    file.write_all(line)?;
                    Err(std::io::Error::other("sync failed"))
                },
                |_, _| Err(std::io::Error::other("truncate failed")),
            )
            .unwrap_err();

        // The file may hold a tick nobody was told about, so nothing more is
        // written after it.
        let error = writer.append(&tick(1, "2026-09-23T03:30:00Z")).unwrap_err();
        assert!(error.to_string().contains("could not be undone"), "{error}");
    }

    #[test]
    fn a_journal_has_one_writer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ticks.jsonl");
        let (first, _) = JournalWriter::open(&path).unwrap();

        let error = JournalWriter::open(&path).unwrap_err();
        assert!(matches!(error.kind(), ClockErrorKind::JournalBusy { .. }));

        // The claim lasts as long as the writer.
        drop(first);
        JournalWriter::open(&path).unwrap();
    }

    #[test]
    fn a_missing_journal_is_an_io_error() {
        let error = read_journal(Path::new("/nonexistent/ticks.jsonl")).unwrap_err();
        assert!(matches!(error.kind(), ClockErrorKind::JournalIo { .. }));
    }
}
