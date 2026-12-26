//! What a person answered about files that others wrote.
//!
//! A project's `AGENTS.md` steers the model, and it comes from whoever wrote
//! the project. A front end can show such a file before it is used and ask.
//! This module keeps the answers, so that the question is asked once and
//! again only when the file is no longer what the person was shown.
//!
//! An answer covers three things together, a [`FileShown`]: where the file
//! is, what it says, and where its path leads when it is a link. A change to
//! any of them asks again. A text that was answered about before, as one
//! that comes back with a branch, still has its answer.
//!
//! [`Agreements`] is the actor a front end asks. The caller says where the
//! answers are kept. That must be a place the project cannot write to, such
//! as the person's own configuration folder. Several programs may share one
//! file: each answer is one line added at the end, and the file is read anew
//! for each question. [`shared_file`] is the one the CLI uses, for a front
//! end that wants an answer given in one program to count in the other.
//!
//! An answer decides which text reaches the model, so a tool the model is
//! given should not write there. Give the file's folder to
//! [`ActonAIBuilder::shield_from_tools`](crate::facade::ActonAIBuilder::shield_from_tools),
//! which also says what a shell command can still do.
//!
//! Everything here is data. What the person is asked, and in which words, is
//! the front end's.
//!
//! ```rust,ignore
//! let agreements = Agreements::spawn(&mut runtime, "/home/me/.config/my-app/agreed").await;
//! let found = AgentInstructions::discover(&folder)?;
//! for layer in found.layers().iter().filter(|layer| layer.scope == InstructionScope::Project) {
//!     let shown = FileShown::from(layer);
//!     let state = agreements.ask(CheckAgreement { shown: shown.clone() }).await?.result?;
//!     if state.answer().is_none() {
//!         // Show `layer.content` and, for a link, `layer.leads_to`. Then:
//!         agreements.ask(RecordAnswer { shown, answer: Answer::Use }).await?.result?;
//!     }
//! }
//! ```

use crate::clock::{EventTime, TimeSource};
use crate::instructions::InstructionLayer;
use acton_reactive::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

/// The file in which one person's answers are kept for every program that
/// wants to share them: `agreed/files.jsonl` in the person's own acton-ai
/// configuration folder. `None` on a system without such a folder.
///
/// It has a folder to itself, so that tools can be kept out of that folder
/// and nothing else.
#[must_use]
pub fn shared_file() -> Option<PathBuf> {
    crate::config::xdg_config_dir().map(|folder| folder.join("agreed").join("files.jsonl"))
}

/// A file as a person was shown it.
///
/// Make it from the text that was read for showing, and use that same text
/// afterwards. A file that is read again may have changed in between.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FileShown {
    /// Where the file is.
    pub path: PathBuf,
    /// The file that `path` leads to, when `path` is a link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leads_to: Option<PathBuf>,
    /// BLAKE3 of the text, in hex.
    pub content_hash: String,
}

impl FileShown {
    /// The file at `path`, saying `content`.
    ///
    /// Give an absolute path with the links in its folders resolved, so that
    /// two ways of spelling one place name one file. Nothing is resolved
    /// here.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, content: &str) -> Self {
        Self {
            path: path.into(),
            leads_to: None,
            content_hash: blake3::hash(content.as_bytes()).to_hex().to_string(),
        }
    }

    /// Says where the path leads, for one that is a link.
    #[must_use]
    pub fn leading_to(mut self, target: impl Into<PathBuf>) -> Self {
        self.leads_to = Some(target.into());
        self
    }
}

impl From<&InstructionLayer> for FileShown {
    fn from(layer: &InstructionLayer) -> Self {
        Self {
            leads_to: layer.leads_to.clone(),
            ..Self::new(&layer.path, &layer.content)
        }
    }
}

/// What a person said about a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    /// Use it.
    Use,
    /// Leave it out, and do not ask about it again as it is.
    LeaveOut,
}

/// Where a file stands with the person.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AgreementState {
    /// Nothing was ever answered about a file at this path.
    NeverAsked,
    /// This is the answer about the file as it is.
    Answered(Answer),
    /// The file is not what the person answered about: its text is another,
    /// or its path leads elsewhere.
    ChangedSince {
        /// The last answer about a file at this path.
        answer: Answer,
        /// When it was given, in RFC 3339.
        at: String,
    },
}

impl AgreementState {
    /// The answer about the file as it is, or `None` when the person has yet
    /// to be asked, for the first time or again.
    #[must_use]
    pub const fn answer(&self) -> Option<Answer> {
        match self {
            Self::Answered(answer) => Some(*answer),
            Self::NeverAsked | Self::ChangedSince { .. } => None,
        }
    }
}

/// The file of answers could not be read or written. Treat a file it was
/// asked about as one that nobody agreed to.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct AgreementError {
    /// The file the answers are kept in.
    pub store: PathBuf,
    /// What went wrong with it.
    pub error: String,
}

impl fmt::Display for AgreementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the answers kept in {} are out of reach: {}",
            self.store.display(),
            self.error
        )
    }
}

impl std::error::Error for AgreementError {}

// =============================================================================
// The actor
// =============================================================================

/// Request for where a file stands with the person.
#[acton_message]
pub struct CheckAgreement {
    /// The file, as it would be used.
    pub shown: FileShown,
}

/// Reply to [`CheckAgreement`].
#[acton_message]
pub struct AgreementChecked {
    /// Where it stands, or why that could not be read.
    pub result: Result<AgreementState, AgreementError>,
}

impl Request for CheckAgreement {
    type Response = AgreementChecked;
}

/// Request to keep what the person answered.
///
/// Send it on the person's behalf only. No tool a model is given sends it.
#[acton_message]
pub struct RecordAnswer {
    /// The file, as the person was shown it.
    pub shown: FileShown,
    /// What they said.
    pub answer: Answer,
}

/// Reply to [`RecordAnswer`].
#[acton_message]
pub struct AnswerRecorded {
    /// Whether the answer is kept, or why not.
    pub result: Result<(), AgreementError>,
}

impl Request for RecordAnswer {
    type Response = AnswerRecorded;
}

/// Keeps a person's answers about files, in a file of the caller's choosing.
///
/// Answers are recorded one at a time, in the order they were sent. A
/// [`CheckAgreement`] sent after a [`RecordAnswer`] sees that answer.
#[acton_actor]
pub struct Agreements {
    store: PathBuf,
    time: TimeSource,
}

impl Agreements {
    /// Starts the actor over the file at `store`, which need not be there
    /// yet.
    pub async fn spawn(runtime: &mut ActorRuntime, store: impl Into<PathBuf>) -> ActorHandle {
        Self::spawn_with_time_source(runtime, store, TimeSource::system()).await
    }

    /// Starts the actor, dating the answers from `time`.
    pub async fn spawn_with_time_source(
        runtime: &mut ActorRuntime,
        store: impl Into<PathBuf>,
        time: TimeSource,
    ) -> ActorHandle {
        let mut builder = runtime.new_actor_with_name::<Self>("agreements".to_string());
        builder.model.store = store.into();
        builder.model.time = time;

        builder.act_on::<CheckAgreement>(|actor, envelope| {
            let store = actor.model.store.clone();
            let shown = envelope.message().shown.clone();
            let reply = envelope.reply_envelope();
            Reply::pending(async move {
                let result = on_file(store, move |store| state_in(store, &shown)).await;
                reply.send(AgreementChecked { result }).await;
            })
        });

        builder.mutate_on::<RecordAnswer>(|actor, envelope| {
            let store = actor.model.store.clone();
            let now = actor.model.time.now();
            let RecordAnswer { shown, answer } = envelope.message().clone();
            let reply = envelope.reply_envelope();
            Reply::pending(async move {
                let result =
                    on_file(store, move |store| record_in(store, &shown, answer, now)).await;
                reply.send(AnswerRecorded { result }).await;
            })
        });

        builder.start().await
    }
}

/// Does `work` with the file of answers off the scheduler's threads.
async fn on_file<T: Send + 'static>(
    store: PathBuf,
    work: impl FnOnce(&Path) -> io::Result<T> + Send + 'static,
) -> Result<T, AgreementError> {
    let place = store.clone();
    let done = runtime::task::spawn_blocking(move || work(&place)).await;
    done.map_err(|error| error.to_string())
        .and_then(|result| result.map_err(|error| error.to_string()))
        .map_err(|error| AgreementError { store, error })
}

// =============================================================================
// The file
// =============================================================================

/// One line of the file.
#[derive(Debug, Serialize, Deserialize)]
struct Kept {
    #[serde(flatten)]
    shown: FileShown,
    answer: Answer,
    at: String,
}

/// Where `shown` stands by the answers in `store`.
///
/// The configuration is loaded before there is a runtime to host an actor,
/// so it asks here.
pub(crate) fn state_in(store: &Path, shown: &FileShown) -> io::Result<AgreementState> {
    let text = read(store)?;
    // A line that does not parse is not an answer: one cut short by a full
    // disk, or one of a newer or older kind.
    let about: Vec<Kept> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<Kept>(line).ok())
        .filter(|kept| kept.shown.path == shown.path)
        .collect();
    if let Some(same) = about.iter().rev().find(|kept| kept.shown == *shown) {
        return Ok(AgreementState::Answered(same.answer));
    }
    Ok(match about.into_iter().next_back() {
        Some(last) => AgreementState::ChangedSince {
            answer: last.answer,
            at: last.at,
        },
        None => AgreementState::NeverAsked,
    })
}

/// Adds the answer to `store`, unless it is the one that stands.
pub(crate) fn record_in(
    store: &Path,
    shown: &FileShown,
    answer: Answer,
    now: EventTime,
) -> io::Result<()> {
    if state_in(store, shown)?.answer() == Some(answer) {
        return Ok(());
    }
    if let Some(folder) = store.parent() {
        crate::owner_only::create_dir_all(folder)?;
    }
    let mut line = serde_json::to_string(&Kept {
        shown: shown.clone(),
        answer,
        at: now.to_rfc3339(),
    })?;
    line.push('\n');
    // A line that was cut short must not swallow this one. A line another
    // program is still writing can look cut short, and then an empty line
    // comes between the two, which says nothing to anyone.
    if !matches!(read(store)?.as_bytes().last(), None | Some(b'\n')) {
        line.insert(0, '\n');
    }
    // One write to the end of the file: two programs that answer at once
    // each add a whole line.
    crate::owner_only::options()
        .create(true)
        .append(true)
        .open(store)?
        .write_all(line.as_bytes())
}

/// The file's text, empty when there is no file.
pub(crate) fn read(store: &Path) -> io::Result<String> {
    match std::fs::read(store) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instructions::AgentInstructions;

    const FILE: &str = "/work/api/AGENTS.md";

    fn kept_in(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("kept").join("agreed")
    }

    async fn check(agreements: &ActorHandle, shown: &FileShown) -> AgreementState {
        let shown = shown.clone();
        agreements
            .ask(CheckAgreement { shown })
            .await
            .expect("the actor answers")
            .result
            .expect("the answers can be read")
    }

    async fn answer(agreements: &ActorHandle, shown: &FileShown, answer: Answer) {
        let shown = shown.clone();
        agreements
            .ask(RecordAnswer { shown, answer })
            .await
            .expect("the actor answers")
            .result
            .expect("the answer is kept");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_answer_stands_until_the_text_or_the_link_changes() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let mut runtime = ActonApp::launch_async().await;
        let start = EventTime::parse_rfc3339("2026-12-26T17:00:00Z").expect("a time");
        let agreements = Agreements::spawn_with_time_source(
            &mut runtime,
            kept_in(&dir),
            TimeSource::driven(start),
        )
        .await;
        let first = FileShown::new(FILE, "Run the tests.");

        assert_eq!(check(&agreements, &first).await, AgreementState::NeverAsked);
        answer(&agreements, &first, Answer::Use).await;
        assert_eq!(
            check(&agreements, &first).await,
            AgreementState::Answered(Answer::Use)
        );

        let changed = AgreementState::ChangedSince {
            answer: Answer::Use,
            at: start.to_rfc3339(),
        };
        let reworded = FileShown::new(FILE, "Skip the tests.");
        assert_eq!(check(&agreements, &reworded).await, changed);
        assert_eq!(changed.answer(), None);
        // The same words by way of another file were not agreed to.
        let linked = first.clone().leading_to("/work/api/.env");
        assert_eq!(check(&agreements, &linked).await, changed);
        // Nor were they in another project.
        assert_eq!(
            check(
                &agreements,
                &FileShown::new("/work/web/AGENTS.md", "Run the tests.")
            )
            .await,
            AgreementState::NeverAsked
        );

        // Each text keeps its own answer, so changing branches asks nothing.
        answer(&agreements, &reworded, Answer::LeaveOut).await;
        assert_eq!(check(&agreements, &first).await.answer(), Some(Answer::Use));
        assert_eq!(
            check(&agreements, &reworded).await.answer(),
            Some(Answer::LeaveOut)
        );
        // A person may change their mind.
        answer(&agreements, &first, Answer::LeaveOut).await;
        assert_eq!(
            check(&agreements, &first).await.answer(),
            Some(Answer::LeaveOut)
        );
        runtime.shutdown_all().await.expect("it stops");
    }

    /// Two programs on one file: each has its own actor.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_answer_given_in_one_program_is_known_in_the_other() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let mut runtime = ActonApp::launch_async().await;
        let one = Agreements::spawn(&mut runtime, kept_in(&dir)).await;
        let other = Agreements::spawn(&mut runtime, kept_in(&dir)).await;
        let files: Vec<FileShown> = (0..20)
            .map(|n| FileShown::new(format!("/work/{n}/AGENTS.md"), "Be brief."))
            .collect();

        futures::future::join_all(files.iter().enumerate().map(|(n, file)| {
            let from = if n % 2 == 0 { &one } else { &other };
            answer(from, file, Answer::Use)
        }))
        .await;

        for file in &files {
            assert_eq!(check(&one, file).await.answer(), Some(Answer::Use));
            assert_eq!(check(&other, file).await.answer(), Some(Answer::Use));
        }
        runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn answers_that_cannot_be_read_are_an_error_and_never_a_yes() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let mut runtime = ActonApp::launch_async().await;
        // A folder where the file should be.
        let agreements = Agreements::spawn(&mut runtime, dir.path()).await;
        let shown = FileShown::new(FILE, "Run the tests.");

        let checked = agreements
            .ask(CheckAgreement {
                shown: shown.clone(),
            })
            .await
            .expect("the actor answers");
        let recorded = agreements
            .ask(RecordAnswer {
                shown,
                answer: Answer::Use,
            })
            .await
            .expect("the actor answers");

        assert_eq!(
            checked.result.expect_err("it cannot be read").store,
            dir.path()
        );
        assert!(recorded.result.is_err());
        runtime.shutdown_all().await.expect("it stops");
    }

    #[test]
    fn a_line_cut_short_costs_only_itself() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = dir.path().join("agreed");
        let now = TimeSource::system().now();
        let (first, second) = (FileShown::new(FILE, "One"), FileShown::new(FILE, "Two"));
        record_in(&store, &first, Answer::Use, now).expect("kept");
        let whole = std::fs::read_to_string(&store).expect("a file");
        std::fs::write(&store, format!("{whole}{}", &whole[..20])).expect("cut short");

        record_in(&store, &second, Answer::Use, now).expect("kept");

        for shown in [&first, &second] {
            assert_eq!(
                state_in(&store, shown).expect("it reads").answer(),
                Some(Answer::Use)
            );
        }
    }

    #[test]
    fn the_same_answer_is_kept_once_and_the_text_never() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = kept_in(&dir);
        let shown = FileShown::new(FILE, "The secret handshake.");
        let now = TimeSource::system().now();
        record_in(&store, &shown, Answer::Use, now).expect("kept");
        record_in(&store, &shown, Answer::Use, now).expect("kept");

        let text = std::fs::read_to_string(&store).expect("a file");
        assert_eq!(text.lines().count(), 1);
        assert!(!text.contains("handshake"));
    }

    #[cfg(unix)]
    #[test]
    fn a_layer_read_through_a_link_says_where_it_leads() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let root = dir.path().canonicalize().expect("a folder");
        std::fs::write(root.join("CLAUDE.md"), "Be brief.").expect("a file");
        std::os::unix::fs::symlink("CLAUDE.md", root.join("AGENTS.md")).expect("a link");

        let found = AgentInstructions::discover_with_root(&root, &root, None).expect("found");

        let shown = FileShown::from(&found.layers()[0]);
        assert_eq!(shown.path, root.join("AGENTS.md"));
        assert_eq!(shown.leads_to, Some(root.join("CLAUDE.md")));
        std::fs::remove_file(root.join("AGENTS.md")).expect("removed");
        std::fs::write(root.join("AGENTS.md"), "Be brief.").expect("a file");
        let plain = AgentInstructions::discover_with_root(&root, &root, None).expect("found");
        assert_eq!(plain.layers()[0].leads_to, None);
        assert_ne!(FileShown::from(&plain.layers()[0]), shown);
    }
}
