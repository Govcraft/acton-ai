//! The actor that keeps one folder's list of files.

use super::dropped::{read_paste, Dropped, PasteRead, ReadPaste};
use super::pictures::{prepare, Attached, LeftOut};
use super::rank::{matches, FileMatch, Parts};
use super::walk::{walk, Coverage, Entry, Limits, Reach};
use crate::messages::Content;
use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use std::collections::HashSet;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// A walk that took longer than this is not repeated each time a list is
/// opened.
const LONG_WALK: Duration = Duration::from_secs(1);
/// After a long walk, the list is good for this many times as long as the
/// walk took.
const REST: u32 = 10;

// =============================================================================
// Messages
// =============================================================================

/// Request for the files that match what was typed. The answer is a
/// [`FilesFound`] to the actors named with
/// [`ProjectFilesConfig::showing_to`].
///
/// Send one after each keystroke. Only the newest counts: one that a newer
/// one overtakes gets no answer. The first after a [`StopFinding`] also has
/// the folder walked again, and a second answer follows if that changed
/// something. A walk that is still running then is not begun again, so a file
/// made in that moment is listed the next time.
#[acton_message]
pub struct FindFiles {
    /// What was typed after the `@`: [`Mention::typed`](super::Mention::typed).
    /// Nothing typed gives the files that changed last. A folder with its
    /// `/` gives what is inside.
    pub typed: String,
    /// The most matches wanted.
    pub at_most: usize,
}

/// The list is closed. Nothing more is sent until the next [`FindFiles`].
#[acton_message]
pub struct StopFinding;

/// The files that match, the closest first.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub struct FilesFound {
    /// What was typed, as [`FindFiles`] had it.
    pub typed: String,
    /// The matches.
    pub matches: Vec<FileMatch>,
    /// How much of the folder they were taken from.
    pub coverage: Coverage,
}

/// Request for a message as it is sent, at the start of a turn or during
/// one.
///
/// ```
/// use acton_ai::mention::{Attached, PrepareMessage};
///
/// let message = PrepareMessage::new("What is wrong in this one?")
///     .attach(Attached::file("/home/me/Pictures/shot.png"));
/// assert_eq!(message.attached.len(), 1);
/// ```
#[acton_message]
#[non_exhaustive]
pub struct PrepareMessage {
    /// The text as the person wrote it.
    pub text: String,
    /// The pictures that go with it without being named in it, in order.
    pub attached: Vec<Attached>,
}

impl PrepareMessage {
    /// A message of this text.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            attached: Vec::new(),
        }
    }

    /// Adds a picture the person pasted, dropped or chose.
    #[must_use]
    pub fn attach(mut self, picture: Attached) -> Self {
        self.attached.push(picture);
        self
    }
}

/// Reply to [`PrepareMessage`].
#[acton_message]
#[non_exhaustive]
pub struct MessagePrepared {
    /// The attached pictures, those the text names, then the text as it was
    /// written.
    ///
    /// Whether the model takes pictures isn't known here. The provider of
    /// one that does not refuses the message, and a turn can go on without
    /// them: see [`TurnOptions::leave_out_refused_images`](crate::conversation::TurnOptions::leave_out_refused_images).
    pub content: Content,
    /// The pictures that do not go along. A name with no file behind it is
    /// not one of them: it is only text.
    pub left_out: Vec<LeftOut>,
}

impl Request for PrepareMessage {
    type Response = MessagePrepared;
}

// =============================================================================
// The actor
// =============================================================================

/// Which folder a [`ProjectFiles`] lists.
///
/// [`ActonAI::project_files`](crate::facade::ActonAI::project_files) makes
/// one that fits a runtime's file tools.
#[derive(Clone, Debug)]
pub struct ProjectFilesConfig {
    folder: PathBuf,
    kept_out: Vec<PathBuf>,
    listeners: Vec<ActorHandle>,
    limits: Limits,
}

impl ProjectFilesConfig {
    /// The files of `folder`. The paths are relative to it, so it has to be
    /// the folder the file tools work in.
    #[must_use]
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            kept_out: Vec::new(),
            listeners: Vec::new(),
            limits: Limits::default(),
        }
    }

    /// Leaves out `folder`, or a single file, and links into it. For what
    /// the file tools are kept out of.
    #[must_use]
    pub fn keep_out_of(mut self, folder: impl Into<PathBuf>) -> Self {
        self.kept_out.push(folder.into());
        self
    }

    /// Sends `listener` each [`FilesFound`]. Call it once for each listener.
    #[must_use]
    pub fn showing_to(mut self, listener: &ActorHandle) -> Self {
        self.listeners.push(listener.clone());
        self
    }

    #[cfg(test)]
    const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

/// The files of one folder. See the [module documentation](crate::mention).
#[acton_actor]
pub struct ProjectFiles {
    /// Set before the actor starts.
    config: Option<ProjectFilesConfig>,
    /// The list matches are taken from.
    list: Parts,
    coverage: Coverage,
    /// What the walk under way has found, while an older list is in use.
    gathering: Parts,
    walking: bool,
    /// When the last walk ended and how long it took.
    walked: Option<(Instant, Duration)>,
    /// What the front end waits for. `None` while its list is closed.
    question: Option<Question>,
    last_question: u64,
    ranking: bool,
    /// The question or the list has changed since the ranking under way
    /// began.
    outdated: bool,
    /// What was last sent for the question.
    told: Option<FilesFound>,
    /// The pictures the person dropped, with every link resolved. A message
    /// may name these wherever they are.
    dropped: Arc<HashSet<PathBuf>>,
    /// Says to the work under way that the actor is stopping.
    stopping: CancellationToken,
}

#[derive(Debug, Clone)]
struct Question {
    number: u64,
    typed: String,
    at_most: usize,
}

/// A part of what the walk under way found.
#[acton_message]
struct WalkFound {
    part: Arc<[Entry]>,
}

/// The walk is over.
#[acton_message]
struct WalkEnded {
    coverage: Coverage,
    took: Duration,
}

/// The matches for one question.
#[acton_message]
struct Ranked {
    question: u64,
    found: FilesFound,
}

/// What a paste turned out to be, for the one who asked.
#[acton_message]
struct PasteWasRead {
    read: PasteRead,
    files: Vec<PathBuf>,
    asker: OutboundEnvelope,
}

impl ProjectFiles {
    /// Starts the actor. It walks the folder when it is first asked.
    pub async fn start(runtime: &mut ActorRuntime, config: ProjectFilesConfig) -> ActorHandle {
        let mut builder = runtime.new_actor::<Self>();
        Self::configure(&mut builder, &config);
        builder.start().await
    }

    /// Sets up an actor that somebody else starts, such as a supervisor.
    ///
    /// Nothing is carried from one incarnation to the next. The next
    /// [`FindFiles`] walks the folder again, and pictures that were dropped
    /// have to be dropped again.
    pub fn configure(files: &mut ManagedActor<Idle, Self>, config: &ProjectFilesConfig) {
        files.model.config = Some(config.clone());

        files.mutate_on::<FindFiles>(|actor, ctx| {
            let FindFiles { typed, at_most } = ctx.message().clone();
            let model = &mut actor.model;
            let opened = model.question.is_none();
            model.last_question += 1;
            model.question = Some(Question {
                number: model.last_question,
                typed,
                at_most,
            });
            model.told = None;
            if opened && !model.walking && !still_good(model.walked) {
                start_walk(actor);
            }
            rank(actor);
            Reply::ready()
        });
        files.mutate_on::<StopFinding>(|actor, _| {
            actor.model.question = None;
            Reply::ready()
        });
        files.mutate_on::<WalkFound>(|actor, ctx| {
            let part = Arc::clone(&ctx.message().part);
            let model = &mut actor.model;
            // The first list is shown as it grows. After that the old one
            // stays until the new one is whole.
            if model.coverage == Coverage::Walking {
                model.list.push(part);
                rank(actor);
            } else {
                model.gathering.push(part);
            }
            Reply::ready()
        });
        files.mutate_on::<WalkEnded>(|actor, ctx| {
            let WalkEnded { coverage, took } = *ctx.message();
            let model = &mut actor.model;
            if model.coverage != Coverage::Walking {
                model.list = std::mem::take(&mut model.gathering);
            }
            model.coverage = coverage;
            model.walking = false;
            model.walked = Some((Instant::now(), took));
            rank(actor);
            Reply::ready()
        });
        files.mutate_on::<Ranked>(|actor, ctx| {
            let Ranked { question, found } = ctx.message().clone();
            actor.model.ranking = false;
            let told = tell(&mut actor.model, question, found);
            if std::mem::take(&mut actor.model.outdated) {
                rank(actor);
            }
            told
        });
        files.act_on::<PrepareMessage>(|actor, ctx| {
            start_preparing(actor, ctx.message().clone(), ctx.reply_envelope());
            Reply::ready()
        });
        files.act_on::<ReadPaste>(|actor, ctx| {
            start_reading(actor, ctx.message().text.clone(), ctx.reply_envelope());
            Reply::ready()
        });
        files.mutate_on::<PasteWasRead>(|actor, ctx| {
            let PasteWasRead { read, files, asker } = ctx.message().clone();
            if !files.is_empty() {
                Arc::make_mut(&mut actor.model.dropped).extend(files);
            }
            // Only now, so that a message that names them finds them known.
            Reply::pending(async move { asker.send(read).await })
        });

        files.before_stop(|actor| {
            actor.model.stopping.cancel();
            Reply::ready()
        });
    }
}

/// Whether the list is recent enough for how long it took to make.
fn still_good(walked: Option<(Instant, Duration)>) -> bool {
    walked.is_some_and(|(ended, took)| took > LONG_WALK && ended.elapsed() < took * REST)
}

/// What a handler does before the next message: telling whom it concerns.
type Told = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

/// Sends `found` to the listeners, if it answers the newest question and
/// says something new.
fn tell(model: &mut ProjectFiles, question: u64, found: FilesFound) -> Told {
    let newest = model
        .question
        .as_ref()
        .is_some_and(|newest| newest.number == question);
    if !newest || model.told.as_ref() == Some(&found) {
        return Reply::ready();
    }
    model.told = Some(found.clone());
    let config = model.config.as_ref();
    let listeners = config.map_or_else(Vec::new, |config| config.listeners.clone());
    Reply::pending(async move {
        for listener in listeners {
            listener.send(found.clone()).await;
        }
    })
}

// =============================================================================
// Work beside the mailbox
// =============================================================================

/// Ranks the list for the newest question, one ranking at a time. What
/// changes meanwhile is looked at when it is done.
fn rank(actor: &mut ManagedActor<Started, ProjectFiles>) {
    let model = &mut actor.model;
    let Some(question) = model.question.clone() else {
        return;
    };
    if model.ranking {
        model.outdated = true;
        return;
    }
    model.ranking = true;
    let (list, coverage) = (model.list.clone(), model.coverage);
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let Question {
            number,
            typed,
            at_most,
        } = question;
        let asked = typed.clone();
        let ranked = runtime::task::spawn_blocking(move || matches(&list, &asked, at_most)).await;
        let found = FilesFound {
            typed,
            // Never seen to fail. An empty list is better than none.
            matches: ranked.unwrap_or_default(),
            coverage,
        };
        let question = number;
        me.send(Ranked { question, found }).await;
    });
}

/// Walks the folder and sends back what it finds, a part at a time.
fn start_walk(actor: &mut ManagedActor<Started, ProjectFiles>) {
    let Some(config) = actor.model.config.clone() else {
        return;
    };
    actor.model.walking = true;
    actor.model.gathering.clear();
    let stopping = actor.model.stopping.clone();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let began = Instant::now();
        let (to, mut parts) = mpsc::channel(64);
        let walked = runtime::task::spawn_blocking(move || {
            // A folder that is not there has no files.
            Reach::new(&config.folder, &config.kept_out).map_or(Coverage::Whole, |reach| {
                walk(&Arc::new(reach), config.limits, &to)
            })
        });
        loop {
            let part = tokio::select! {
                part = parts.recv() => part,
                // Dropping the receiver ends the walk.
                () = stopping.cancelled() => return,
            };
            let Some(mut part) = part else { break };
            // The threads hand over at about the same time.
            while let Ok(more) = parts.try_recv() {
                part.extend(more);
            }
            me.send(WalkFound { part: part.into() }).await;
        }
        let ended = WalkEnded {
            coverage: walked.await.unwrap_or(Coverage::Whole),
            took: began.elapsed(),
        };
        me.send(ended).await;
    });
}

/// Reads the pictures of `message` and sends it back as it is sent.
fn start_preparing(
    actor: &ManagedActor<Started, ProjectFiles>,
    message: PrepareMessage,
    asker: OutboundEnvelope,
) {
    let Some(config) = actor.model.config.clone() else {
        return;
    };
    let dropped = Arc::clone(&actor.model.dropped);
    actor.handle().tracker().spawn(async move {
        let as_text = message.text.clone();
        let prepared = runtime::task::spawn_blocking(move || {
            let reach = Reach::new(&config.folder, &config.kept_out).ok();
            prepare(reach.as_ref(), &message.text, &message.attached, &dropped)
        });
        let (content, left_out) = prepared
            .await
            .unwrap_or_else(|_| (as_text.into(), Vec::new()));
        asker.send(MessagePrepared { content, left_out }).await;
    });
}

/// Looks whether `text` is the paths of pictures.
fn start_reading(
    actor: &ManagedActor<Started, ProjectFiles>,
    text: String,
    asker: OutboundEnvelope,
) {
    let Some(config) = actor.model.config.clone() else {
        return;
    };
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let pasted = text.clone();
        let read = runtime::task::spawn_blocking(move || read_paste(&config.folder, &pasted));
        let Dropped { mentions, files } = read.await.unwrap_or_default();
        let read = PasteRead { text, mentions };
        me.send(PasteWasRead { read, files, asker }).await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::mention::{MatchKind, WhyLeftOut};
    use crate::messages::Image;
    use crate::session::row::Question as Asked;
    use std::path::Path;

    const PNG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    /// Long enough for a slow machine. No test waits for it to pass.
    const PATIENCE: Duration = Duration::from_secs(30);

    /// Passes on what a front end would be sent.
    #[acton_actor(no_default)]
    struct Panel {
        heard: mpsc::UnboundedSender<FilesFound>,
    }

    impl Default for Panel {
        fn default() -> Self {
            Self {
                heard: mpsc::unbounded_channel().0,
            }
        }
    }

    struct Place {
        _host: ActorHost,
        dir: tempfile::TempDir,
        files: ActorHandle,
        heard: mpsc::UnboundedReceiver<FilesFound>,
    }

    impl Place {
        async fn with(
            files: &[&str],
            config: impl FnOnce(&Path, ProjectFilesConfig) -> ProjectFilesConfig,
        ) -> Self {
            let dir = tempfile::tempdir().unwrap();
            for file in files {
                write(dir.path(), file, b"text");
            }
            let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
            let (heard, hears) = mpsc::unbounded_channel();
            let mut panel = runtime.new_actor::<Panel>();
            panel.model.heard = heard;
            panel.mutate_on::<FilesFound>(|actor, ctx| {
                let _test_is_over = actor.model.heard.send(ctx.message().clone());
                Reply::ready()
            });
            let panel = panel.start().await;
            let folder = dir.path().join("project");
            let own = ProjectFilesConfig::new(&folder).showing_to(&panel);
            let files = ProjectFiles::start(&mut runtime, config(dir.path(), own)).await;
            Self {
                _host: host,
                dir,
                files,
                heard: hears,
            }
        }

        async fn of(files: &[&str]) -> Self {
            Self::with(files, |_, config| config).await
        }

        async fn find(&self, typed: &str) {
            let typed = typed.to_string();
            self.files.send(FindFiles { typed, at_most: 50 }).await;
        }

        /// The first answer that `wanted` accepts.
        async fn hear(&mut self, wanted: impl Fn(&FilesFound) -> bool) -> FilesFound {
            let hear = async {
                loop {
                    let found = self.heard.recv().await.expect("the panel is there");
                    if wanted(&found) {
                        return found;
                    }
                }
            };
            tokio::time::timeout(PATIENCE, hear)
                .await
                .expect("an answer")
        }

        /// Every path that matches, once the walk is over, by name.
        async fn all(&mut self, typed: &str) -> Vec<String> {
            self.find(typed).await;
            let found = self.hear(|found| found.coverage != Coverage::Walking).await;
            let mut names = names(&found);
            names.sort();
            names
        }

        async fn prepare(&self, text: &str) -> MessagePrepared {
            self.files
                .ask(PrepareMessage::new(text))
                .await
                .expect("a message")
        }
    }

    fn write(dir: &Path, file: &str, data: &[u8]) {
        let file = dir.join(file);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, data).unwrap();
    }

    fn names(found: &FilesFound) -> Vec<String> {
        found
            .matches
            .iter()
            .map(|found| found.shown.clone())
            .collect()
    }

    fn left_out(prepared: &MessagePrepared) -> Vec<(&str, &WhyLeftOut)> {
        let all = prepared.left_out.iter();
        all.map(|one| (one.shown.as_str(), &one.why)).collect()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_list_has_what_the_tools_may_read_and_git_keeps() {
        let mut place = Place::with(
            &[
                "project/.git/HEAD",
                "project/.gitignore",
                "project/.env",
                "project/.config/a.toml",
                "project/.github/a.yml",
                "project/src/a.rs",
                "project/built/a.js",
                "project/private/a.key",
                "project/shut/a.key",
            ],
            |dir, config| config.keep_out_of(dir.join("project/private")),
        )
        .await;
        write(place.dir.path(), "project/.gitignore", b"/built\n");
        let tag = b"Signature: 8a477f597d28d172789f06886806bc55";
        write(place.dir.path(), "project/shut/CACHEDIR.TAG", tag);
        assert_eq!(
            place.all("a").await,
            [".config/a.toml", ".github/a.yml", "src/a.rs"]
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_link_is_listed_only_where_it_leads_to_a_file_the_tools_may_read() {
        use std::os::unix::fs::symlink;

        let mut place = Place::with(
            &[
                "project/x-real",
                "project/dir/x-in",
                "project/shut/x-key",
                "outside",
            ],
            |dir, config| config.keep_out_of(dir.join("project/shut")),
        )
        .await;
        let at = |name: &str| place.dir.path().join(name);
        for (to, link) in [
            ("project/x-real", "project/x-link"),
            ("project/dir", "project/x-dir"),
            ("project/shut/x-key", "project/x-shut"),
            ("outside", "project/x-out"),
            ("nowhere", "project/x-gone"),
        ] {
            symlink(at(to), at(link)).unwrap();
        }
        assert_eq!(place.all("x").await, ["dir/x-in", "x-link", "x-real"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_walk_says_when_it_stopped_at_its_limit() {
        let mut place = Place::with(
            &["project/a1", "project/a2", "project/a3", "project/a4"],
            |_, config| {
                config.with_limits(Limits {
                    entries: 3,
                    ..Limits::default()
                })
            },
        )
        .await;
        place.find("a").await;
        let found = place
            .hear(|found| found.coverage != Coverage::Walking)
            .await;
        assert_eq!(found.coverage, Coverage::StoppedAt { entries: 3 });
        assert_eq!(found.matches.len(), 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_list_that_is_opened_again_finds_what_is_new() {
        let mut place = Place::of(&["project/a1"]).await;
        assert_eq!(place.all("a").await, ["a1"]);
        place.files.send(StopFinding).await;
        write(place.dir.path(), "project/a2", b"new");
        std::fs::remove_file(place.dir.path().join("project/a1")).unwrap();

        place.find("a").await;
        let found = place.hear(|found| names(found) == ["a2"]).await;
        assert_eq!(found.coverage, Coverage::Whole);
    }

    /// Every question is sent before the first can be answered, or some
    /// are. Either way the last answer is for the last question.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_newest_question_is_answered_last() {
        let mut place = Place::of(&["project/abc", "project/abd"]).await;
        for typed in ["a", "ab", "abc"] {
            place.find(typed).await;
        }
        let found = place
            .hear(|found| found.typed == "abc" && found.coverage == Coverage::Whole)
            .await;
        assert_eq!(names(&found), ["abc"]);
        place.files.send(StopFinding).await;
        // Its answer passes the mailbox after all that was under way.
        place.prepare("").await;
        while let Ok(late) = place.heard.try_recv() {
            assert_eq!(late.typed, "abc");
        }
    }

    #[test]
    fn only_the_newest_question_is_told_and_nothing_twice() {
        let found = |typed: &str| FilesFound {
            typed: typed.to_string(),
            matches: Vec::new(),
            coverage: Coverage::Whole,
        };
        let mut model = ProjectFiles {
            question: Some(Question {
                number: 2,
                typed: "ab".to_string(),
                at_most: 5,
            }),
            ..ProjectFiles::default()
        };
        drop(tell(&mut model, 1, found("a")));
        assert_eq!(model.told, None);
        drop(tell(&mut model, 2, found("ab")));
        assert_eq!(model.told, Some(found("ab")));
        model.question = None;
        model.told = None;
        drop(tell(&mut model, 2, found("ab")));
        assert_eq!(model.told, None);
    }

    #[test]
    fn a_long_walk_is_not_repeated_at_once() {
        let ended = Instant::now();
        assert!(still_good(Some((ended, Duration::from_secs(600)))));
        assert!(!still_good(Some((ended, Duration::from_millis(1)))));
        assert!(!still_good(None));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_folder_that_is_not_there_has_no_files() {
        let mut place = Place::of(&[]).await;
        assert!(place.all("a").await.is_empty());
        let prepared = place.prepare("see @a.png").await;
        assert_eq!(prepared.content, Content::from("see @a.png"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_pictures_a_text_names_go_before_it() {
        let mut place = Place::of(&["project/notes.md"]).await;
        write(place.dir.path(), "project/my plan.PNG", &PNG);
        write(place.dir.path(), "project/b.png", &PNG);
        place.find("plan").await;
        let found = place.hear(|found| found.coverage == Coverage::Whole).await;
        assert_eq!(found.matches[0].kind, MatchKind::Picture);

        let picked = &found.matches[0].insert;
        let text = format!("{picked} and (@b.png), again @b.png. @notes.md @you @gone.png");
        let prepared = place.prepare(&text).await;
        assert!(prepared.left_out.is_empty(), "{:?}", prepared.left_out);
        assert_eq!(prepared.content.images().count(), 2);
        let parts = prepared.content.parts();
        assert_eq!(
            parts.last(),
            Some(&crate::messages::ContentPart::Text(text))
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_picture_that_cannot_go_along_is_named_with_the_reason() {
        let place = Place::with(&["project/text.png"], |dir, config| {
            config.keep_out_of(dir.join("project/shut"))
        })
        .await;
        for file in ["project/shut/key.png", "outside.png"] {
            write(place.dir.path(), file, &PNG);
        }
        let huge = std::fs::File::create(place.dir.path().join("project/huge.png")).unwrap();
        let bytes = crate::mention::MAX_PICTURE_BYTES + 1;
        huge.set_len(bytes).unwrap();

        let text = "@text.png @shut/key.png @../outside.png @huge.png @../gone.png";
        let prepared = place.prepare(text).await;
        assert_eq!(
            left_out(&prepared),
            [
                ("text.png", &WhyLeftOut::NotAPicture),
                ("shut/key.png", &WhyLeftOut::OutOfReach),
                ("../outside.png", &WhyLeftOut::OutOfReach),
                ("huge.png", &WhyLeftOut::TooLarge { bytes }),
            ]
        );
        assert_eq!(prepared.content, Content::from(text));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn attached_pictures_go_first_and_get_the_same_checks() {
        let place = Place::with(&[], |dir, config| {
            config.keep_out_of(dir.join("project/shut"))
        })
        .await;
        for file in ["outside.png", "project/in.png"] {
            write(place.dir.path(), file, &PNG);
        }
        write(place.dir.path(), "notes.txt", b"text");
        let at = |name: &str| place.dir.path().join(name);
        let message = PrepareMessage::new("compare with @in.png")
            .attach(Attached::file(at("outside.png")))
            .attach(Attached::bytes("pasted", PNG))
            .attach(Attached::file(at("project/in.png")))
            .attach(Attached::file(at("notes.txt")))
            .attach(Attached::file(at("project")))
            .attach(Attached::bytes("broken", *b"x"));
        let prepared = place.files.ask(message).await.expect("a message");

        let names: Vec<_> = prepared.content.images().map(|i| i.name.clone()).collect();
        let names: Vec<_> = names.iter().flatten().map(String::as_str).collect();
        assert_eq!(
            names,
            ["outside.png", "pasted", "in.png"],
            "the one that is named too goes once, and none with its folders"
        );
        let [notes, folder, broken] = &prepared.left_out[..] else {
            panic!("three are left out: {:?}", prepared.left_out);
        };
        assert_eq!(notes.why, WhyLeftOut::NotAPicture);
        assert_eq!(notes.shown, at("notes.txt").display().to_string());
        assert!(matches!(folder.why, WhyLeftOut::Unreadable { .. }));
        assert_eq!(broken.why, WhyLeftOut::NotAPicture);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_message_that_is_sent_again_has_each_picture_once() {
        let place = Place::with(&[], |_, config| config).await;
        write(place.dir.path(), "project/my plan.png", &PNG);
        let other = [&PNG[..], b"other"].concat();
        let copied = Attached::bytes("copied picture", other);
        let text = "is it in @\"my plan.png\"?";
        let message = PrepareMessage::new(text).attach(copied);
        let sent = place.files.ask(message).await.expect("a message").content;

        // The person takes it back and sends it once more.
        let back = Asked::from(&sent);
        let attached = back.attached();
        assert_eq!(attached.len(), 1);
        let again = |images: Vec<Image>| {
            let message = PrepareMessage::new(text);
            images.into_iter().fold(message, |message, image| {
                message.attach(Attached::Image(image))
            })
        };
        let prepared = place.files.ask(again(attached)).await.expect("a message");
        assert_eq!(prepared.content, sent);

        // From a chat that kept no names, both come back.
        let mut images = back.images.to_vec();
        images.iter_mut().for_each(|image| image.name = None);
        let old = Asked::new(text).with_images(images);
        assert_eq!(old.attached().len(), 2);
        let prepared = place.files.ask(again(old.attached())).await;
        let prepared = prepared.expect("a message");
        let names: Vec<_> = prepared.content.images().map(|i| i.name.clone()).collect();
        assert_eq!(names, vec![Some("copied picture".to_string()); 2]);

        // The file has changed since, so it is another picture.
        write(
            place.dir.path(),
            "project/my plan.png",
            &[&PNG[..], b"new"].concat(),
        );
        let prepared = place.files.ask(again(old.attached())).await;
        assert_eq!(prepared.expect("a message").content.images().count(), 3);

        // A picture from elsewhere has the name of one of the project's.
        write(
            place.dir.path(),
            "my plan.png",
            &[&PNG[..], b"else"].concat(),
        );
        let elsewhere = Attached::file(place.dir.path().join("my plan.png"));
        let message = PrepareMessage::new(text).attach(elsewhere);
        let sent = place.files.ask(message).await.expect("a message").content;
        let attached = Asked::from(&sent).attached();
        assert_eq!(attached.len(), 1);
        assert_eq!(sent.images().next(), attached.first());
        let prepared = place.files.ask(again(attached)).await;
        assert_eq!(prepared.expect("a message").content, sent);
        // Naming the project's twice makes it no second picture.
        let twice = Asked::new(format!("{text} {text}"));
        let twice = twice.with_images(sent.images().cloned().collect::<Vec<_>>());
        assert_eq!(twice.attached().len(), 1);

        let broken = Attached::Image(Image::from_base64("image/tiff", "AAAA"));
        assert_eq!(broken.read(), Err(WhyLeftOut::NotAPicture));
        assert_eq!(broken.shown(), "copied picture");
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_picture_may_be_anywhere_and_its_neighbours_may_not() {
        let place = Place::with(&[], |dir, config| {
            config.keep_out_of(dir.join("project/shut"))
        })
        .await;
        for file in ["my shot.png", "other.png", "project/shut/a.png"] {
            write(place.dir.path(), file, &PNG);
        }
        let at = place.dir.path().display();
        let other = format!("@{at}/other.png");
        let mut text = other.clone();
        for pasted in [
            format!("{at}/my\\ shot.png"),
            format!("{at}/project/shut/a.png"),
        ] {
            let paste = ReadPaste::new(pasted).expect("a path");
            let read = place.files.ask(paste).await.expect("an answer");
            assert_eq!(read.mentions.len(), 1, "{read:?}");
            text = format!("{} {text}", read.mentions[0]);
        }
        let prepared = place.prepare(&text).await;
        assert_eq!(prepared.content.images().count(), 2, "{text}");
        assert_eq!(
            left_out(&prepared),
            [(&other[1..], &WhyLeftOut::OutOfReach)]
        );

        // The name now leads to a file nobody dropped.
        let shot = place.dir.path().join("my shot.png");
        std::fs::remove_file(&shot).unwrap();
        std::os::unix::fs::symlink(place.dir.path().join("other.png"), &shot).unwrap();
        let prepared = place.prepare(&format!("@\"{}\"", shot.display())).await;
        assert_eq!(prepared.content.images().count(), 0);
        assert_eq!(prepared.left_out[0].why, WhyLeftOut::OutOfReach);
    }

    /// The name is the project's, the file is not.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_picture_behind_a_link_is_judged_by_where_the_link_leads() {
        let place = Place::with(&[], |dir, config| {
            config.keep_out_of(dir.join("project/shut"))
        })
        .await;
        for file in ["project/shut/key.png", "outside.png", "project/fine.png"] {
            write(place.dir.path(), file, &PNG);
        }
        for (to, link) in [
            ("project/shut/key.png", "project/a.png"),
            ("outside.png", "project/b.png"),
            ("project/fine.png", "project/c.png"),
        ] {
            let at = |name: &str| place.dir.path().join(name);
            std::os::unix::fs::symlink(at(to), at(link)).unwrap();
        }
        let prepared = place.prepare("@a.png @b.png @c.png").await;
        assert_eq!(
            left_out(&prepared),
            [
                ("a.png", &WhyLeftOut::OutOfReach),
                ("b.png", &WhyLeftOut::OutOfReach),
            ]
        );
        assert_eq!(prepared.content.images().count(), 1);
    }
}
