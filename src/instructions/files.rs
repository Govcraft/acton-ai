//! The actor that owns which instruction files one chat uses.
//!
//! A project's `AGENTS.md` comes from whoever wrote the project, and its text
//! goes to the model with every message. So a front end can show such a file
//! first and ask. [`InstructionFiles`] does all of that but the showing: it
//! finds the files, knows what the person answered about each, and looks at
//! them again before each message, so that a file which has changed is not
//! used until the person has seen the change. The person's own file is
//! theirs and needs no answer.
//!
//! It never waits in a handler. A look at the files is work beside the
//! mailbox: it reads them, asks the [`Agreements`](crate::agreements::Agreements)
//! actor about each, and comes back as one message. Keeping an answer is too.
//! Whoever asks gets the reply when a look has come back that began after the
//! question.
//!
//! Everything here is data. How the question looks is the front end's.
//!
//! The front end says where the answers are kept, and has to keep that file
//! out of reach of the model's tools. A tool that can write there could
//! answer in the person's place.
//!
//! ```rust,ignore
//! let agreements = Agreements::spawn(&mut runtime, &answers_file).await;
//! let config = InstructionFilesConfig::new(agreements)
//!     .for_folder(&folder)
//!     .with_own_file(home.join(".agents/AGENTS.md"))
//!     .showing_to(&panel);
//! let files = InstructionFiles::start(&mut runtime, config).await;
//!
//! // Before each message. With no answer in time, no file is used.
//! let wait = Duration::from_secs(2);
//! let given = files.ask_with_timeout(InForceNow, wait).await;
//! let given = given.map(|said| said.in_force).unwrap_or_default();
//! if !given.news.is_empty() {
//!     tell_the_person(&given.news);
//!     files.send(LeftOutTold { news: given.news.clone() }).await;
//! }
//! conversation.set_system_prompt(given.after("Be brief.")).await;
//! let options = TurnOptions::new().context_sources(given.sources);
//! ```

use super::state::{
    Effect, Event, Found, InForce, InstructionsState, InstructionsView, LeftOutNews, NotKept,
};
use super::{AgentInstructions, InstructionScope};
use crate::agreements::{Answer, CheckAgreement, FileShown, RecordAnswer};
use acton_reactive::prelude::runtime::sync::{watch, CancellationToken};
use acton_reactive::prelude::*;
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

/// How long the keeper of answers gets. It reads a small file, so this passes
/// only when it has stopped.
const ANSWER_DEADLINE: Duration = Duration::from_secs(2);

// =============================================================================
// Messages
// =============================================================================

/// Request for what the model is to be given with a message that is sent now.
///
/// The files are read for it, so give it a limit such as two seconds, and
/// send the message without any file when nothing comes back.
#[acton_message]
pub struct InForceNow;

/// Reply to [`InForceNow`].
#[acton_message]
pub struct InForceSaid {
    /// The files in force, as they are on disk.
    pub in_force: InForce,
}

impl Request for InForceNow {
    type Response = InForceSaid;
}

/// Request for what the model is to be given, once the files the person is
/// asked about are not these any more: they have answered about one, put it
/// off, or it has changed.
///
/// [`InForce::waiting`] names the files that wait. Where others wait already,
/// the reply comes at once. The person takes as long as they like, so give
/// this no short limit. The files are not read for it: ask [`InForceNow`]
/// before you use them.
#[acton_message]
pub struct OnceOthersWait {
    /// The files that waited when the asker last heard.
    pub than: Vec<FileShown>,
}

impl Request for OnceOthersWait {
    type Response = InForceSaid;
}

/// Request for the files as they are now, with where each stands.
#[acton_message]
pub struct LookNow;

/// Reply to [`LookNow`].
#[acton_message]
pub struct LookedNow {
    /// The files.
    pub view: InstructionsView,
}

impl Request for LookNow {
    type Response = LookedNow;
}

/// Request to keep what the person said about a file they were shown.
///
/// Send it on the person's behalf only. No tool a model is given sends it.
#[acton_message]
pub struct AnswerAbout {
    /// The file, as they were shown it.
    pub shown: FileShown,
    /// What they said.
    pub answer: Answer,
}

/// Reply to [`AnswerAbout`].
#[acton_message]
pub struct AnswerTaken {
    /// The files with the answer in it, or why the answer is not kept.
    pub result: Result<InstructionsView, AnswerError>,
}

impl Request for AnswerAbout {
    type Response = AnswerTaken;
}

/// The person wants to be asked again about a file they left out or
/// [put off](DecideLater). One they left out then has
/// [`Standing::Again`](super::Standing::Again), and stays out until they say
/// otherwise.
#[acton_message]
pub struct AskAgain {
    /// The file.
    pub shown: FileShown,
}

/// The person wants to decide about a file later. It stays out, and this
/// chat does not ask about it again until it changes, they answer, or they
/// want to be [asked again](AskAgain). The next chat asks.
///
/// A file they answered about before stays as they answered.
#[acton_message]
pub struct DecideLater {
    /// The file, as they were shown it.
    pub shown: FileShown,
}

/// The person was told of files that cannot be used, so that it is not
/// [news](InForce::news) any more.
///
/// It is news again when a file that was fine for a time cannot be used once
/// more, or for another reason.
#[acton_message]
pub struct LeftOutTold {
    /// What they were told.
    pub news: LeftOutNews,
}

/// The files, or where one stands, are not as they were. Sent to the actors
/// named with [`InstructionFilesConfig::showing_to`], after the first look
/// and after each change.
#[acton_message]
pub struct InstructionsChanged {
    /// The files as they stand now.
    pub view: InstructionsView,
}

/// An answer about a file that was not kept. The file is not used.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnswerError {
    /// The file is gone, or no longer what the person was shown.
    NotAsShown,
    /// The answer could not be written down.
    NotKept {
        /// What went wrong.
        reason: String,
    },
}

impl fmt::Display for AnswerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAsShown => f.write_str("the file is not what was shown any more"),
            Self::NotKept { reason } => write!(f, "the answer was not kept: {reason}"),
        }
    }
}

impl std::error::Error for AnswerError {}

// =============================================================================
// The actor
// =============================================================================

/// Which chat an [`InstructionFiles`] is for.
#[derive(Clone, Debug)]
pub struct InstructionFilesConfig {
    agreements: ActorHandle,
    folder: Option<PathBuf>,
    own: Option<PathBuf>,
    listeners: Vec<ActorHandle>,
    feed: Option<watch::Sender<InstructionsView>>,
}

impl InstructionFilesConfig {
    /// A chat for which `agreements`, an
    /// [`Agreements`](crate::agreements::Agreements) actor, keeps the
    /// person's answers.
    #[must_use]
    pub const fn new(agreements: ActorHandle) -> Self {
        Self {
            agreements,
            folder: None,
            own: None,
            listeners: Vec::new(),
            feed: None,
        }
    }

    /// The folder the chat's tools work in. The project it is in has the
    /// files. Without one there is no project.
    #[must_use]
    pub fn for_folder(mut self, folder: impl Into<PathBuf>) -> Self {
        self.folder = Some(folder.into());
        self
    }

    /// The person's own file, `~/.agents/AGENTS.md` by custom. It is used
    /// without an answer.
    #[must_use]
    pub fn with_own_file(mut self, file: impl Into<PathBuf>) -> Self {
        self.own = Some(file.into());
        self
    }

    /// Sends `listener` an [`InstructionsChanged`] after the first look and
    /// after each change. Call it once for each listener.
    #[must_use]
    pub fn showing_to(mut self, listener: &ActorHandle) -> Self {
        self.listeners.push(listener.clone());
        self
    }

    /// Puts the files in `feed` too, for a window that reads them from
    /// outside the actors.
    #[must_use]
    pub fn publishing_to(mut self, feed: watch::Sender<InstructionsView>) -> Self {
        self.feed = Some(feed);
        self
    }
}

/// The instruction files of one chat. See the
/// [module documentation](crate::instructions).
#[acton_actor]
pub struct InstructionFiles {
    /// Set before the actor starts.
    chat: Option<InstructionFilesConfig>,
    state: InstructionsState,
    /// What was last shown.
    shown: InstructionsView,
    /// Who waits for a look, each with the number of the first that will do.
    waiting: Vec<(u64, Asker)>,
    /// Who waits to hear what became of an answer, by ticket.
    answering: HashMap<u64, OutboundEnvelope>,
    last_ticket: u64,
    /// Who waits until the person is asked about other files than these.
    until_others: Vec<(Vec<FileShown>, OutboundEnvelope)>,
    /// Says to the looks under way that the actor is stopping.
    stopping: CancellationToken,
}

#[derive(Debug, Clone)]
enum Asker {
    InForce(OutboundEnvelope),
    View(OutboundEnvelope),
    Answer(OutboundEnvelope),
}

/// The first look, when the actor starts.
#[acton_message]
struct LookFirst;

/// What a look found.
#[acton_message]
struct Looked {
    look: u64,
    found: Result<Found, Arc<str>>,
}

/// Whether an answer is kept.
#[acton_message]
struct AnswerKept {
    kept: Result<(), Arc<str>>,
}

impl InstructionFiles {
    /// Starts the actor. It looks at the files at once, so that the person
    /// can be asked before they write anything.
    pub async fn start(runtime: &mut ActorRuntime, config: InstructionFilesConfig) -> ActorHandle {
        let mut builder = runtime.new_actor::<Self>();
        Self::configure(&mut builder, &config);
        builder.start().await
    }

    /// Sets up an actor that somebody else starts, such as a supervisor:
    ///
    /// ```rust,ignore
    /// supervisor
    ///     .supervise_with(&runtime, actor_config, move |files| {
    ///         InstructionFiles::configure(files, &config);
    ///     })
    ///     .await?;
    /// ```
    ///
    /// The files and the answers are both on disk. What the person put off
    /// and what they were told is not, so after a restart they are asked and
    /// told once more.
    pub fn configure(files: &mut ManagedActor<Idle, Self>, config: &InstructionFilesConfig) {
        files.model.chat = Some(config.clone());

        files.mutate_on::<LookFirst>(|actor, _| advance(actor, Event::LookWanted));
        files.mutate_on::<InForceNow>(|actor, ctx| {
            let asker = Asker::InForce(ctx.reply_envelope());
            look_for(actor, asker)
        });
        files.mutate_on::<OnceOthersWait>(|actor, ctx| {
            let than = ctx.message().than.clone();
            let asker = ctx.reply_envelope();
            actor.model.until_others.push((than, asker));
            tell_who_waits(actor)
        });
        files.mutate_on::<LookNow>(|actor, ctx| {
            let asker = Asker::View(ctx.reply_envelope());
            look_for(actor, asker)
        });
        files.mutate_on::<AnswerAbout>(|actor, ctx| {
            let AnswerAbout { shown, answer } = ctx.message().clone();
            let model = &mut actor.model;
            model.last_ticket += 1;
            let ticket = model.last_ticket;
            model.answering.insert(ticket, ctx.reply_envelope());
            let answered = Event::Answered {
                ticket,
                shown,
                answer,
            };
            advance(actor, answered)
        });
        files.mutate_on::<AskAgain>(|actor, ctx| {
            advance(actor, Event::AskAgain(ctx.message().shown.clone()))
        });
        files.mutate_on::<DecideLater>(|actor, ctx| {
            advance(actor, Event::PutOff(ctx.message().shown.clone()))
        });
        files.mutate_on::<LeftOutTold>(|actor, ctx| {
            advance(actor, Event::Told(ctx.message().news.clone()))
        });
        files.mutate_on::<Looked>(|actor, ctx| {
            let Looked { look, found } = ctx.message().clone();
            advance(actor, Event::Looked { look, found })
        });
        files.mutate_on::<AnswerKept>(|actor, ctx| {
            advance(actor, Event::Kept(ctx.message().kept.clone()))
        });

        files.before_stop(|actor| {
            actor.model.stopping.cancel();
            Reply::ready()
        });
        files.after_start(|actor| {
            let me = actor.handle().clone();
            Reply::pending(async move { me.send(LookFirst).await })
        });
    }
}

/// What a handler does before the next message: telling whom it concerns.
type Told = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

/// Has the files looked at for `asker`.
fn look_for(actor: &mut ManagedActor<Started, InstructionFiles>, asker: Asker) -> Told {
    let look = actor.model.state.latest_asked() + 1;
    actor.model.waiting.push((look, asker));
    advance(actor, Event::LookWanted)
}

/// Feeds one event to the state, starts what it calls for, and tells
/// everyone it concerns.
fn advance(actor: &mut ManagedActor<Started, InstructionFiles>, event: Event) -> Told {
    let mut refused = Vec::new();
    for effect in actor.model.state.apply(event) {
        match effect {
            Effect::Look(look) => start_look(actor, look),
            Effect::Keep { shown, answer } => start_keeping(actor, shown, answer),
            Effect::ToldKept { tickets, from } => {
                for ticket in tickets {
                    if let Some(asker) = actor.model.answering.remove(&ticket) {
                        actor.model.waiting.push((from, Asker::Answer(asker)));
                    }
                }
            }
            Effect::ToldNotKept { tickets, why } => {
                let error = match why {
                    NotKept::NotAsShown => AnswerError::NotAsShown,
                    NotKept::Failed(reason) => AnswerError::NotKept {
                        reason: reason.to_string(),
                    },
                };
                for ticket in tickets {
                    if let Some(asker) = actor.model.answering.remove(&ticket) {
                        refused.push((asker, error.clone()));
                    }
                }
            }
        }
    }

    let model = &mut actor.model;
    let taken = model.state.latest_taken();
    let (answered, waiting) = std::mem::take(&mut model.waiting)
        .into_iter()
        .partition::<Vec<_>, _>(|(look, _)| *look <= taken);
    model.waiting = waiting;

    let view = model.state.view();
    let mut listeners = Vec::new();
    // Before the first look there is nothing to show.
    if view.looked && view != model.shown {
        model.shown = view.clone();
        if let Some(chat) = &model.chat {
            listeners.clone_from(&chat.listeners);
            if let Some(feed) = &chat.feed {
                feed.send_replace(view.clone());
            }
        }
    }
    let in_force = (!answered.is_empty()).then(|| model.state.in_force());
    let others_wait = tell_who_waits(actor);

    Reply::pending(async move {
        others_wait.await;
        for (asker, error) in refused {
            asker.send(AnswerTaken { result: Err(error) }).await;
        }
        for (_, asker) in answered {
            let view = view.clone();
            match asker {
                Asker::InForce(asker) => {
                    let in_force = in_force.clone().unwrap_or_default();
                    asker.send(InForceSaid { in_force }).await;
                }
                Asker::View(asker) => asker.send(LookedNow { view }).await,
                Asker::Answer(asker) => asker.send(AnswerTaken { result: Ok(view) }).await,
            }
        }
        for listener in listeners {
            listener
                .send(InstructionsChanged { view: view.clone() })
                .await;
        }
    })
}

/// Answers those who waited until the person is asked about other files.
fn tell_who_waits(actor: &mut ManagedActor<Started, InstructionFiles>) -> Told {
    let model = &mut actor.model;
    // Before the first look nobody knows which files there are.
    if model.until_others.is_empty() || model.state.latest_taken() == 0 {
        return Reply::ready();
    }
    let in_force = model.state.in_force();
    let (same, others) = std::mem::take(&mut model.until_others)
        .into_iter()
        .partition(|(than, _)| *than == in_force.waiting);
    model.until_others = same;
    let others: Vec<_> = others;
    Reply::pending(async move {
        for (_, asker) in others {
            let in_force = in_force.clone();
            asker.send(InForceSaid { in_force }).await;
        }
    })
}

// =============================================================================
// Work beside the mailbox
// =============================================================================

/// Looks at the files and sends back what it found. The actor's stop waits
/// for its work, so a look gives up as soon as the actor is stopping.
fn start_look(actor: &ManagedActor<Started, InstructionFiles>, look: u64) {
    let Some(chat) = actor.model.chat.clone() else {
        return;
    };
    let stopping = actor.model.stopping.clone();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        tokio::select! {
            found = look_at(chat) => me.send(Looked { look, found }).await,
            () = stopping.cancelled() => {}
        }
    });
}

/// Reads the files, and what the person said about each of the project's.
async fn look_at(chat: InstructionFilesConfig) -> Result<Found, Arc<str>> {
    let InstructionFilesConfig {
        agreements,
        folder,
        own,
        ..
    } = chat;
    let read = runtime::task::spawn_blocking(move || {
        AgentInstructions::for_chat(folder.as_deref(), own.as_deref())
    });
    let read = read
        .await
        .map_err(|error| Arc::from(error.to_string()))?
        .map_err(|error| Arc::from(error.to_string()))?;
    let files: Vec<FileShown> = read
        .iter()
        .flat_map(AgentInstructions::layers)
        .filter(|layer| layer.scope == InstructionScope::Project)
        .map(FileShown::from)
        .collect();
    // All at once: one after the other, each would wait for its own batch of
    // the agreements' mailbox.
    let answers = files.into_iter().map(|shown| async {
        let question = CheckAgreement {
            shown: shown.clone(),
        };
        let answer = match agreements.ask_with_timeout(question, ANSWER_DEADLINE).await {
            Ok(checked) => checked.result.map_err(|error| Arc::from(error.to_string())),
            Err(error) => Err(Arc::from(error.to_string())),
        };
        (shown, answer)
    });
    let said = futures::future::join_all(answers).await;
    Ok(Found { read, said })
}

/// Has the person's answer kept and says whether it is.
fn start_keeping(
    actor: &ManagedActor<Started, InstructionFiles>,
    shown: FileShown,
    answer: Answer,
) {
    let Some(chat) = &actor.model.chat else {
        return;
    };
    let agreements = chat.agreements.clone();
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let answer = RecordAnswer { shown, answer };
        let kept = match agreements.ask_with_timeout(answer, ANSWER_DEADLINE).await {
            Ok(recorded) => recorded
                .result
                .map_err(|error| Arc::from(error.to_string())),
            Err(error) => Err(Arc::from(error.to_string())),
        };
        me.send(AnswerKept { kept }).await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::agreements::Agreements;
    use crate::instructions::Standing;

    /// A project with an `AGENTS.md`, a file of the person's own, and a
    /// place for the answers that is outside both.
    struct Place {
        _host: ActorHost,
        runtime: ActorRuntime,
        folder: tempfile::TempDir,
        agreements: ActorHandle,
    }

    async fn place(theirs: &str) -> Place {
        let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        std::fs::create_dir_all(folder.path().join("project/.git")).expect("a project");
        std::fs::write(folder.path().join("own.md"), "Mine.").expect("a file");
        let answers = folder.path().join("answers.jsonl");
        let agreements = Agreements::spawn(&mut runtime, answers).await;
        let place = Place {
            _host: host,
            runtime,
            folder,
            agreements,
        };
        place.write(theirs);
        place
    }

    impl Place {
        fn write(&self, theirs: &str) {
            let file = self.folder.path().join("project/AGENTS.md");
            std::fs::write(file, theirs).expect("a file");
        }

        async fn start(&mut self) -> ActorHandle {
            let config = self.config();
            InstructionFiles::start(&mut self.runtime, config).await
        }

        fn config(&self) -> InstructionFilesConfig {
            InstructionFilesConfig::new(self.agreements.clone())
                .for_folder(self.folder.path().join("project"))
                .with_own_file(self.folder.path().join("own.md"))
        }
    }

    async fn in_force(files: &ActorHandle) -> InForce {
        files.ask(InForceNow).await.expect("an answer").in_force
    }

    async fn look(files: &ActorHandle) -> InstructionsView {
        files.ask(LookNow).await.expect("an answer").view
    }

    async fn say(
        files: &ActorHandle,
        shown: &FileShown,
        answer: Answer,
    ) -> Result<InstructionsView, AnswerError> {
        let shown = shown.clone();
        let taken = files.ask(AnswerAbout { shown, answer }).await;
        taken.expect("an answer").result
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_projects_file_is_used_once_agreed_to_and_until_it_changes() {
        let mut place = place("Theirs.").await;
        let files = place.start().await;

        let before = in_force(&files).await;
        assert!(!before.fragment.contains("Theirs."));
        assert!(before.after("Base.").starts_with("Base.\n\n"));
        assert!(before.fragment.contains("Mine."));
        assert_eq!(before.waiting.len(), 1);

        let view = say(&files, &before.waiting[0], Answer::Use).await;
        let view = view.expect("the answer is kept");
        assert_eq!(view.files[0].standing, Standing::Answered(Answer::Use));
        let agreed = in_force(&files).await;
        assert!(agreed.fragment.contains("Theirs."));
        assert_eq!(agreed.sources.len(), 2);
        assert!(agreed.waiting.is_empty());

        // Nobody told the actor. It looks before each message.
        place.write("Theirs, and more.");
        let changed = in_force(&files).await;
        assert!(!changed.fragment.contains("Theirs"));
        let was = Standing::Changed { was: Answer::Use };
        assert_eq!(look(&files).await.files[0].standing, was);

        // Another chat knows the answers too.
        place.write("Theirs.");
        let next = place.start().await;
        assert!(in_force(&next).await.fragment.contains("Theirs."));
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_answer_that_is_not_kept_says_why_and_the_file_stays_out() {
        let mut place = place("Theirs.").await;
        let files = place.start().await;
        let shown = look(&files).await.files[0].shown.clone();

        let of_old = FileShown::new(&shown.path, "Before.");
        let error = say(&files, &of_old, Answer::Use).await.expect_err("gone");
        assert_eq!(error, AnswerError::NotAsShown);

        place.agreements.stop().await.expect("it stops");
        let error = say(&files, &shown, Answer::Use).await.expect_err("nobody");
        assert!(matches!(error, AnswerError::NotKept { .. }), "{error}");
        let given = in_force(&files).await;
        assert!(!given.fragment.contains("Theirs."));
        assert!(given.fragment.contains("Mine."));
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn answers_given_at_once_are_all_kept_and_all_told() {
        let mut place = place("Outer.").await;
        let inner = place.folder.path().join("project/app");
        std::fs::create_dir(&inner).expect("a folder");
        std::fs::write(inner.join("AGENTS.md"), "Inner.").expect("a file");
        let config = place.config().for_folder(&inner);
        let files = InstructionFiles::start(&mut place.runtime, config).await;
        let view = look(&files).await;

        let (outer, inner, again) = tokio::join!(
            say(&files, &view.files[0].shown, Answer::Use),
            say(&files, &view.files[1].shown, Answer::Use),
            say(&files, &view.files[1].shown, Answer::Use),
        );

        // The first may be told before the others are given, so each is only
        // sure to show the file it is about.
        for (told, file) in [(outer, 0), (inner, 1), (again, 1)] {
            let told = told.expect("it is kept");
            let standing = &told.files[file].standing;
            assert_eq!(*standing, Standing::Answered(Answer::Use), "{told:?}");
        }
        let given = in_force(&files).await;
        assert!(given.fragment.contains("Outer.") && given.fragment.contains("Inner."));
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[acton_actor]
    struct Panel {
        shown: Vec<InstructionsView>,
    }

    #[acton_message]
    struct Shown;

    #[acton_message]
    struct ShownSoFar(Vec<InstructionsView>);

    impl Request for Shown {
        type Response = ShownSoFar;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_front_end_hears_of_changes_and_of_nothing_else() {
        let mut place = place("Theirs.").await;
        let mut panel = place.runtime.new_actor::<Panel>();
        panel.mutate_on_sync::<InstructionsChanged>(|actor, ctx| {
            actor.model.shown.push(ctx.message().view.clone());
        });
        panel.act_on::<Shown>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let shown = ShownSoFar(actor.model.shown.clone());
            Reply::pending(async move { reply.send(shown).await })
        });
        let panel = panel.start().await;
        let (feed, window) = watch::channel(InstructionsView::default());
        let config = place.config().showing_to(&panel).publishing_to(feed);
        let files = InstructionFiles::start(&mut place.runtime, config).await;

        // Two looks at the same files are one piece of news. The second
        // question is answered after the panel was told of the first look.
        look(&files).await;
        let view = look(&files).await;
        let shown = panel.ask(Shown).await.expect("an answer").0;
        assert_eq!(shown, std::slice::from_ref(&view));
        assert_eq!(*window.borrow(), view);

        say(&files, &view.files[0].shown, Answer::LeaveOut)
            .await
            .expect("it is kept");
        let shown = view.files[0].shown.clone();
        files.send(AskAgain { shown }).await;
        let view = look(&files).await;
        assert_eq!(view.next().map(|f| f.standing), Some(Standing::Again));
        let shown = panel.ask(Shown).await.expect("an answer").0;
        assert_eq!(shown.last(), Some(&view));
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn deciding_later_and_what_was_told_count_for_the_next_message() {
        let mut place = place("Theirs.").await;
        let inner = place.folder.path().join("project/app");
        std::fs::create_dir_all(inner.join("AGENTS.md")).expect("a folder in its place");
        let config = place.config().for_folder(&inner);
        let files = InstructionFiles::start(&mut place.runtime, config).await;
        let given = in_force(&files).await;
        assert_eq!((given.waiting.len(), given.news.files.len()), (1, 1));

        let shown = given.waiting[0].clone();
        files.send(DecideLater { shown }).await;
        files.send(LeftOutTold { news: given.news }).await;

        let given = in_force(&files).await;
        assert!(given.waiting.is_empty() && given.news.is_empty());
        // Another chat asks and tells for itself.
        let config = place.config().for_folder(&inner);
        let next = InstructionFiles::start(&mut place.runtime, config).await;
        let given = in_force(&next).await;
        assert_eq!((given.waiting.len(), given.news.files.len()), (1, 1));
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_chat_with_no_folder_and_no_file_is_given_nothing() {
        let mut place = place("Theirs.").await;
        let config = InstructionFilesConfig::new(place.agreements.clone());
        let files = InstructionFiles::start(&mut place.runtime, config).await;

        let given = in_force(&files).await;

        assert_eq!(given, InForce::default());
        assert_eq!(given.after("Base."), "Base.");
        assert!(look(&files).await.looked);
        place.runtime.shutdown_all().await.expect("it stops");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_supervisor_can_run_it() {
        #[acton_actor]
        struct Desk;

        let mut place = place("Theirs.").await;
        let desk = place
            .runtime
            .new_supervisor::<Desk>(SupervisionStrategy::OneForOne)
            .start()
            .await;
        let config = place.config();
        let runtime = place.runtime.clone();
        let child =
            ActorConfig::for_supervised_child("files", desk.clone(), Some(runtime.broker()));
        let files = desk
            .supervise_with::<InstructionFiles, _>(
                &runtime,
                child.expect("a child"),
                move |files: &mut ManagedActor<Idle, InstructionFiles>| {
                    InstructionFiles::configure(files, &config);
                },
            )
            .await
            .expect("it is supervised");

        let files = files.current().expect("it runs");
        assert_eq!(in_force(&files).await.waiting.len(), 1);
        place.runtime.shutdown_all().await.expect("it stops");
    }
}
