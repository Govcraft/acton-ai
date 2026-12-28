//! What a tool step asks before it runs and says when it is done.
//!
//! A turn never waits long for this: a copy that is not made in time is
//! given up on, and the tool runs.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::chat::{Changed, Changing, CommandBegins, CommandEnded, Touched};
use super::folder::{Folder, Found};
use crate::tools::MayChange;
use crate::types::TurnId;

/// How long a tool waits for the copy of the file it is about to change.
const LONGEST_WAIT: Duration = Duration::from_secs(2);

/// Keeps the files that one turn changes. Ask
/// [`KeptFiles`](super::KeptFiles) for it with
/// [`KeepTurnFiles`](super::KeepTurnFiles), and hand it to the turn with
/// [`TurnOptions::keep_files`](crate::conversation::TurnOptions::keep_files)
/// or [`PromptBuilder::keep_files`](crate::prompt::PromptBuilder::keep_files).
///
/// The turn counts as running for as long as this or a clone of it is there,
/// and no file is [put back](super::PutBack) meanwhile. So let go of yours
/// once the turn has it.
#[derive(Debug, Clone)]
pub struct TurnFiles {
    /// Asked for its handle each time: it is another one after a restart.
    pub(super) chat: SupervisedChild,
    pub(super) turn: TurnId,
    /// Where the conversation's files are kept, which says how large a file
    /// may be to be looked at.
    pub(super) folder: Folder,
    /// Held for as long as something can still change files for the turn.
    pub(super) _running: Arc<()>,
}

/// Who was first: the copy, which then holds the file as it was, or the
/// tool, which then runs without one. A copy made after the tool began
/// could hold what the tool wrote.
#[derive(Debug, Clone, Default)]
pub(super) struct Race(Arc<AtomicU8>);

impl Race {
    const COPY: u8 = 1;
    const TOOL: u8 = 2;

    fn win(&self, who: u8) -> bool {
        self.0
            .compare_exchange(0, who, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    /// Called with the file's bytes in hand. `false` when the tool did not
    /// wait for them.
    pub(super) fn copied(&self) -> bool {
        self.win(Self::COPY)
    }

    pub(super) fn gave_up(&self) {
        self.win(Self::TOOL);
    }
}

/// A call that runs, and what is to be said once it is over.
pub(crate) struct Running<'a> {
    files: &'a TurnFiles,
    may: Told,
}

enum Told {
    Nothing,
    File(PathBuf),
    Command(Vec<(PathBuf, Found)>),
}

impl TurnFiles {
    /// Keeps what a call that is about to run may change.
    pub(crate) async fn before(&self, may: MayChange) -> Running<'_> {
        let turn = self.turn.clone();
        let may = match may {
            MayChange::Nothing => Told::Nothing,
            MayChange::File(path) => {
                let race = Race::default();
                let changing = Changing {
                    turn,
                    path: path.clone(),
                    race: race.clone(),
                };
                if self.ask(changing).await.is_none() {
                    race.gave_up();
                    tracing::warn!(path = %path.display(), "a file is changed without a copy");
                }
                Told::File(path)
            }
            MayChange::Anything => {
                let begun = self.ask(CommandBegins { turn }).await;
                // Without an answer nothing can be said to be the command's.
                Told::Command(begun.map(|begun| begun.as_left).unwrap_or_default())
            }
        };
        Running { files: self, may }
    }

    /// Asks the actor. `None` when it is gone or takes too long.
    async fn ask<R: Request>(&self, message: R) -> Option<R::Response>
    where
        R::Response: Clone,
    {
        let chat = self.chat.current()?;
        chat.ask_with_timeout(message, LONGEST_WAIT).await.ok()
    }

    /// Tells the actor, unless it is gone. Its mailbox can be full.
    async fn tell(&self, message: impl ActonMessage) {
        if let Some(chat) = self.chat.current() {
            let _ = tokio::time::timeout(LONGEST_WAIT, chat.send(message)).await;
        }
    }

    /// Looks at files on a thread that may block. `None` when it takes too
    /// long.
    async fn look<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Folder) -> T + Send + 'static,
    ) -> Option<T> {
        let folder = self.folder.clone();
        let looking = tokio::task::spawn_blocking(move || work(&folder));
        let looked = tokio::time::timeout(LONGEST_WAIT, looking).await;
        looked.ok()?.ok()
    }
}

impl Running<'_> {
    /// Looks at what the call left, and says that it is over. The turn goes
    /// on only after the look, so that what somebody else writes from then
    /// on is not taken for the call's.
    pub(crate) async fn after(self) {
        let Self { files, may } = self;
        let turn = files.turn.clone();
        match may {
            Told::Nothing => {}
            Told::File(path) => {
                let at = path.clone();
                let now = files.look(move |folder| folder.look(&at)).await;
                files.tell(Changed { turn, path, now }).await;
            }
            Told::Command(as_left) if as_left.is_empty() => {}
            Told::Command(as_left) => {
                // What it changed counts as somebody else's when the look
                // takes too long.
                let touched = files.look(move |folder| touched(folder, as_left)).await;
                let touched = touched.unwrap_or_default();
                if !touched.is_empty() {
                    files.tell(CommandEnded { turn, touched }).await;
                }
            }
        }
    }
}

/// The files that are not as they were left before a command.
fn touched(folder: &Folder, as_left: Vec<(PathBuf, Found)>) -> Vec<Touched> {
    let looked = as_left.into_iter().map(|(path, was)| Touched {
        now: folder.look(&path),
        path,
        was,
    });
    looked.filter(|one| !one.now.same_as(&one.was)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kept_files::chat::{self, Chat, List};
    use crate::kept_files::folder::Line;
    use crate::kept_files::{ChangesListed, FileNow, NotKept};
    use crate::prelude::ActorHost;
    use crate::types::ConversationId;
    use tokio::sync::Notify;

    #[acton_actor]
    struct Root;

    /// Holds the actor up until it is told to go on.
    #[acton_message]
    struct Stall {
        until: Arc<Notify>,
    }

    #[acton_message]
    struct AskList;

    impl Request for AskList {
        type Response = ChangesListed;
    }

    /// A turn that runs, and the actor that keeps its files.
    struct Fixture {
        place: tempfile::TempDir,
        files: TurnFiles,
        actor: ActorHandle,
        _host: ActorHost,
    }

    impl Fixture {
        async fn new() -> Self {
            let place = tempfile::tempdir().expect("a scratch folder");
            let (host, runtime) = ActorHost::launch().await.expect("the actors start");
            let mut app = runtime.clone();
            let root = app.new_supervisor::<Root>(SupervisionStrategy::OneForOne);
            let root = root.start().await;
            let config =
                ActorConfig::for_supervised_child("chat", root.clone(), Some(runtime.broker()));
            let folder = Folder::new(place.path().join("kept"), 1024);
            let (conversation, at) = (ConversationId::new(), folder.clone());
            let chat = root
                .supervise_with::<Chat, _>(&runtime, config.expect("a child"), move |chat| {
                    chat::configure(chat, &conversation, &at);
                    chat.mutate_on::<Stall>(|_, ctx| {
                        let until = ctx.message().until.clone();
                        Reply::pending(async move { until.notified().await })
                    });
                    chat.mutate_on::<AskList>(|actor, ctx| {
                        let asked = ctx.reply_envelope();
                        let this = actor.handle().clone();
                        Reply::pending(async move { this.send(List { asked }).await })
                    });
                })
                .await
                .expect("it starts");
            let turn = TurnId::new();
            let began = Line::Began {
                turn: turn.clone(),
                going_back: false,
                before: None,
            };
            folder.add(&[began]).expect("it is listed");
            let files = TurnFiles {
                chat,
                turn,
                folder,
                _running: Arc::default(),
            };
            let actor = files.chat.current().expect("it runs");
            Self {
                place,
                files,
                actor,
                _host: host,
            }
        }

        /// Writes `a.txt`, and returns where it is.
        fn put(&self, text: &str) -> PathBuf {
            let file = self.place.path().join("a.txt");
            std::fs::write(&file, text).expect("it is written");
            file
        }

        /// Has the actor do nothing until it is told to go on.
        async fn stall(&self) -> Arc<Notify> {
            let until = Arc::new(Notify::new());
            let stall = Stall {
                until: until.clone(),
            };
            self.actor.send(stall).await;
            until
        }

        /// How the only file on the list is now.
        async fn now(&self) -> FileNow {
            let listed = self.actor.ask(AskList).await.expect("an answer").result;
            listed.expect("it is listed")[0].files[0].now
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_late_copy_never_holds_what_the_tool_wrote() {
        let fixture = Fixture::new().await;
        let file = fixture.put("before");
        let until = fixture.stall().await;

        let asked = std::time::Instant::now();
        let running = fixture.files.before(MayChange::File(file)).await;
        let waited = asked.elapsed();
        fixture.put("after");
        until.notify_one();
        running.after().await;

        assert!(waited < LONGEST_WAIT * 2, "{waited:?}");
        assert_eq!(fixture.now().await, FileNow::NotKept(NotKept::TooSlow));
        assert!(fixture.files.folder.contents().is_empty());
    }

    /// The actor can be behind. What a person writes before it has heard of
    /// the tool's change is theirs all the same.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_edit_right_after_a_tool_wrote_is_not_taken_for_the_tools() {
        let fixture = Fixture::new().await;
        let file = fixture.put("before");
        let running = fixture.files.before(MayChange::File(file)).await;
        fixture.put("the tool's");

        let until = fixture.stall().await;
        running.after().await;
        fixture.put("the person's");
        until.notify_one();

        assert_eq!(fixture.now().await, FileNow::ChangedSince);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_edit_right_after_a_command_is_not_taken_for_the_commands() {
        let fixture = Fixture::new().await;
        let file = fixture.put("before");
        let running = fixture.files.before(MayChange::File(file)).await;
        fixture.put("the tool's");
        running.after().await;
        let running = fixture.files.before(MayChange::Anything).await;
        fixture.put("the command's");

        let until = fixture.stall().await;
        running.after().await;
        fixture.put("the person's");
        until.notify_one();

        assert_eq!(fixture.now().await, FileNow::ChangedSince);
        fixture.put("the command's");
        assert_eq!(fixture.now().await, FileNow::CommandToo);
    }

    /// Nobody knows then how the tool left the file, so it goes back only
    /// when the person names it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_file_that_was_not_looked_at_in_time_counts_as_changed_since() {
        let fixture = Fixture::new().await;
        let path = fixture.put("before");
        let running = fixture.files.before(MayChange::File(path.clone())).await;
        fixture.put("the tool's");
        drop(running);
        let turn = fixture.files.turn.clone();
        let now = None;
        fixture.files.tell(Changed { turn, path, now }).await;

        assert_eq!(fixture.now().await, FileNow::ChangedSince);
    }
}
