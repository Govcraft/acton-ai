//! What a tool step asks before it runs and says when it is done.
//!
//! A turn never waits long for this: a copy that is not made in time is
//! given up on, and the tool runs.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::chat::{Changed, Changing, CommandBegins, CommandEnded};
use super::folder::Found;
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
}

impl Running<'_> {
    /// Says that the call is over.
    pub(crate) async fn after(self) {
        let turn = self.files.turn.clone();
        let Some(chat) = self.files.chat.current() else {
            return;
        };
        let said = async {
            match self.may {
                Told::Nothing => {}
                Told::File(path) => chat.send(Changed { turn, path }).await,
                Told::Command(as_left) if as_left.is_empty() => {}
                Told::Command(as_left) => chat.send(CommandEnded { turn, as_left }).await,
            }
        };
        // Its mailbox can be full.
        let _ = tokio::time::timeout(LONGEST_WAIT, said).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kept_files::chat::{self, Chat, List};
    use crate::kept_files::folder::Folder;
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_late_copy_never_holds_what_the_tool_wrote() {
        let place = tempfile::tempdir().expect("a scratch folder");
        let file = place.path().join("a.txt");
        std::fs::write(&file, "before").expect("it is written");
        let (_host, runtime) = ActorHost::launch().await.expect("the actors start");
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
        let began = super::super::folder::Line::Began {
            turn: turn.clone(),
            going_back: false,
        };
        folder.add(&[began]).expect("it is listed");
        let running = Arc::default();
        let files = TurnFiles {
            chat,
            turn,
            _running: running,
        };
        let actor = files.chat.current().expect("it runs");
        let until = Arc::new(Notify::new());
        actor
            .send(Stall {
                until: until.clone(),
            })
            .await;

        let asked = std::time::Instant::now();
        let running = files.before(MayChange::File(file.clone())).await;
        let waited = asked.elapsed();
        std::fs::write(&file, "after").expect("the tool writes");
        until.notify_one();
        running.after().await;

        assert!(waited < LONGEST_WAIT * 2, "{waited:?}");
        let listed = actor.ask(AskList).await.expect("an answer").result;
        let listed = listed.expect("it is listed");
        assert_eq!(listed[0].files[0].now, FileNow::NotKept(NotKept::TooSlow));
        assert!(folder.contents().is_empty());
    }
}
