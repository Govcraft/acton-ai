//! The other chats the person can change to, and the one they picked.
//!
//! [`OtherChats`] is an actor beside the chat that is open. It lists the
//! saved chats, and opens the one that was picked while the chat before it
//! still goes on: claimed first, then read, then looked at for what the
//! person has to be asked. A chat that cannot be had is found out here, with
//! nothing closed yet, and one they decide against is let go again.
//!
//! Each request carries a number of the asker's, and so does its answer: the
//! person can give one up and ask for another before it is answered.

use std::sync::{Arc, OnceLock};

use acton_reactive::prelude::*;

use crate::cli::commands::chat::Going;
use crate::cli::typed::ChatTyped;
use crate::memory::{ListChats, ListedChat, ReleaseSession};
use crate::session::note::NewPlace;
use crate::session::open::{OpenChat, OpenErrorKind, OpenedChat, STORE_REPLY};

/// Asks for the chats there are. Answered with [`ChatsFound`].
#[acton_message]
pub(crate) struct ListThem {
    pub(crate) asked: u64,
}

/// The chats of the project and those of none.
#[acton_message]
pub(crate) struct ChatsFound {
    pub(crate) asked: u64,
    /// What the project is called.
    pub(crate) project: String,
    /// The chats, or why there is no list.
    pub(crate) result: Result<Vec<ListedChat>, String>,
}

impl Request for ListThem {
    type Response = ChatsFound;
}

/// Asks for what was typed in the project's other chats, to search in it.
/// Answered with [`OthersTyped`].
#[acton_message]
pub(crate) struct ReadOthers {
    pub(crate) asked: u64,
}

/// What was typed in the project's other chats.
#[acton_message]
pub(crate) struct OthersTyped {
    pub(crate) asked: u64,
    /// The chats by name, the one used last first, each with its messages,
    /// the oldest first. A chat that cannot be read is not among them.
    pub(crate) chats: Vec<(String, Vec<String>)>,
}

impl Request for ReadOthers {
    type Response = OthersTyped;
}

/// Which chat the person wants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Another {
    /// One in which nothing was said.
    New,
    /// The one with this name.
    Named(String),
}

/// Opens another chat beside the one that is open. Answered with
/// [`AnotherReady`]. One that was opened before and not taken is let go.
#[acton_message]
pub(crate) struct OpenAnother {
    pub(crate) asked: u64,
    pub(crate) which: Another,
}

/// Another chat is open, or is not.
#[acton_message]
pub(crate) struct AnotherReady {
    pub(crate) asked: u64,
    /// What there is to know of it, or why it is not open, as a sentence.
    pub(crate) result: Result<Ready, String>,
}

impl Request for OpenAnother {
    type Response = AnotherReady;
}

/// A chat that is claimed and read, and could go on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Ready {
    /// The session's name.
    pub(crate) name: String,
    /// Where its next message would take it, when that is somebody new.
    pub(crate) new_place: Option<NewPlace>,
}

/// The person agreed to change to the chat that is open, and to where that
/// goes. Answered with [`Agreed`].
#[acton_message]
pub(crate) struct Agree {
    pub(crate) asked: u64,
}

impl Request for Agree {
    type Response = Agreed;
}

/// What became of the person's yes.
#[acton_message]
pub(crate) struct Agreed {
    pub(crate) asked: u64,
    pub(crate) to: AgreedTo,
}

/// What the person's yes led to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AgreedTo {
    /// The chat can be changed: close the one that is open.
    It,
    /// It would go somewhere else by now, which they have to know first.
    Elsewhere(Ready),
    /// It cannot go on here any more, and was let go of. Why, as a sentence.
    Nothing(String),
}

/// The person stays where they are.
#[acton_message]
pub(crate) struct LetGoOfAnother;

/// Hands over the chat the person agreed to, which stays claimed.
#[acton_message]
pub(crate) struct TakeAnother;

/// Reply to [`TakeAnother`]: the chat, and the new place they agreed to.
#[acton_message]
pub(crate) struct AnotherTaken {
    pub(crate) chat: Option<(OpenedChat, Option<NewPlace>)>,
}

impl Request for TakeAnother {
    type Response = AnotherTaken;
}

/// What the actor needs to open a chat.
#[derive(Debug, Clone)]
pub(crate) struct Finding {
    pub(crate) store: ActorHandle,
    /// The project's key, and what a new chat of it is called.
    pub(crate) project: String,
    pub(crate) name: String,
    /// What a new chat runs under.
    pub(crate) system_prompt: String,
    /// How a chat of this command is sent.
    pub(crate) going: Going,
}

/// A chat that was opened, and what the person was told of it.
#[derive(Debug)]
struct Held {
    chat: OpenedChat,
    ready: Ready,
    /// Whether they agreed to it.
    agreed: bool,
}

/// Where a handler leaves the chat it opened. The actor takes its next
/// message only once that is done.
type Slot = Arc<OnceLock<Held>>;

/// The most other chats that are searched.
const CHATS_SEARCHED: usize = 50;

/// The actor. See the [module](self).
#[acton_actor(no_default)]
#[derive(Default)]
pub(crate) struct OtherChats {
    finding: Option<Finding>,
    /// Who keeps what is typed, when that is kept.
    typed: Option<ChatTyped>,
    opened: Slot,
}

impl OtherChats {
    /// Starts it. It has no chat open.
    pub(crate) async fn start(
        runtime: &mut ActorRuntime,
        finding: Finding,
        typed: Option<ChatTyped>,
    ) -> ActorHandle {
        let mut actor = runtime.new_actor::<Self>();
        actor.model.finding = Some(finding);
        actor.model.typed = typed;
        // It changes nothing, so nothing waits for it.
        actor.act_on::<ReadOthers>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let asked = ctx.message().asked;
            let from = actor.model.finding.clone().zip(actor.model.typed.clone());
            Reply::pending(async move {
                let chats = match from {
                    Some((finding, typed)) => finding.typed_in_others(&typed).await,
                    None => Vec::new(),
                };
                reply.send(OthersTyped { asked, chats }).await;
            })
        });
        actor.mutate_on::<ListThem>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let asked = ctx.message().asked;
            let finding = actor.model.finding.clone();
            Reply::pending(async move {
                let Some(finding) = finding else { return };
                let result = finding.list().await;
                let project = finding.name;
                let found = ChatsFound {
                    asked,
                    project,
                    result,
                };
                reply.send(found).await;
            })
        });
        actor.mutate_on::<OpenAnother>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let OpenAnother { asked, which } = ctx.message().clone();
            let before = actor.model.take();
            let slot = Slot::clone(&actor.model.opened);
            let finding = actor.model.finding.clone();
            Reply::pending(async move {
                let Some(finding) = finding else { return };
                finding.let_go(before).await;
                let result = finding.open(which).await.map(|(chat, ready)| {
                    // The slot was made empty for this one alone.
                    let _ = slot.set(Held {
                        chat,
                        ready: ready.clone(),
                        agreed: false,
                    });
                    ready
                });
                drop(slot);
                reply.send(AnotherReady { asked, result }).await;
            })
        });
        // What the person agreed to is where the chat went when they were
        // asked. The configuration can have changed since.
        actor.mutate_on::<Agree>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let asked = ctx.message().asked;
            let before = actor.model.take();
            let slot = Slot::clone(&actor.model.opened);
            let finding = actor.model.finding.clone();
            Reply::pending(async move {
                let (Some(finding), Some(before)) = (finding, before) else {
                    return;
                };
                let ready = match finding.ready(&before.chat).await {
                    Ok(ready) => ready,
                    Err(why) => {
                        finding.let_go(Some(before)).await;
                        let to = AgreedTo::Nothing(why);
                        reply.send(Agreed { asked, to }).await;
                        return;
                    }
                };
                let agreed = match (&ready.new_place, &before.ready.new_place) {
                    (None, _) => true,
                    (Some(now), Some(then)) => now.is_settled_by(then),
                    (Some(_), None) => false,
                };
                let _ = slot.set(Held {
                    chat: before.chat,
                    ready: ready.clone(),
                    agreed,
                });
                drop(slot);
                let to = if agreed {
                    AgreedTo::It
                } else {
                    AgreedTo::Elsewhere(ready)
                };
                reply.send(Agreed { asked, to }).await;
            })
        });
        actor.mutate_on::<LetGoOfAnother>(|actor, _| {
            let held = actor.model.take();
            let finding = actor.model.finding.clone();
            Reply::pending(async move {
                if let Some(finding) = finding {
                    finding.let_go(held).await;
                }
            })
        });
        actor.mutate_on::<TakeAnother>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let held = actor.model.take();
            let finding = actor.model.finding.clone();
            Reply::pending(async move {
                let chat = match held {
                    Some(held) if held.agreed => Some((held.chat, held.ready.new_place)),
                    // They left the program with a question unanswered.
                    held => {
                        if let Some(finding) = finding {
                            finding.let_go(held).await;
                        }
                        None
                    }
                };
                reply.send(AnotherTaken { chat }).await;
            })
        });
        actor.start().await
    }

    /// The chat that was opened, and a new empty place.
    fn take(&mut self) -> Option<Held> {
        Arc::into_inner(std::mem::take(&mut self.opened))?.into_inner()
    }
}

impl Finding {
    async fn list(&self) -> Result<Vec<ListedChat>, String> {
        let request = ListChats {
            project: Some(self.project.clone()),
        };
        let listed = self.store.ask_with_timeout(request, STORE_REPLY).await;
        listed
            .map_err(|error| format!("The chats could not be listed: {error}."))?
            .result
            .map_err(|error| format!("The chats could not be listed: {error}."))
    }

    /// What was typed in the chats the person could change to, the one that
    /// `typed` is of left out. A list that cannot be had finds nothing: this chat can still
    /// be searched.
    async fn typed_in_others(&self, typed: &ChatTyped) -> Vec<(String, Vec<String>)> {
        let mut chats: Vec<_> = self.list().await.unwrap_or_default();
        chats.retain(|chat| !typed.is_of(&chat.session.conversation_id));
        chats.sort_by(|one, other| other.session.last_active.cmp(&one.session.last_active));
        chats.truncate(CHATS_SEARCHED);
        let ids = chats
            .iter()
            .map(|chat| chat.session.conversation_id.clone());
        let mut read = typed.of_others(ids.collect()).await;
        let named = chats.into_iter().filter_map(|chat| {
            let id = &chat.session.conversation_id;
            let at = read.iter().position(|(of, _)| of == id)?;
            Some((chat.session.name, read.swap_remove(at).1))
        });
        named.collect()
    }

    async fn open(&self, which: Another) -> Result<(OpenedChat, Ready), String> {
        let wanted = match which {
            Another::New => OpenChat::new_of_project(&self.project, &self.name),
            Another::Named(name) => OpenChat::named(name),
        };
        let chat = wanted
            .with_system_prompt(&self.system_prompt)
            .ask(&self.store)
            .await
            .map_err(|error| not_opened(&error.kind))?;
        match self.ready(&chat).await {
            Ok(ready) => Ok((chat, ready)),
            Err(why) => {
                self.release(chat).await;
                Err(why)
            }
        }
    }

    /// What has to be asked about `chat`, or why it cannot go on here.
    async fn ready(&self, chat: &OpenedChat) -> Result<Ready, String> {
        let name = chat.session.name.clone();
        if let Some(project) = chat.session.project.as_ref() {
            if *project != self.project {
                return Err(format!(
                    "'{name}' is a chat of {project}, and the tools here work in another \
                     folder. Open it there: {} chat --session {name}",
                    crate::cli::program_name()
                ));
            }
        }
        // As if the person had said yes. What is wrong besides is found out
        // before they are asked.
        let standing = self.going.standing().await;
        self.going
            .settle(chat, &standing, true)
            .map_err(|error| error.to_string())?;
        let settings = self.going.own(chat);
        let providers = standing.providers;
        let new_place = chat.new_place(&self.store, &settings, &providers).await;
        Ok(Ready {
            name,
            new_place: new_place.map_err(|error| error.to_string())?,
        })
    }

    async fn let_go(&self, held: Option<Held>) {
        if let Some(held) = held {
            self.release(held.chat).await;
        }
    }

    async fn release(&self, chat: OpenedChat) {
        let name = chat.session.name;
        self.store.send(ReleaseSession { name }).await;
    }
}

/// Why the chat was not opened, for the person who picked it.
fn not_opened(why: &OpenErrorKind) -> String {
    match why {
        OpenErrorKind::NotFound { name, .. } => {
            format!("There is no chat '{name}'. /sessions lists them.")
        }
        OpenErrorKind::Open { name, here: true } => format!("You are in '{name}' already."),
        OpenErrorKind::Open { name, here: false } => {
            format!("'{name}' is open in another terminal. Close it there first.")
        }
        why => {
            let why = crate::session::open::OpenError::from(why.clone());
            format!("The chat was not opened: {why}.")
        }
    }
}
