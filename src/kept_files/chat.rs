//! The actor that keeps the files of one conversation.
//!
//! Its state is on the disk: a message reads the list there and adds to it.
//! Messages are handled one after the other, which is what makes a copy
//! come before the change it is for.

use std::collections::HashSet;
use std::future::Future;
use std::path::PathBuf;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;

use super::folder::{Folder, Found, Line};
use super::step::Race;
use super::{
    put_back, state, ChangesListed, FilesPutBack, KeptCopied, KeptFilesError, KeptForgotten,
    NotKept, PutBack, TurnFiles, TurnFilesReady,
};
use crate::types::{ConversationId, TurnId};

/// A turn begins.
#[acton_message]
pub(super) struct Begin {
    /// What the turn is given.
    pub(super) files: TurnFiles,
    pub(super) asked: OutboundEnvelope,
}

/// A tool is about to change a file. Answered once it may.
#[acton_message]
pub(super) struct Changing {
    pub(super) turn: TurnId,
    pub(super) path: PathBuf,
    pub(super) race: Race,
}

/// The tool may go on.
#[acton_message]
pub(super) struct GoOn;

impl Request for Changing {
    type Response = GoOn;
}

/// The tool is done with the file.
#[acton_message]
pub(super) struct Changed {
    pub(super) turn: TurnId,
    pub(super) path: PathBuf,
    /// The file as the tool left it. It was looked at before the turn went
    /// on: by the time this is handled, somebody else may have changed it.
    /// `None` when that took too long, and then nobody knows.
    pub(super) now: Option<Found>,
}

/// A command, or another tool that may change any file, is about to run.
#[acton_message]
pub(super) struct CommandBegins {
    pub(super) turn: TurnId,
}

/// The files on the list that are as the list says.
#[acton_message]
pub(super) struct CommandBegun {
    pub(super) as_left: Vec<(PathBuf, Found)>,
}

impl Request for CommandBegins {
    type Response = CommandBegun;
}

/// The command is over.
#[acton_message]
pub(super) struct CommandEnded {
    pub(super) turn: TurnId,
    /// What it changed of the files that [`CommandBegun`] named, looked at
    /// before the turn went on.
    pub(super) touched: Vec<Touched>,
}

/// A file that a command changed.
#[derive(Clone, Debug)]
pub(super) struct Touched {
    pub(super) path: PathBuf,
    pub(super) was: Found,
    pub(super) now: Found,
}

/// Lists what the turns changed.
#[acton_message]
pub(super) struct List {
    pub(super) asked: OutboundEnvelope,
}

/// Takes the changes of `turns` over from another conversation.
#[acton_message]
pub(super) struct Copy {
    pub(super) from: Folder,
    pub(super) turns: Vec<TurnId>,
    pub(super) asked: OutboundEnvelope,
}

/// Puts files back.
#[acton_message]
pub(super) struct Restore {
    pub(super) back: PutBack,
    pub(super) asked: OutboundEnvelope,
}

/// Forgets these turns, to make room.
#[acton_message]
pub(super) struct Drop {
    pub(super) turns: HashSet<TurnId>,
}

/// Forgets everything.
#[acton_message]
pub(super) struct Forget {
    pub(super) asked: OutboundEnvelope,
}

#[acton_actor]
pub(super) struct Chat {
    /// Set before the actor starts, as is the next.
    folder: Option<Folder>,
    conversation: Option<ConversationId>,
}

/// Does `work` with the conversation's folder on a thread that may block,
/// then hands `answer` what it gave. The next message waits for both.
fn then<T, F>(
    actor: &ManagedActor<Started, Chat>,
    work: impl FnOnce(&Folder) -> T + Send + 'static,
    answer: impl FnOnce(T) -> F + Send + 'static,
) -> BoxFuture<'static, ()>
where
    T: Send + 'static,
    F: Future<Output = ()> + Send,
{
    let Some(folder) = actor.model.folder.clone() else {
        return Reply::ready();
    };
    Reply::pending(async move {
        match tokio::task::spawn_blocking(move || work(&folder)).await {
            Ok(done) => answer(done).await,
            Err(error) => tracing::error!(%error, "work on kept files was cut short"),
        }
    })
}

/// Adds lines to the list. When that fails, the turn is taken off it: a
/// list that names some of a turn's files would hide the others.
fn note(folder: &Folder, lines: &[Line]) {
    if let Err(error) = folder.add(lines) {
        tracing::warn!(%error, "a change could not be listed");
        if let Some(turn) = lines.first().map(Line::turn) {
            let _ = folder.unlist(turn);
        }
    }
}

/// Has an actor keep the files of `conversation` in `folder`. Run for each
/// start, also after a failure.
pub(super) fn configure(
    chat: &mut ManagedActor<Idle, Chat>,
    conversation: &ConversationId,
    folder: &Folder,
) {
    chat.model.folder = Some(folder.clone());
    chat.model.conversation = Some(conversation.clone());
    chat.mutate_on::<Begin>(|actor, ctx| {
        let Begin { files, asked } = ctx.message().clone();
        let turn = files.turn.clone();
        let conversation = actor.model.conversation.clone();
        let began = Line::Began {
            turn: turn.clone(),
            going_back: false,
            before: None,
        };
        then(
            actor,
            move |folder| {
                let listed = folder.add(&[began]);
                listed.map_err(|e| KeptFilesError::folder(&folder.path, e))
            },
            move |listed| async move {
                let Some(conversation) = conversation else {
                    return;
                };
                let result = listed.map(|()| files);
                let ready = TurnFilesReady {
                    conversation,
                    turn,
                    result,
                };
                asked.send(ready).await;
            },
        )
    });
    chat.mutate_on::<Changing>(|actor, ctx| {
        let Changing { turn, path, race } = ctx.message().clone();
        let asked = ctx.reply_envelope();
        then(
            actor,
            move |folder| {
                let was = folder.keep(&path, || race.copied());
                note(
                    folder,
                    &[Line::Changing {
                        turn,
                        path,
                        was,
                        left_by: None,
                    }],
                );
            },
            move |()| async move { asked.send(GoOn).await },
        )
    });
    chat.mutate_on::<Changed>(|actor, ctx| {
        let Changed { turn, path, now } = ctx.message().clone();
        then(
            actor,
            move |folder| {
                let listed = folder.lines().unwrap_or_default().iter().any(|line| {
                    matches!(line, Line::Changing { turn: this, path: at, .. }
                        if *this == turn && *at == path)
                });
                let mut lines = Vec::new();
                // Nobody was there to be asked before the change.
                if !listed {
                    let was = Found::NotKept {
                        why: NotKept::TooSlow,
                    };
                    lines.push(Line::Changing {
                        turn: turn.clone(),
                        path: path.clone(),
                        was,
                        left_by: None,
                    });
                }
                lines.extend(now.map(|now| Line::Changed { turn, path, now }));
                note(folder, &lines);
            },
            |()| async {},
        )
    });
    chat.mutate_on::<CommandBegins>(|actor, ctx| {
        let turn = ctx.message().turn.clone();
        let asked = ctx.reply_envelope();
        then(
            actor,
            move |folder| {
                let as_left = state::as_left(folder, &folder.lines().unwrap_or_default());
                note(folder, &[Line::Ran { turn }]);
                as_left
            },
            move |as_left| async move { asked.send(CommandBegun { as_left }).await },
        )
    });
    chat.mutate_on::<CommandEnded>(|actor, ctx| {
        let CommandEnded { turn, touched } = ctx.message().clone();
        then(
            actor,
            move |folder| {
                let lines = folder.lines().unwrap_or_default();
                let touched = state::touched(&lines, &turn, touched);
                note(folder, &touched);
            },
            |()| async {},
        )
    });
    chat.act_on::<List>(|actor, ctx| {
        let asked = ctx.message().asked.clone();
        let conversation = actor.model.conversation.clone();
        then(actor, state::listed, move |result| async move {
            if let Some(conversation) = conversation {
                let listed = ChangesListed {
                    conversation,
                    result,
                };
                asked.send(listed).await;
            }
        })
    });
    chat.mutate_on::<Copy>(|actor, ctx| {
        let Copy { from, turns, asked } = ctx.message().clone();
        let to = actor.model.conversation.clone();
        then(
            actor,
            move |folder| {
                let copied = folder.copy_from(&from, &turns);
                copied.map_err(|e| KeptFilesError::folder(&folder.path, e))
            },
            move |result| async move {
                if let Some(to) = to {
                    asked.send(KeptCopied { to, result }).await;
                }
            },
        )
    });
    chat.mutate_on::<Restore>(|actor, ctx| {
        let Restore { back, asked } = ctx.message().clone();
        let conversation = back.conversation.clone();
        then(
            actor,
            move |folder| put_back::put_back(folder, &back),
            move |result| async move {
                let done = FilesPutBack {
                    conversation,
                    result,
                };
                asked.send(done).await;
            },
        )
    });
    chat.mutate_on::<Drop>(|actor, ctx| {
        let turns = ctx.message().turns.clone();
        then(
            actor,
            move |folder| {
                if let Err(error) = folder.drop_turns(&turns) {
                    tracing::warn!(%error, "kept files could not be removed");
                }
            },
            |()| async {},
        )
    });
    chat.mutate_on::<Forget>(|actor, ctx| {
        let asked = ctx.message().asked.clone();
        let conversation = actor.model.conversation.clone();
        then(
            actor,
            |folder| {
                let of = folder.of();
                let cleared = folder.clear();
                // It is still open, and still belongs to its database.
                if let Some(of) = of {
                    let _ = folder.say_of(&of);
                }
                cleared.map_err(|e| KeptFilesError::folder(&folder.path, e))
            },
            move |result| async move {
                if let Some(conversation) = conversation {
                    let forgotten = KeptForgotten {
                        conversation,
                        result,
                    };
                    asked.send(forgotten).await;
                }
            },
        )
    });
}
