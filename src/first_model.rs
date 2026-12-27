//! Setting up the first model, for any front end.
//!
//! Someone who starts an app with no provider configured can be shown what
//! their machine already has, asked which model to use, and have the
//! answer written down. The parts of that which are the same everywhere
//! are here; the questions, their order and their words are the front
//! end's.
//!
//! [`FirstModel`] is an actor's handle. It looks at the machine, asks a
//! server for its models and creates the configuration file, each off its
//! mailbox. Its messages are public, so a front end that is itself an actor
//! can send [`LookAround`], [`ListModels`] and [`CreateStarter`] and have
//! the replies come to its own mailbox.
//!
//! The choosing itself, with no screen in it, is a [`Choosing`]: what was
//! found, which server was asked last, one choice at a time, and what came
//! of writing it down. [`FirstModel::chooser`] starts an actor that holds
//! one.
//!
//! No key passes through here. A [`Machine`] says whether a variable is
//! set in this process and not what it holds, a server is asked without a
//! key, a [`ServerAddress`] with a password in it is refused, and a
//! [`Starter`] names the variable its key is read from.
//!
//! This only creates a file. To change one that exists, see
//! [`config`](crate::config).
//!
//! # Example
//!
//! ```rust,no_run
//! use acton_ai::first_model::{FirstModel, Notes, Starter};
//! use acton_ai::prelude::*;
//! use std::path::Path;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let (_host, mut actors) = ActorHost::launch().await?;
//!     let first = FirstModel::start(&mut actors).await;
//!
//!     let machine = first.look_around().await?;
//!     // Ask the person here. This takes the first local model there is.
//!     let model = machine.ollama.as_ref().and_then(|models| models.first());
//!     if let (Some(provider), Some(model)) = (machine.suggested(), model) {
//!         let starter = Starter::new(provider, &model.name).ok_or("no model")?;
//!         let notes = Notes {
//!             above: "# Written by my app.".to_owned(),
//!             ..Notes::default()
//!         };
//!         first.create(Path::new("my-app.toml"), &starter, notes).await?;
//!     }
//!     actors.shutdown_all().await?;
//!     Ok(())
//! }
//! ```

mod address;
mod choosing;
mod machine;
mod starter;

use std::path::{Path, PathBuf};

use acton_reactive::prelude::*;
use tokio::sync::watch;

use crate::error::ActonAIError;

pub use address::{AddressProblem, ServerAddress};
pub use choosing::{Asked, Choice, Chooser, Choosing, ChoosingView, Todo, Writing};
pub(crate) use machine::{key_is_set, nameable};
pub use machine::{ListedModel, Machine, Provider, Server, ServerAnswer};
pub use starter::{CreateError, Notes, Starter};

/// Asks what this machine has. The reply is a [`MachineFound`].
#[acton_message]
pub struct LookAround;

/// What this machine has: the reply to [`LookAround`].
#[acton_message]
pub struct MachineFound(pub Machine);

impl Request for LookAround {
    type Response = MachineFound;
}

/// Asks a server for its models. The reply is a [`ModelsListed`].
#[acton_message]
pub struct ListModels {
    /// The server to ask.
    pub server: Server,
}

/// What a server said: the reply to [`ListModels`].
#[acton_message]
pub struct ModelsListed {
    /// The server that was asked, to tell this answer from one that is no
    /// longer wanted.
    pub server: Server,
    /// What it said.
    pub answer: ServerAnswer,
}

impl Request for ListModels {
    type Response = ModelsListed;
}

/// Asks for a configuration file to be created. The reply is a
/// [`StarterCreated`].
#[acton_message]
pub struct CreateStarter {
    /// The file. Nothing may be there yet.
    pub file: PathBuf,
    /// What it configures.
    pub starter: Starter,
    /// The comments around it.
    pub notes: Notes,
}

/// Whether the file was created: the reply to [`CreateStarter`].
#[acton_message]
pub struct StarterCreated {
    /// The file that was asked for.
    pub file: PathBuf,
    /// Its text, or why it was not written.
    pub result: Result<String, CreateError>,
}

impl Request for CreateStarter {
    type Response = StarterCreated;
}

/// The actor behind [`FirstModel`].
#[acton_actor]
struct FirstModelDesk {
    /// Tells the tasks that wait for a server that this actor is stopping.
    stopping: watch::Sender<()>,
}

impl FirstModelDesk {
    async fn spawn(runtime: &mut ActorRuntime) -> ActorHandle {
        let mut desk = runtime.new_actor::<Self>();
        // A server is waited for in tasks the actor tracks. A stop waits
        // for those tasks, so they end when it begins; whoever asked is
        // told that no reply will come.
        desk.mutate_on_sync::<LookAround>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let mut stopping = actor.model.stopping.subscribe();
            actor.handle().tracker().spawn(async move {
                tokio::select! {
                    found = machine::look_around() => reply.send(MachineFound(found)).await,
                    _ = stopping.changed() => {}
                }
            });
        })
        .mutate_on_sync::<ListModels>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let server = ctx.message().server.clone();
            let mut stopping = actor.model.stopping.subscribe();
            actor.handle().tracker().spawn(async move {
                tokio::select! {
                    answer = machine::models_of(&server) => {
                        reply.send(ModelsListed { server, answer }).await;
                    }
                    _ = stopping.changed() => {}
                }
            });
        })
        // A file that is being written is finished, whatever happens.
        .mutate_on_sync::<CreateStarter>(|actor, ctx| {
            let reply = ctx.reply_envelope();
            let CreateStarter {
                file,
                starter,
                notes,
            } = ctx.message().clone();
            actor.handle().tracker().spawn(async move {
                let to = file.clone();
                let result = tokio::task::spawn_blocking(move || starter.create(&to, &notes))
                    .await
                    .unwrap_or(Err(CreateError::Stopped));
                reply.send(StarterCreated { file, result }).await;
            });
        })
        .before_stop(|actor| {
            actor.model.stopping.send_replace(());
            Reply::ready()
        });
        desk.start().await
    }
}

/// Looks at a machine, asks servers for their models and creates the first
/// configuration file.
///
/// It is cheap to clone, and every clone reaches the same actor. See the
/// [module documentation](self).
#[derive(Debug, Clone)]
pub struct FirstModel {
    desk: ActorHandle,
}

impl FirstModel {
    /// Starts the actor.
    ///
    /// `runtime` comes from [`ActorHost::launch`](crate::actor_host::ActorHost::launch),
    /// so that the actor can reach the network.
    pub async fn start(runtime: &mut ActorRuntime) -> Self {
        Self {
            desk: FirstModelDesk::spawn(runtime).await,
        }
    }

    /// The actor's handle, for a front end that sends it the messages of
    /// this module and gets the replies in its own mailbox.
    #[must_use]
    pub const fn handle(&self) -> &ActorHandle {
        &self.desk
    }

    /// Starts an actor that holds a [`Choosing`] and does its work through
    /// this one. `notes` go around the settings in the file it writes.
    pub async fn chooser(&self, runtime: &mut ActorRuntime, notes: Notes) -> Chooser {
        Chooser::start(runtime, self, notes).await
    }

    /// What this machine has. It takes under a second, however long the
    /// Ollama server would take to answer.
    ///
    /// # Errors
    ///
    /// When the actors have stopped.
    pub async fn look_around(&self) -> Result<Machine, ActonAIError> {
        self.desk
            .ask(LookAround)
            .await
            .map(|found| found.0)
            .map_err(|_| ActonAIError::runtime_shutdown())
    }

    /// The models a server lists. It is given a few seconds, and is sent
    /// no key.
    ///
    /// # Errors
    ///
    /// When the actors have stopped. A server that does not answer is a
    /// [`ServerAnswer`], not an error.
    pub async fn models_of(&self, server: &Server) -> Result<ServerAnswer, ActonAIError> {
        self.desk
            .ask(ListModels {
                server: server.clone(),
            })
            .await
            .map(|listed| listed.answer)
            .map_err(|_| ActonAIError::runtime_shutdown())
    }

    /// Creates a configuration file, for its owner only, and returns the
    /// text it wrote. As [`Starter::create`], without holding up the task
    /// that calls it.
    ///
    /// # Errors
    ///
    /// As [`Starter::create`], and [`CreateError::Stopped`] when the actors
    /// have stopped.
    pub async fn create(
        &self,
        file: &Path,
        starter: &Starter,
        notes: Notes,
    ) -> Result<String, CreateError> {
        self.desk
            .ask(CreateStarter {
                file: file.to_path_buf(),
                starter: starter.clone(),
                notes,
            })
            .await
            .map_err(|_| CreateError::Stopped)?
            .result
    }
}
