//! Choosing a first model, from the first look at the machine to the
//! written file.
//!
//! [`Choosing`] is the state of it, with nothing in it that waits or
//! draws. A front end that is an actor of its own can hold one and send
//! its [`Todo`]s; [`Chooser`] is such an actor for the ones that are not.

use std::path::PathBuf;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::{
    AddressProblem, CreateError, CreateStarter, FirstModel, ListModels, LookAround, Machine,
    MachineFound, ModelsListed, Notes, Provider, Server, ServerAddress, ServerAnswer, Starter,
    StarterCreated,
};

/// What the person does about a first model.
#[acton_message]
#[derive(PartialEq, Eq)]
#[non_exhaustive]
pub enum Choice {
    /// Look at this machine, or look again.
    Look,
    /// Ask a server for its models.
    Ask(Server),
    /// Ask the server that speaks OpenAI's API at the address they typed.
    AskAt(String),
    /// Forget the server that was asked. An answer that still comes is not
    /// taken in.
    LetGo,
    /// Write a first configuration for this model.
    Use {
        /// Who serves it.
        provider: Provider,
        /// Its name.
        model: String,
        /// The file to create. Nothing may be there yet.
        file: PathBuf,
    },
}

/// The server that was asked last, and what it said.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Asked {
    /// None was asked.
    #[default]
    Nothing,
    /// What was typed is not an address that can be asked. The address is
    /// not kept: it may hold a password.
    Refused(AddressProblem),
    /// It is being asked for its models.
    Asking(Server),
    /// It answered, or did not.
    Answered {
        /// The server.
        server: Server,
        /// What it said.
        answer: ServerAnswer,
    },
}

/// How far the configuration file is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Writing {
    /// Nothing was chosen yet.
    #[default]
    NotYet,
    /// The file is being written for this choice.
    Underway(Starter),
    /// It was not written, and why. Another choice can be made.
    Failed(CreateError),
    /// It is there, and a runtime can be started from it.
    Done(PathBuf),
}

impl Writing {
    /// Whether a model can be chosen now.
    #[must_use]
    pub const fn takes_a_choice(&self) -> bool {
        matches!(self, Self::NotYet | Self::Failed(_))
    }
}

/// Where the choosing stands: what a front end shows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChoosingView {
    /// What this machine has. `None` until it was looked at.
    pub machine: Option<Machine>,
    /// Whether it is being looked at now.
    pub looking: bool,
    /// The server that was asked last.
    pub server: Asked,
    /// How far the configuration file is.
    pub writing: Writing,
}

/// Something the actor behind [`FirstModel`] has to do about a [`Choice`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Todo {
    /// Look at this machine. The answer is a [`MachineFound`].
    Look,
    /// Ask a server for its models. The answer is a [`ModelsListed`].
    List(Server),
    /// Write the file. The answer is a [`StarterCreated`].
    Create {
        /// The file.
        file: PathBuf,
        /// What it configures.
        starter: Starter,
    },
}

impl Todo {
    /// Sends it through `desk`, an envelope from the front end's own actor
    /// to [`FirstModel::handle`]. The answer comes to that actor's mailbox.
    /// `notes` go around the settings when this is to write the file.
    pub async fn send(self, desk: &OutboundEnvelope, notes: &Notes) {
        match self {
            Self::Look => desk.send(LookAround).await,
            Self::List(server) => desk.send(ListModels { server }).await,
            Self::Create { file, starter } => {
                let notes = notes.clone();
                desk.send(CreateStarter {
                    file,
                    starter,
                    notes,
                })
                .await;
            }
        }
    }
}

/// The state of choosing a first model.
///
/// It keeps the rules that are the same on every screen: the machine is
/// looked at once at a time, only the server that was asked last is
/// listened to, a provider needs its key, and one file is written for one
/// choice.
///
/// ```
/// use acton_ai::first_model::{Asked, Choice, Choosing, Todo};
///
/// let mut choosing = Choosing::default();
/// let todo = choosing.choose(Choice::AskAt("http://localhost:8080/v1".to_owned()));
/// assert!(matches!(todo, Some(Todo::List(_))));
/// assert!(matches!(choosing.view().server, Asked::Asking(_)));
/// ```
#[derive(Debug, Clone, Default)]
pub struct Choosing {
    view: ChoosingView,
}

impl Choosing {
    /// Where it stands now.
    #[must_use]
    pub const fn view(&self) -> &ChoosingView {
        &self.view
    }

    /// Takes in what the person does and says what is to be done about it.
    pub fn choose(&mut self, choice: Choice) -> Option<Todo> {
        match choice {
            Choice::Look => {
                let first = !std::mem::replace(&mut self.view.looking, true);
                first.then_some(Todo::Look)
            }
            Choice::Ask(server) => {
                self.view.server = Asked::Asking(server.clone());
                Some(Todo::List(server))
            }
            Choice::AskAt(typed) => match ServerAddress::parse(&typed) {
                Ok(address) => self.choose(Choice::Ask(Server::OpenaiCompatible(address))),
                Err(problem) => {
                    self.view.server = Asked::Refused(problem);
                    None
                }
            },
            Choice::LetGo => {
                self.view.server = Asked::Nothing;
                None
            }
            Choice::Use {
                provider,
                model,
                file,
            } => self.write(provider, &model, file),
        }
    }

    /// What the machine has.
    pub fn found(&mut self, machine: Machine) {
        self.view.looking = false;
        self.view.machine = Some(machine);
    }

    /// What a server said about its models. Returns whether it is the one
    /// that was asked last: nothing is taken in from another.
    pub fn listed(&mut self, server: Server, answer: ServerAnswer) -> bool {
        if !matches!(&self.view.server, Asked::Asking(asked) if *asked == server) {
            return false;
        }
        // The machine's own Ollama was asked again, so what was found of it
        // is out of date.
        if let (Some(machine), Server::Ollama(address)) = (&mut self.view.machine, &server) {
            if *address == machine.ollama_address {
                machine.ollama = match &answer {
                    ServerAnswer::Models(models) => Some(models.clone()),
                    _ => None,
                };
            }
        }
        self.view.server = Asked::Answered { server, answer };
        true
    }

    /// Whether the file was written.
    pub fn created(&mut self, created: StarterCreated) {
        self.view.writing = match created.result {
            Ok(_) => Writing::Done(created.file),
            Err(why) => Writing::Failed(why),
        };
    }

    /// Whether this provider can be used: it needs no key, or its key was
    /// found on the machine.
    #[must_use]
    pub fn can_use(&self, provider: &Provider) -> bool {
        self.view
            .machine
            .as_ref()
            .map_or(provider.key_variable().is_none(), |machine| {
                machine.has_key(provider)
            })
    }

    fn write(&mut self, provider: Provider, model: &str, file: PathBuf) -> Option<Todo> {
        if !self.view.writing.takes_a_choice() || !self.can_use(&provider) {
            return None;
        }
        let starter = Starter::new(provider, model)?;
        self.view.writing = Writing::Underway(starter.clone());
        Some(Todo::Create { file, starter })
    }
}

/// The actor behind [`Chooser`].
#[acton_actor(no_default)]
struct ChoosingDesk {
    choosing: Choosing,
    shown: watch::Sender<ChoosingView>,
    /// What goes around the settings in the file.
    notes: Notes,
    /// The actor that looks, asks and writes.
    first_model: Option<ActorHandle>,
}

impl Default for ChoosingDesk {
    fn default() -> Self {
        Self {
            choosing: Choosing::default(),
            shown: watch::Sender::new(ChoosingView::default()),
            notes: Notes::default(),
            first_model: None,
        }
    }
}

impl ChoosingDesk {
    fn show(&self) {
        self.shown.send_replace(self.choosing.view().clone());
    }
}

/// The choosing of a first model as an actor, for a front end that is not
/// one itself.
///
/// Send it each [`Choice`] and draw the [`ChoosingView`] whenever it
/// changes. Neither waits for a server or for the disk. It stops with the
/// runtime it was started on, and a file that is being written by then is
/// finished.
///
/// ```rust,no_run
/// use acton_ai::first_model::{Choice, FirstModel, Notes};
/// use acton_ai::prelude::*;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let (_host, mut actors) = ActorHost::launch().await?;
/// let first = FirstModel::start(&mut actors).await;
/// let chooser = first.chooser(&mut actors, Notes::default()).await;
///
/// chooser.send(Choice::Look).await;
/// let mut view = chooser.view();
/// view.wait_for(|view| view.machine.is_some()).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Chooser {
    desk: ActorHandle,
    view: watch::Receiver<ChoosingView>,
}

impl Chooser {
    pub(super) async fn start(
        runtime: &mut ActorRuntime,
        first_model: &FirstModel,
        notes: Notes,
    ) -> Self {
        let (shown, view) = watch::channel(ChoosingView::default());
        let mut desk = runtime.new_actor::<ChoosingDesk>();
        desk.model.shown = shown;
        desk.model.notes = notes;
        desk.model.first_model = Some(first_model.handle().clone());
        desk.mutate_on::<Choice>(|actor, ctx| {
            let todo = actor.model.choosing.choose(ctx.message().clone());
            actor.model.show();
            // The answer comes back to this mailbox, and the desk is not
            // waited for.
            let desk = actor
                .model
                .first_model
                .as_ref()
                .map(|desk| actor.handle().create_envelope(Some(desk.reply_address())));
            let notes = actor.model.notes.clone();
            Reply::pending(async move {
                if let (Some(todo), Some(desk)) = (todo, desk) {
                    todo.send(&desk, &notes).await;
                }
            })
        })
        .mutate_on_sync::<MachineFound>(|actor, ctx| {
            actor.model.choosing.found(ctx.message().0.clone());
            actor.model.show();
        })
        .mutate_on_sync::<ModelsListed>(|actor, ctx| {
            let ModelsListed { server, answer } = ctx.message().clone();
            if actor.model.choosing.listed(server, answer) {
                actor.model.show();
            }
        })
        .mutate_on_sync::<StarterCreated>(|actor, ctx| {
            actor.model.choosing.created(ctx.message().clone());
            actor.model.show();
        });
        Self {
            desk: desk.start().await,
            view,
        }
    }

    /// Says what the person does.
    pub async fn send(&self, choice: Choice) {
        self.desk.send(choice).await;
    }

    /// Where the choosing stands, now and whenever it changes. It closes
    /// when the actors have stopped.
    #[must_use]
    pub fn view(&self) -> watch::Receiver<ChoosingView> {
        self.view.clone()
    }

    /// The actor's handle, to send it a [`Choice`] from another actor.
    #[must_use]
    pub const fn handle(&self) -> &ActorHandle {
        &self.desk
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::first_model::ListedModel;

    fn server(address: &str) -> Server {
        Server::OpenaiCompatible(ServerAddress::parse(address).expect("an address"))
    }

    fn ollama() -> Server {
        Server::Ollama(ServerAddress::usual_ollama())
    }

    fn choice(provider: Provider, model: &str) -> Choice {
        Choice::Use {
            provider,
            model: model.to_owned(),
            file: PathBuf::from("config.toml"),
        }
    }

    fn created(result: Result<String, CreateError>) -> StarterCreated {
        StarterCreated {
            file: PathBuf::from("config.toml"),
            result,
        }
    }

    #[test]
    fn a_machine_is_looked_at_once_at_a_time() {
        let mut choosing = Choosing::default();
        assert_eq!(choosing.choose(Choice::Look), Some(Todo::Look));
        assert!(choosing.view().looking);
        assert_eq!(choosing.choose(Choice::Look), None);

        choosing.found(Machine::default());
        assert!(!choosing.view().looking);

        // Looking again keeps what is shown until the answer is there.
        assert_eq!(choosing.choose(Choice::Look), Some(Todo::Look));
        assert_eq!(choosing.view().machine, Some(Machine::default()));
    }

    #[test]
    fn only_the_server_that_was_asked_last_is_listened_to() {
        let mut choosing = Choosing::default();
        let first = server("http://localhost:8080/v1");
        let second = server("http://localhost:9090/v1");
        let at = |address: &str| Choice::AskAt(address.to_owned());
        assert_eq!(
            choosing.choose(at("http://localhost:8080/v1/")),
            Some(Todo::List(first.clone()))
        );
        assert_eq!(
            choosing.choose(at(" http://localhost:9090/v1 ")),
            Some(Todo::List(second.clone()))
        );

        let answer = ServerAnswer::Models(vec![ListedModel::named("gemma")]);
        assert!(!choosing.listed(first, answer.clone()));
        assert_eq!(choosing.view().server, Asked::Asking(second.clone()));
        assert!(choosing.listed(second.clone(), answer.clone()));
        assert_eq!(
            choosing.view().server,
            Asked::Answered {
                server: second.clone(),
                answer: answer.clone()
            }
        );

        choosing.choose(Choice::Ask(second.clone()));
        choosing.choose(Choice::LetGo);
        assert!(!choosing.listed(second, answer));
        assert_eq!(choosing.view().server, Asked::Nothing);
    }

    #[test]
    fn an_address_with_a_password_in_it_is_asked_nothing_and_not_kept() {
        let mut choosing = Choosing::default();
        let typed = "http://dana:secret@box.example/v1".to_owned();
        assert_eq!(choosing.choose(Choice::AskAt(typed)), None);
        assert_eq!(
            choosing.view().server,
            Asked::Refused(AddressProblem::HoldsSignIn)
        );
        assert!(!format!("{choosing:?}").contains("secret"));
    }

    #[test]
    fn what_the_machines_own_ollama_says_replaces_what_was_found() {
        let mut choosing = Choosing::default();
        choosing.found(Machine::default());
        let models = vec![ListedModel::named("gemma")];
        choosing.choose(Choice::Ask(ollama()));
        choosing.listed(ollama(), ServerAnswer::Models(models.clone()));
        let machine = |choosing: &Choosing| choosing.view().machine.clone().unwrap();
        assert_eq!(machine(&choosing).ollama, Some(models.clone()));

        // One elsewhere says nothing about this machine.
        let elsewhere = Server::Ollama(ServerAddress::parse("http://box:11434").unwrap());
        choosing.choose(Choice::Ask(elsewhere.clone()));
        choosing.listed(elsewhere, ServerAnswer::Unreachable);
        assert_eq!(machine(&choosing).ollama, Some(models));

        choosing.choose(Choice::Ask(ollama()));
        choosing.listed(ollama(), ServerAnswer::Unreachable);
        assert_eq!(machine(&choosing).ollama, None);
    }

    #[test]
    fn a_choice_is_written_once_and_a_failure_leaves_it_open() {
        let mut choosing = Choosing::default();
        let local = || Provider::Server(ollama());
        let Some(Todo::Create { starter, .. }) = choosing.choose(choice(local(), " qwen3:8b "))
        else {
            panic!("a local model needs no key, so it is taken before the first look too");
        };
        assert_eq!(starter.model(), "qwen3:8b");
        assert_eq!(choosing.view().writing, Writing::Underway(starter));
        assert_eq!(choosing.choose(choice(local(), "another")), None);

        let why = CreateError::AlreadyThere(PathBuf::from("config.toml"));
        choosing.created(created(Err(why.clone())));
        assert_eq!(choosing.view().writing, Writing::Failed(why));

        assert!(choosing.choose(choice(local(), "another")).is_some());
        choosing.created(created(Ok(String::new())));
        assert_eq!(
            choosing.view().writing,
            Writing::Done(PathBuf::from("config.toml"))
        );
        assert_eq!(choosing.choose(choice(local(), "a-third")), None);
    }

    #[test]
    fn a_provider_without_its_key_and_a_model_without_a_name_are_not_taken() {
        let mut choosing = Choosing::default();
        assert_eq!(
            choosing.choose(choice(Provider::Anthropic, "a-model")),
            None
        );
        choosing.found(Machine::default());
        assert_eq!(choosing.choose(choice(Provider::Openai, "a-model")), None);
        assert_eq!(
            choosing.choose(choice(Provider::Server(ollama()), " ")),
            None
        );
        assert_eq!(choosing.view().writing, Writing::NotYet);

        choosing.found(Machine {
            openai_key: true,
            ..Machine::default()
        });
        assert!(choosing
            .choose(choice(Provider::Openai, "a-model"))
            .is_some());
    }
}
