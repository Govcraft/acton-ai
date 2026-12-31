//! The actor that owns which agents there are.
//!
//! It does one thing after the other: a look at the folders, a change to a
//! file, an answer of the person's. Each is work beside the mailbox that
//! comes back as one message, so a slow disk holds up nobody who sends the
//! actor something. Each ends with a look, so what is known afterwards is
//! what the files say.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::folders::{AgentChangeError, AgentFolders, Found, SaveAgentTo};
use super::list::{AgentList, FoundAgent};
use crate::agreements::{Agreements, Answer, CheckAgreement, FileShown, RecordAnswer};
use crate::instructions::{AnswerError, Standing};
use crate::tell;

/// How long the file with the person's answers gets.
const ANSWER_DEADLINE: Duration = Duration::from_secs(5);

/// Asks for the agents as their files are now.
///
/// Nobody watches the folders. Ask before you show the person which agents
/// there are, and before one begins to work.
#[acton_message]
pub struct LookAtAgents;

/// Reply to [`LookAtAgents`].
#[acton_message]
pub struct AgentsLooked {
    /// The agents, as a look found them that began after it was asked for.
    pub now: Arc<AgentList>,
}

impl Request for LookAtAgents {
    type Response = AgentsLooked;
}

/// Saves an agent's file, for the person.
///
/// What a form changed goes through
/// [`AgentFile::written_into`](super::AgentFile::written_into) first. A file
/// of the project that is saved so is the person's own doing. It needs no
/// further word, unless it was still waiting for one: a change to one line
/// does not agree to the others.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct SaveAgent {
    /// Where to.
    pub to: SaveAgentTo,
    /// All of the file's text.
    pub text: String,
}

/// Reply to [`SaveAgent`].
#[acton_message]
pub struct AgentSaved {
    /// The agent as it is now, or why nothing was changed.
    pub result: Result<FoundAgent, AgentChangeError>,
}

impl Request for SaveAgent {
    type Response = AgentSaved;
}

/// Deletes an agent's file, for the person. It is gone for good.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct RemoveAgent {
    /// The file, as the person was shown it.
    pub shown: FileShown,
}

/// Reply to [`RemoveAgent`].
#[acton_message]
pub struct AgentRemoved {
    /// Why the file is still there, if it is.
    pub result: Result<(), AgentChangeError>,
}

impl Request for RemoveAgent {
    type Response = AgentRemoved;
}

/// What the person said about an agent that waits for their word.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct AnswerAboutAgent {
    /// The file, as the person was shown it.
    pub shown: FileShown,
    /// What they said.
    pub answer: Answer,
}

/// Reply to [`AnswerAboutAgent`].
#[acton_message]
pub struct AgentAnswerTaken {
    /// Whether the answer counts, or why not.
    pub result: Result<(), AnswerError>,
}

impl Request for AnswerAboutAgent {
    type Response = AgentAnswerTaken;
}

/// The agents are others than before.
///
/// Broadcast after a look, a change or an answer that made a difference. A
/// task that runs keeps the agent it began with.
#[acton_message]
#[non_exhaustive]
pub struct AgentsChanged {
    /// The agents as they are now.
    pub now: Arc<AgentList>,
}

/// To the keeper: what was under way is done.
#[acton_message]
struct WorkDone {
    now: AgentList,
    answers: Vec<(OutboundEnvelope, Said)>,
}

/// What was asked for.
#[derive(Clone, Debug)]
enum Asked {
    Look,
    Save(SaveAgent),
    Remove(RemoveAgent),
    Answer(AnswerAboutAgent),
}

/// What is said to whoever asked.
#[derive(Clone, Debug)]
enum Said {
    Looked,
    Saved(Result<FoundAgent, AgentChangeError>),
    Removed(Result<(), AgentChangeError>),
    Taken(Result<(), AnswerError>),
}

/// Reads and writes the agents that a person and a project keep in files.
///
/// ```rust,ignore
/// let folders = AgentFolders::new(answers).with_own().with_project(&folder);
/// let keeper = AgentKeeper::spawn(&mut runtime, folders).await;
///
/// let agents = keeper.ask(LookAtAgents).await?.now;
/// for found in agents.usable() {
///     println!("{}: {}", found.agent.name, found.agent.description);
/// }
///
/// // The person changed the reviewer's model in a form.
/// let found = agents.get("reviewer").expect("it is there");
/// let mut agent = found.agent.clone();
/// agent.provider = Some("local".to_string());
/// let text = agent.written_into(&found.text)?;
/// let to = SaveAgentTo::Over(found.shown.clone());
/// keeper.ask(SaveAgent { to, text }).await?.result?;
/// ```
#[acton_actor]
pub struct AgentKeeper {
    works_with: Option<WorksWith>,
    /// What the last look found.
    now: Arc<AgentList>,
    waiting: VecDeque<(Asked, OutboundEnvelope)>,
    is_at_work: bool,
}

#[derive(Clone, Debug)]
struct WorksWith {
    folders: Arc<AgentFolders>,
    agreements: ActorHandle,
}

impl AgentKeeper {
    /// Starts the actor over `folders`. It reads nothing before it is asked
    /// to.
    pub async fn spawn(runtime: &mut ActorRuntime, folders: AgentFolders) -> ActorHandle {
        let agreements = Agreements::spawn(runtime, folders.answers()).await;
        let mut keeper = runtime.new_actor_with_name::<Self>("agents".to_string());
        keeper.model.works_with = Some(WorksWith {
            folders: Arc::new(folders),
            agreements,
        });
        keeper
            .mutate_on_sync::<LookAtAgents>(|actor, ctx| {
                take(actor, Asked::Look, ctx.reply_envelope());
            })
            .mutate_on_sync::<SaveAgent>(|actor, ctx| {
                let asked = Asked::Save(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on_sync::<RemoveAgent>(|actor, ctx| {
                let asked = Asked::Remove(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on_sync::<AnswerAboutAgent>(|actor, ctx| {
                let asked = Asked::Answer(ctx.message().clone());
                take(actor, asked, ctx.reply_envelope());
            })
            .mutate_on::<WorkDone>(|actor, ctx| {
                let WorkDone { now, answers } = ctx.message().clone();
                let is_new = now != *actor.model.now;
                if is_new {
                    actor.model.now = Arc::new(now);
                }
                actor.model.is_at_work = false;
                go_on(actor);
                let now = Arc::clone(&actor.model.now);
                let broker = actor.broker().clone();
                Reply::pending(async move {
                    if is_new {
                        let now = Arc::clone(&now);
                        broker.broadcast(AgentsChanged { now }).await;
                    }
                    for (asker, said) in answers {
                        tell_asker(&asker, said, &now).await;
                    }
                })
            });
        keeper.start().await
    }
}

async fn tell_asker(asker: &OutboundEnvelope, said: Said, now: &Arc<AgentList>) {
    match said {
        Said::Looked => {
            let now = Arc::clone(now);
            tell::the_asker(asker, AgentsLooked { now }).await;
        }
        Said::Saved(result) => tell::the_asker(asker, AgentSaved { result }).await,
        Said::Removed(result) => tell::the_asker(asker, AgentRemoved { result }).await,
        Said::Taken(result) => tell::the_asker(asker, AgentAnswerTaken { result }).await,
    }
}

fn take(actor: &mut ManagedActor<Started, AgentKeeper>, asked: Asked, asker: OutboundEnvelope) {
    actor.model.waiting.push_back((asked, asker));
    go_on(actor);
}

/// Begins what was asked for next, unless something is under way.
fn go_on(actor: &mut ManagedActor<Started, AgentKeeper>) {
    let model = &mut actor.model;
    if model.is_at_work {
        return;
    }
    let Some(works_with) = model.works_with.clone() else {
        return;
    };
    let Some((asked, asker)) = model.waiting.pop_front() else {
        return;
    };
    let mut askers = vec![asker];
    if matches!(asked, Asked::Look) {
        // One look answers all who wait for one next.
        let more = model.waiting.iter();
        let more = more.take_while(|(asked, _)| matches!(asked, Asked::Look));
        let more = more.count();
        askers.extend(model.waiting.drain(..more).map(|(_, asker)| asker));
    }
    model.is_at_work = true;
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let (now, said) = works_with.do_it(asked).await;
        let answers = askers.into_iter().map(|asker| (asker, said.clone()));
        let answers = answers.collect();
        tell::while_running(&keeper, WorkDone { now, answers }).await;
    });
}

impl WorksWith {
    async fn do_it(&self, asked: Asked) -> (AgentList, Said) {
        match asked {
            Asked::Look => (self.look().await, Said::Looked),
            Asked::Save(save) => {
                let (now, saved) = self.save(save).await;
                (now, Said::Saved(saved))
            }
            Asked::Remove(RemoveAgent { shown }) => {
                let list = self.look().await;
                let removed = self
                    .on_disk(move |folders| folders.remove(&list, &shown))
                    .await
                    .unwrap_or_else(|| Err(cut_off()));
                (self.look().await, Said::Removed(removed))
            }
            Asked::Answer(AnswerAboutAgent { shown, answer }) => {
                let list = self.look().await;
                let taken = self.answer(&list, shown, answer).await;
                (self.look().await, Said::Taken(taken))
            }
        }
    }

    async fn on_disk<T: Send + 'static>(
        &self,
        work: impl FnOnce(&AgentFolders) -> T + Send + 'static,
    ) -> Option<T> {
        let folders = Arc::clone(&self.folders);
        let done = runtime::task::spawn_blocking(move || work(&folders)).await;
        done.ok()
    }

    async fn look(&self) -> AgentList {
        let found = self.on_disk(AgentFolders::find).await;
        self.with_standings(found.unwrap_or_default()).await.list()
    }

    /// Asks what the person said about each that needs their word.
    async fn with_standings(&self, mut found: Found) -> Found {
        // All at once: whoever knows the answers looks them up side by side.
        let agents = found.agents.iter_mut();
        let asked = agents.filter(|a| a.standing != Standing::Own).map(|a| {
            let shown = a.shown.clone();
            async move {
                let checked = self
                    .agreements
                    .ask_with_timeout(CheckAgreement { shown }, ANSWER_DEADLINE)
                    .await;
                let said = checked.ok().and_then(|checked| checked.result.ok());
                a.standing = Standing::by(said.as_ref());
            }
        });
        futures::future::join_all(asked).await;
        found
    }

    async fn save(&self, save: SaveAgent) -> (AgentList, Result<FoundAgent, AgentChangeError>) {
        let list = self.look().await;
        let SaveAgent { to, text } = save;
        let is_theirs = match &to {
            SaveAgentTo::New(_) => true,
            SaveAgentTo::Over(over) => {
                let mut agreed = list.all().filter(|found| found.standing.in_force());
                agreed.any(|found| found.shown == *over)
            }
        };
        let saved = self
            .on_disk(move |folders| folders.save(&list, &to, &text))
            .await
            .unwrap_or_else(|| Err(cut_off()));
        let saved = match saved {
            Ok(shown) => {
                if is_theirs {
                    // For one of the person's own it changes nothing. When it
                    // isn't kept the agent waits, which the answer shows.
                    let _ = self.record(shown.clone(), Answer::Use).await;
                }
                Ok(shown)
            }
            Err(error) => Err(error),
        };
        let now = self.look().await;
        let saved = saved.and_then(|shown| {
            let saved = now.all().find(|found| found.shown == shown);
            // Somebody else may have been at it since.
            saved.cloned().ok_or(AgentChangeError::NotFound)
        });
        (now, saved)
    }

    async fn answer(
        &self,
        list: &AgentList,
        shown: FileShown,
        answer: Answer,
    ) -> Result<(), AnswerError> {
        let asks_about = |found: &FoundAgent| found.standing != Standing::Own;
        let is_there = list
            .iter()
            .any(|found| asks_about(found) && found.shown == shown);
        if !is_there {
            return Err(AnswerError::NotAsShown);
        }
        let kept = self.record(shown, answer).await;
        kept.map_err(|reason| AnswerError::NotKept { reason })
    }

    async fn record(&self, shown: FileShown, answer: Answer) -> Result<(), String> {
        let record = RecordAnswer { shown, answer };
        let kept = self.agreements.ask_with_timeout(record, ANSWER_DEADLINE);
        let kept = kept.await.map_err(|error| error.to_string())?;
        kept.result.map_err(|error| error.to_string())
    }
}

/// The work ended without a result.
fn cut_off() -> AgentChangeError {
    AgentChangeError::Failed {
        path: PathBuf::new(),
        reason: "the work was cut off".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::agents::{AgentFile, AgentSource, WhyNoAgent};

    struct Place {
        _host: ActorHost,
        runtime: ActorRuntime,
        _dir: tempfile::TempDir,
        root: PathBuf,
        keeper: ActorHandle,
    }

    const OWN: &str = "own";
    const PROJECT: &str = "shop/.agents/agents";

    fn says(name: &str, does: &str) -> String {
        format!("---\nname: {name}\ndescription: {does}\n---\n{does}\n")
    }

    async fn place() -> Place {
        let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let dir = tempfile::tempdir().expect("a folder");
        let root = dir.path().canonicalize().expect("it is there");
        std::fs::create_dir_all(root.join("shop/.git")).expect("a checkout");
        std::fs::create_dir_all(root.join("shop/api")).expect("a folder in it");
        let folders = AgentFolders::new(root.join("answers.jsonl"))
            .with_own_in(root.join(OWN))
            .with_project(root.join("shop/api"));
        let keeper = AgentKeeper::spawn(&mut runtime, folders).await;
        Place {
            _host: host,
            runtime,
            _dir: dir,
            root,
            keeper,
        }
    }

    impl Place {
        fn write(&self, folder: &str, file: &str, text: &str) -> PathBuf {
            let folder = self.root.join(folder);
            std::fs::create_dir_all(&folder).expect("a folder");
            let path = folder.join(file);
            std::fs::write(&path, text).expect("a file");
            path
        }

        async fn look(&self) -> Arc<AgentList> {
            self.keeper.ask(LookAtAgents).await.expect("an answer").now
        }

        async fn save(&self, to: SaveAgentTo, text: &str) -> Result<FoundAgent, AgentChangeError> {
            let text = text.to_string();
            let saved = self.keeper.ask(SaveAgent { to, text }).await;
            saved.expect("an answer").result
        }

        async fn say(&self, shown: &FileShown, answer: Answer) -> Result<(), AnswerError> {
            let shown = shown.clone();
            let taken = self.keeper.ask(AnswerAboutAgent { shown, answer }).await;
            taken.expect("an answer").result
        }
    }

    fn read(path: &std::path::Path) -> String {
        std::fs::read_to_string(path).expect("it is there")
    }

    #[tokio::test]
    async fn a_projects_agent_is_used_once_the_person_said_so_and_until_it_changes() {
        let place = place().await;
        place.write(OWN, "notes.md", &says("notes", "Take notes."));
        let path = place.write(PROJECT, "deploy.md", &says("deploy", "Ship it."));

        let list = place.look().await;
        assert!(list.get("notes").is_some());
        assert!(list.get("deploy").is_none());
        let waiting: Vec<_> = list.waiting().collect();
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].shown.path, path);

        let shown = waiting[0].shown.clone();
        assert_eq!(place.say(&shown, Answer::Use).await, Ok(()));
        let list = place.look().await;
        assert_eq!(
            list.get("deploy").expect("agreed").standing,
            Standing::Answered(Answer::Use)
        );

        let text = says("deploy", "Ship it.").replace("---\nShip", "provider: far\n---\nShip");
        place.write(PROJECT, "deploy.md", &text);
        let list = place.look().await;
        assert!(list.get("deploy").is_none());
        assert_eq!(list.waiting().count(), 1);
        // The old text can't be agreed to for the new one.
        assert_eq!(
            place.say(&shown, Answer::Use).await,
            Err(AnswerError::NotAsShown)
        );
        assert!(place.look().await.get("deploy").is_none());
    }

    #[tokio::test]
    async fn the_persons_own_has_the_name_and_then_the_closest() {
        let place = place().await;
        place.write(OWN, "a.md", &says("a", "Mine."));
        let theirs = place.write(PROJECT, "a.md", &says("a", "Theirs."));
        let far = place.write(PROJECT, "b.md", &says("b", "Far."));
        place.write("shop/api/.agents/agents", "b.md", &says("b", "Near."));

        let list = place.look().await;
        assert_eq!(list.get("a").expect("mine").source, AgentSource::Own);
        let does: Vec<_> = list.iter().map(|f| f.agent.description.as_str()).collect();
        assert_eq!(does, ["Mine.", "Near."]);
        let taken: Vec<_> = list.problems().iter().map(|p| p.path.clone()).collect();
        assert_eq!(taken, [theirs, far]);
        assert!(matches!(
            list.problems()[0].why,
            WhyNoAgent::NameTaken { .. }
        ));
    }

    #[tokio::test]
    async fn a_form_is_saved_into_the_file_and_not_over_what_changed_since() {
        let place = place().await;
        let path = place.write(
            OWN,
            "a.md",
            "---\ndescription: x # why\ncolor: red\n---\nGo.\n",
        );
        let found = place.look().await.get("a").expect("there").clone();

        let mut agent = found.agent.clone();
        agent.provider = Some("chatgpt/gpt-6-luna".into());
        let text = agent.written_into(&found.text).expect("it is written");
        let to = SaveAgentTo::Over(found.shown.clone());
        let saved = place.save(to.clone(), &text).await.expect("saved");
        assert_eq!(saved.agent, agent);
        assert!(read(&path).contains("x # why\n"), "{}", read(&path));

        // The person's other window still shows the file as it was.
        let refused = place.save(to, "---\ndescription: y\n---\n").await;
        let Err(AgentChangeError::ChangedSince { text: now }) = refused else {
            panic!("{refused:?}");
        };
        assert_eq!(*now, *text);
        assert_eq!(read(&path), text);
    }

    #[tokio::test]
    async fn a_chat_learns_that_its_agent_says_something_else_now() {
        let place = place().await;
        place.write(OWN, "a.md", "---\ndescription: x\ncolor: red\n---\nGo.\n");
        // A chat keeps no setting that means nothing.
        let mut kept = place.look().await.get("a").expect("there").agent.clone();
        kept.unknown.clear();

        place.write(OWN, "a.md", "---\ndescription: x\ncolor: blue\n---\nGo.\n");
        let now = place.look().await.get("a").expect("there").clone();
        assert!(!now.differs_from(&kept));

        place.write(OWN, "a.md", "---\ndescription: x\n---\nStop.\n");
        let now = place.look().await.get("a").expect("there").clone();
        assert!(now.differs_from(&kept));
    }

    #[tokio::test]
    async fn a_chat_learns_that_a_projects_agent_waits_for_a_new_yes() {
        let place = place().await;
        place.write(PROJECT, "a.md", &says("a", "Ship."));
        let shown = place.look().await.waiting().next().expect("it").clone();
        place.say(&shown.shown, Answer::Use).await.expect("kept");
        let list = place.look().await;
        let kept = list.get("a").expect("agreed").agent.clone();
        assert_eq!(list.changed_since(&kept), None);

        place.write(PROJECT, "a.md", &says("a", "Ship it all."));
        let list = place.look().await;
        assert!(list.get("a").is_none());
        let now = list.changed_since(&kept).expect("it has changed");
        assert!(now.standing.asks());
        assert_eq!(list.changed_since(&now.agent), None);
        assert_eq!(list.changed_since(&AgentFile::new("b", "x")), None);
    }

    #[tokio::test]
    async fn the_person_and_the_project_may_each_have_one_of_a_name() {
        let place = place().await;
        let of = SaveAgentTo::New;
        let theirs = place
            .save(of(AgentSource::Project), &says("a", "Theirs."))
            .await
            .expect("saved");
        let mine = place
            .save(of(AgentSource::Own), &says("a", "Mine."))
            .await
            .expect("saved");
        let list = place.look().await;
        assert_eq!(list.get("a").expect("mine").shown, mine.shown);
        assert_eq!(list.problems()[0].path, theirs.shown.path);

        // The hidden one can be changed all the same, and stays agreed to.
        let over = SaveAgentTo::Over(theirs.shown);
        let changed = place.save(over, &says("a", "Theirs, better.")).await;
        let changed = changed.expect("saved");
        assert_eq!(changed.source, AgentSource::Project);
        assert!(changed.standing.in_force());
        std::fs::remove_file(&mine.shown.path).expect("gone");
        assert_eq!(place.look().await.get("a"), Some(&changed));

        // In one place there is one of a name, whatever its file is called.
        place.write(PROJECT, "other.md", &says("b", "x"));
        let again = place.save(of(AgentSource::Project), &says("b", "y")).await;
        assert!(matches!(again, Err(AgentChangeError::NameTaken { .. })));
    }

    #[tokio::test]
    async fn a_new_name_goes_with_a_new_file_name_and_takes_no_other() {
        let place = place().await;
        let a = place.write(OWN, "a.md", &says("a", "x"));
        let b = place.write(OWN, "b.md", &says("b", "x"));
        let own_way = place.write(OWN, "Team.md", &says("c", "x"));
        let list = place.look().await;
        let over = |name| SaveAgentTo::Over(list.get(name).expect("there").shown.clone());

        let taken = place.save(over("a"), &says("b", "x")).await;
        assert_eq!(taken, Err(AgentChangeError::NameTaken { by: b.clone() }));
        assert!(a.exists());

        let saved = place.save(over("a"), &says("d", "x")).await.expect("saved");
        assert_eq!(saved.shown.path, a.with_file_name("d.md"));
        assert!(!a.exists());

        // A file that was never called after its agent keeps its name.
        let saved = place.save(over("c"), &says("e", "x")).await.expect("saved");
        assert_eq!(saved.shown.path, own_way);

        // A file that is no agent's is not written over either.
        let broken = place.write(OWN, "f.md", "not one");
        let refused = place
            .save(SaveAgentTo::New(AgentSource::Own), &says("f", "x"))
            .await;
        assert_eq!(
            refused,
            Err(AgentChangeError::NameTaken { by: broken.clone() })
        );
        assert_eq!(read(&broken), "not one");
    }

    #[tokio::test]
    async fn what_the_person_writes_for_the_project_needs_no_further_word() {
        let place = place().await;
        let new = SaveAgentTo::New(AgentSource::Project);
        let saved = place
            .save(new, &says("deploy", "Ship it."))
            .await
            .expect("saved");
        assert_eq!(saved.standing, Standing::Answered(Answer::Use));
        assert_eq!(saved.shown.path, place.root.join(PROJECT).join("deploy.md"));

        let to = SaveAgentTo::Over(saved.shown);
        let saved = place
            .save(to, &says("deploy", "Ship."))
            .await
            .expect("saved");
        assert_eq!(saved.standing, Standing::Answered(Answer::Use));

        // One line changed in what somebody else wrote is no yes to the rest.
        place.write(PROJECT, "theirs.md", &says("theirs", "Do."));
        let list = place.look().await;
        let shown = list.waiting().next().expect("it waits").shown.clone();
        let to = SaveAgentTo::Over(shown);
        let saved = place
            .save(to, &says("theirs", "Do it."))
            .await
            .expect("saved");
        assert!(saved.standing.asks());
        assert!(place.look().await.get("theirs").is_none());
    }

    #[tokio::test]
    async fn a_file_that_is_broken_is_shown_and_can_be_put_right() {
        let place = place().await;
        place.write(OWN, "a.md", "---\nname: a\n---\n");
        let list = place.look().await;
        let problem = &list.problems()[0];
        assert!(matches!(problem.why, WhyNoAgent::NotAnAgent(_)));
        let (shown, _) = problem.read.clone().expect("it was read");

        let to = SaveAgentTo::Over(shown);
        let refused = place.save(to.clone(), "---\nname: a\n---\nx").await;
        assert!(matches!(refused, Err(AgentChangeError::NotAnAgent(_))));
        place.save(to, &says("a", "x")).await.expect("saved");
        let list = place.look().await;
        assert!(list.get("a").is_some() && list.problems().is_empty());
    }

    #[tokio::test]
    async fn a_file_is_deleted_as_it_was_shown_and_nothing_else_is() {
        let place = place().await;
        let path = place.write(OWN, "a.md", &says("a", "x"));
        let other = place.write("shop", "README.md", "# Shop");
        let shown = place.look().await.get("a").expect("there").shown.clone();

        let remove = |shown| async { place.keeper.ask(RemoveAgent { shown }).await };
        let not_an_agents = FileShown::new(&other, "# Shop");
        let refused = remove(not_an_agents).await.expect("an answer").result;
        assert_eq!(refused, Err(AgentChangeError::NotFound));
        assert!(other.exists());

        place.write(OWN, "a.md", &says("a", "y"));
        let refused = remove(shown).await.expect("an answer").result;
        assert!(matches!(
            refused,
            Err(AgentChangeError::ChangedSince { .. })
        ));

        let shown = place.look().await.get("a").expect("there").shown.clone();
        assert_eq!(remove(shown).await.expect("an answer").result, Ok(()));
        assert!(!path.exists());
    }

    /// A model can change the file behind the link, and a project can have
    /// a link that leads anywhere.
    #[cfg(unix)]
    #[tokio::test]
    async fn links_get_around_nothing() {
        use std::os::unix::fs::symlink;
        let place = place().await;
        let behind = place.write("shop", "agent.md", &says("a", "x"));
        place.write(OWN, "z.md", &says("z", "x"));
        let link = place.root.join(OWN).join("a.md");
        symlink(&behind, &link).expect("a link");
        let secret = place.write("elsewhere", "s.md", &says("s", "x"));
        std::fs::create_dir_all(place.root.join(PROJECT)).expect("a folder");
        symlink(&secret, place.root.join(PROJECT).join("s.md")).expect("a link");

        let list = place.look().await;
        assert!(list.get("a").is_none());
        let shown = list.waiting().next().expect("it waits").shown.clone();
        assert_eq!(shown.leads_to.as_deref(), Some(behind.as_path()));
        assert!(matches!(list.problems()[0].why, WhyNoAgent::LeftOut(_)));

        // What is saved goes to the file, and the link stays one.
        place.say(&shown, Answer::Use).await.expect("kept");
        let saved = place.save(SaveAgentTo::Over(shown), &says("a", "y")).await;
        assert_eq!(
            saved.expect("saved").standing,
            Standing::Answered(Answer::Use)
        );
        assert!(link.is_symlink());
        assert_eq!(read(&behind), says("a", "y"));

        // A folder that leads out of the project gets no new file.
        std::fs::remove_dir_all(place.root.join("shop/.agents")).expect("gone");
        symlink(
            place.root.join("elsewhere"),
            place.root.join("shop/.agents"),
        )
        .expect("a link");
        let new = SaveAgentTo::New(AgentSource::Project);
        let refused = place.save(new, &says("n", "x")).await;
        assert!(
            matches!(refused, Err(AgentChangeError::LeftOut(_))),
            "{refused:?}"
        );
        assert!(!place.root.join("elsewhere/agents").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_new_name_does_not_turn_a_link_into_a_file_nobody_agreed_to() {
        let place = place().await;
        let behind = place.write("shop", "agent.md", &says("a", "x"));
        let kept = place.write(OWN, "b.md", &says("b", "x"));
        let link = kept.with_file_name("a.md");
        std::os::unix::fs::symlink(&behind, &link).expect("a link");
        let shown = place
            .look()
            .await
            .waiting()
            .next()
            .expect("it waits")
            .shown
            .clone();

        let saved = place.save(SaveAgentTo::Over(shown), &says("c", "x")).await;
        let saved = saved.expect("saved");
        assert_eq!(saved.shown.path, link);
        assert!(saved.standing.asks());
        assert!(link.is_symlink() && !kept.with_file_name("c.md").exists());
        assert_eq!(read(&behind), says("c", "x"));
        assert!(place.look().await.get("c").is_none());
    }

    #[tokio::test]
    async fn a_text_too_large_to_be_read_again_is_not_saved() {
        let place = place().await;
        let new = SaveAgentTo::New(AgentSource::Own);
        let refused = place.save(new, &says("a", &"x".repeat(70_000))).await;
        assert!(
            matches!(refused, Err(AgentChangeError::LeftOut(_))),
            "{refused:?}"
        );
        assert!(place.look().await.iter().next().is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_file_is_as_private_as_it_was_and_one_that_is_kept_as_it_is_stays() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |path: &std::path::Path| {
            let of = std::fs::metadata(path).expect("it is there").permissions();
            of.mode() & 0o777
        };
        let place = place().await;
        let new = SaveAgentTo::New(AgentSource::Own);
        let saved = place.save(new, &says("a", "x")).await.expect("saved");
        let path = saved.shown.path.clone();
        assert_eq!(mode(&path), 0o600);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).expect("set");
        let to = SaveAgentTo::Over(saved.shown);
        let saved = place.save(to, &says("a", "y")).await.expect("saved");
        assert_eq!(mode(&path), 0o640);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o440)).expect("set");
        let to = SaveAgentTo::Over(saved.shown);
        let refused = place.save(to, &says("a", "z")).await;
        assert!(
            matches!(refused, Err(AgentChangeError::Failed { .. })),
            "{refused:?}"
        );
        assert_eq!(read(&path), says("a", "y"));
    }

    #[tokio::test]
    async fn many_who_ask_at_once_each_get_an_answer_in_turn() {
        let place = place().await;
        let names: Vec<_> = (0..20).map(|n| format!("a{n}")).collect();
        let new = SaveAgentTo::New(AgentSource::Own);
        let texts: Vec<_> = names.iter().map(|name| says(name, "x")).collect();
        let saves = texts.iter().map(|text| place.save(new.clone(), text));
        let looks = (0..20).map(|_| place.look());
        let (saves, looks) = tokio::join!(
            futures::future::join_all(saves),
            futures::future::join_all(looks)
        );
        assert!(saves.iter().all(Result::is_ok));
        assert_eq!(looks.len(), 20);
        assert_eq!(place.look().await.usable().count(), 20);
    }

    #[tokio::test]
    async fn an_agent_from_a_form_is_a_file_like_any_other() {
        let place = place().await;
        let mut agent = AgentFile::new("reviewer", "Looks for faults: all of them.");
        agent.tools = Some(vec!["read_file".into()]);
        let text = agent.to_text().expect("it can be one");
        let new = SaveAgentTo::New(AgentSource::Own);
        assert_eq!(place.save(new, &text).await.expect("saved").agent, agent);
    }

    #[tokio::test]
    async fn whoever_subscribed_is_told_of_a_change_and_of_nothing_else() {
        #[acton_actor]
        struct Listener;
        let mut place = place().await;
        let (tell, mut told) = tokio::sync::mpsc::unbounded_channel();
        let mut listener = place.runtime.new_actor::<Listener>();
        listener.act_on::<AgentsChanged>(move |_, ctx| {
            let _ = tell.send(ctx.message().now.iter().count());
            Reply::ready()
        });
        listener.handle().subscribe::<AgentsChanged>().await;
        let _listener = listener.start().await;

        place.look().await;
        place.write(OWN, "a.md", &says("a", "x"));
        place.look().await;
        place.look().await;
        place.write(OWN, "b.md", &says("b", "x"));
        place.look().await;
        assert_eq!(told.recv().await, Some(1));
        assert_eq!(told.recv().await, Some(2));
        assert!(told.try_recv().is_err());
    }
}
