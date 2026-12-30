//! Chats that share a spending cap and wait for each other near it.
//!
//! The cap has room for the worst case of one request and not for two, and
//! one of the chats asks for an answer that never ends by itself. Whatever is
//! asked beside it has to wait, until that chat is stopped.

mod mock_llm;

use acton_ai::messages::TurnLifecycle;
use acton_ai::prelude::*;
use acton_ai::session::chat::{Stop, Submit, CLOSE_LIMIT};
use acton_ai::session::note::Ending;
use acton_ai::session::row::{Question, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::{Step, View};
use mock_llm::{provider_toml, MockServer, Round};
use serde_json::json;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Notify};
use tokio::time::{sleep, timeout};

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// The agent a chat can hand a part of its work to.
const SCOUT: &str = "scout";

/// Holds a call back until it is let go.
#[derive(Clone, Default)]
struct Gate {
    reached: Arc<Notify>,
    opens: Arc<Notify>,
}

struct Place {
    ai: ActonAI,
    sessions: ActorHandle,
    server: MockServer,
    /// Where the call of the agent stands until it is let go.
    gate: Gate,
}

/// An answer of one word that then stays on its way for longer than any test
/// runs.
fn endless() -> Round {
    Round::text_by_word("one two").paced(Duration::from_secs(600))
}

fn calls_the_scout() -> Round {
    Round::tool_call("call_1", SCOUT, json!({ "task": "look around" }))
}

impl Place {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let toml = format!(
            "{}max_tokens = 50000\n\
             [providers.claude.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n\
             [budget]\ntotal_usd = 1.0\n",
            provider_toml("claude", &server, "sonnet"),
        );
        let config = acton_ai::config::from_str(&toml).expect("the config parses");
        let gate = Gate::default();
        let held = gate.clone();
        let ai = ActonAI::builder()
            .app_name("chat-session-room")
            .apply_config(config)
            .expect("the config applies")
            .on_tool_approval(move |_: ToolInvocation| {
                let held = held.clone();
                async move {
                    held.reached.notify_one();
                    held.opens.notified().await;
                    ApprovalDecision::Approve
                }
            })
            .launch()
            .await
            .expect("it launches");
        let sessions = Sessions::start(&ai).await;
        Self {
            ai,
            sessions,
            server,
            gate,
        }
    }

    /// The agent, with a task that may take `limit`.
    async fn scout(&self, limit: Duration) -> Delegate {
        let config = AgentConfig::new("You look around.").with_name(SCOUT);
        let agent = Agent::create(&self.ai, config).expect("it is in order");
        Delegate::new(SCOUT, "Looks around.", &agent.start().await).timeout(limit)
    }

    async fn open_with(&self, chat: ConversationBuilder) -> Session {
        let conversation = chat.build().await;
        OpenSession::new(&self.ai, &conversation)
            .ask(&self.sessions)
            .await
            .expect("the session starts")
    }

    /// A chat whose requests wait, with the agent.
    async fn open(&self) -> Session {
        let scout = self.scout(PATIENCE).await;
        let chat = self.ai.conversation().wait_for_room();
        self.open_with(chat.with_delegate(scout).expect("the name is free"))
            .await
    }

    /// A chat that takes all the room there is.
    async fn one_on_its_way(&self) -> Session {
        let before = self.server.request_count();
        let chat = self.open().await;
        say(&chat, "go on for ever").await;
        once(&chat, |view| step(view) == Some(Step::Answering)).await;
        assert_eq!(self.server.request_count(), before + 1);
        chat
    }

    /// A chat with an agent at work whose request waits, and the one it
    /// waits for.
    async fn an_agent_that_waits(&self) -> (Session, Session) {
        let chat = self.open().await;
        say(&chat, "look around").await;
        soon(self.gate.reached.notified()).await;
        let other = self.one_on_its_way().await;
        self.gate.opens.notify_one();
        let view = once(&chat, |view| agents_waiting(view) == 1).await;
        // The turn itself works: its call runs.
        assert_eq!(step(&view), Some(Step::Working));
        (chat, other)
    }

    /// Another chat that waits behind those that wait already. It is served
    /// once `other` is stopped, unless one that is gone keeps a place.
    async fn the_next_is_served(&self, other: &Session) {
        let next = self.open().await;
        say(&next, "and now?").await;
        once(&next, |view| step(view) == Some(Step::WaitingForRoom)).await;
        let asked = self.server.request_count();
        stop(other).await;
        let view = once(&next, |view| view.turn.is_none() && view.rows.len() == 2).await;
        assert_eq!(answer(&view), (Ending::Complete, "Here."));
        assert_eq!(self.server.request_count(), asked + 1);
    }
}

async fn soon<T>(what: impl Future<Output = T>) -> T {
    timeout(PATIENCE, what).await.expect("it happens")
}

async fn say(session: &Session, text: &str) {
    let chat = session.running().await.expect("it runs");
    let submitted = chat.ask(Submit::new(Question::new(text))).await;
    assert_eq!(submitted.expect("it answers").refused, None);
}

/// Stops the turn that runs, and waits until it is over.
async fn stop(session: &Session) {
    let row = session.view().turn.expect("a turn runs").row;
    let chat = session.running().await.expect("it runs");
    chat.send(Stop { row }).await;
    let view = once(session, |view| view.turn.is_none()).await;
    assert_eq!(answer(&view).0, Ending::Stopped);
}

/// The first view that is as `wanted`.
async fn once(session: &Session, wanted: impl Fn(&View) -> bool + Sync) -> View {
    let mut watch = session.watch();
    let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
    match seen {
        Ok(view) => view.expect("the session is there").clone(),
        Err(_) => panic!("it did not come to that: {:#?}", session.view()),
    }
}

fn step(view: &View) -> Option<Step> {
    view.turn.as_ref().map(|turn| turn.step)
}

fn agents_waiting(view: &View) -> usize {
    let turn = view.turn.as_ref();
    turn.map_or(0, |turn| turn.agents_waiting_for_room)
}

/// How the last answer ended, and what it says.
fn answer(view: &View) -> (Ending, &str) {
    match view.rows.last().map(|row| &row.what) {
        Some(What::Answer(answer)) => (answer.ending, &answer.text),
        other => panic!("no answer: {other:?}"),
    }
}

#[tokio::test]
async fn a_chat_shows_that_it_waits_and_goes_on_by_itself() {
    let place = Place::new(vec![endless(), Round::text("Here.")]).await;
    let other = place.one_on_its_way().await;
    let chat = place.open().await;

    say(&chat, "one").await;
    let view = once(&chat, |view| step(view) == Some(Step::WaitingForRoom)).await;
    assert_eq!(agents_waiting(&view), 0);
    assert_eq!(place.server.request_count(), 1, "nothing was sent for it");

    stop(&other).await;
    let view = once(&chat, |view| view.turn.is_none() && view.rows.len() == 2).await;
    assert_eq!(answer(&view), (Ending::Complete, "Here."));
}

#[tokio::test]
async fn a_chat_that_was_not_told_to_wait_is_refused() {
    let place = Place::new(vec![endless()]).await;
    let _other = place.one_on_its_way().await;
    let chat = place.open_with(place.ai.conversation()).await;

    say(&chat, "one").await;
    let view = once(&chat, |view| view.last_turn.is_some()).await;
    let ended = view.last_turn.expect("it ended");
    let refused = ended.result.as_ref().expect_err("there is no room");
    assert!(
        matches!(refused.kind, ActonAIErrorKind::OthersOnTheirWay(_)),
        "{refused}"
    );
}

#[tokio::test]
async fn stopping_a_chat_that_waits_gives_up_its_place() {
    let place = Place::new(vec![endless(), Round::text("Here.")]).await;
    let other = place.one_on_its_way().await;
    let chat = place.open().await;
    say(&chat, "one").await;
    once(&chat, |view| step(view) == Some(Step::WaitingForRoom)).await;

    stop(&chat).await;

    place.the_next_is_served(&other).await;
}

#[tokio::test]
async fn closing_a_chat_that_waits_gives_up_its_place() {
    let place = Place::new(vec![endless(), Round::text("Here.")]).await;
    let other = place.one_on_its_way().await;
    let chat = place.open().await;
    say(&chat, "one").await;
    once(&chat, |view| step(view) == Some(Step::WaitingForRoom)).await;

    let left = soon(chat.close(CLOSE_LIMIT)).await;
    assert_eq!(answer(&left).0, Ending::Left);

    place.the_next_is_served(&other).await;
}

#[tokio::test]
async fn stopping_a_chat_gives_up_the_place_of_its_agent() {
    let place = Place::new(vec![calls_the_scout(), endless(), Round::text("Here.")]).await;
    let (chat, other) = place.an_agent_that_waits().await;

    stop(&chat).await;

    place.the_next_is_served(&other).await;
}

#[tokio::test]
async fn closing_a_chat_gives_up_the_place_of_its_agent() {
    let place = Place::new(vec![calls_the_scout(), endless(), Round::text("Here.")]).await;
    let (chat, other) = place.an_agent_that_waits().await;

    let left = soon(chat.close(CLOSE_LIMIT)).await;
    assert_eq!(answer(&left).0, Ending::Left);

    place.the_next_is_served(&other).await;
}

#[tokio::test]
async fn an_agent_that_waited_goes_on_and_its_chat_shows_it() {
    let script = vec![
        calls_the_scout(),
        endless(),
        Round::text("A lake."),
        Round::text("There is a lake."),
    ];
    let place = Place::new(script).await;
    let (chat, other) = place.an_agent_that_waits().await;

    stop(&other).await;

    let view = once(&chat, |view| view.turn.is_none()).await;
    assert_eq!(answer(&view), (Ending::Complete, "There is a lake."));
}

/// Passes on what the turns do about room.
#[acton_actor]
struct Hears {
    told: Option<mpsc::UnboundedSender<Heard>>,
}

#[derive(Debug, PartialEq, Eq)]
enum Heard {
    Waits(TurnId, Option<TurnId>),
    Over(TurnId, Option<TurnId>),
}

async fn listen(ai: &ActonAI) -> mpsc::UnboundedReceiver<Heard> {
    let (told, heard) = mpsc::unbounded_channel();
    let mut hears = ai.runtime().clone().new_actor::<Hears>();
    hears.model.told = Some(told);
    hears.act_on_sync::<TurnLifecycle>(|actor, ctx| {
        let heard = match ctx.message().clone() {
            TurnLifecycle::WaitingForRoom {
                turn_id, begun_by, ..
            } => Heard::Waits(turn_id, begun_by),
            TurnLifecycle::WaitForRoomOver {
                turn_id, begun_by, ..
            } => Heard::Over(turn_id, begun_by),
            _ => return,
        };
        let told = actor.model.told.as_ref().expect("it was set");
        told.send(heard).expect("the test listens");
    });
    hears.handle().subscribe::<TurnLifecycle>().await;
    hears.start().await;
    heard
}

#[tokio::test]
async fn only_a_request_that_has_to_wait_is_announced() {
    let script = vec![Round::text("At once."), endless(), Round::text("Later.")];
    let place = Place::new(script).await;
    let mut heard = listen(&place.ai).await;

    let there_is_room = place.ai.prompt("go").wait_for_room().collect().await;
    assert_eq!(there_is_room.expect("an answer").text, "At once.");
    let other = place.one_on_its_way().await;

    let waits = tokio::spawn(place.ai.prompt("go").wait_for_room().collect());
    // The first that is heard of is the one that waits.
    let Some(Heard::Waits(turn, None)) = soon(heard.recv()).await else {
        panic!("a request that found room was announced");
    };
    stop(&other).await;
    let served = soon(waits).await.expect("no panic").expect("an answer");
    assert_eq!(served.text, "Later.");
    assert_eq!(soon(heard.recv()).await, Some(Heard::Over(turn, None)));
}

#[tokio::test]
async fn time_spent_waiting_for_room_is_not_the_tasks() {
    let script = vec![
        calls_the_scout(),
        endless(),
        Round::text("A lake."),
        Round::text("There is a lake."),
    ];
    let place = Place::new(script).await;
    let mut heard = listen(&place.ai).await;
    let limit = Duration::from_millis(1500);
    let turn = TurnId::new();
    let asks = place.ai.prompt("look around").turn_id(turn.clone());
    let asks = asks.with_delegate(place.scout(limit).await).wait_for_room();
    let answered = tokio::spawn(asks.collect());
    soon(place.gate.reached.notified()).await;
    let other = place.one_on_its_way().await;
    place.gate.opens.notify_one();

    let Some(Heard::Waits(agents, Some(begun_by))) = soon(heard.recv()).await else {
        panic!("the wait of an agent's turn names the turn it works for");
    };
    assert_eq!(begun_by, turn);
    // Longer than the task is given.
    sleep(limit + Duration::from_secs(1)).await;
    stop(&other).await;

    let answer = soon(answered).await.expect("no panic").expect("an answer");
    let task = &answer.tool_calls[0].result;
    let said = json!({"answer": "A lake.", "truncated": false});
    assert_eq!(*task, Ok(said));
    let over = Heard::Over(agents, Some(turn));
    assert_eq!(soon(heard.recv()).await, Some(over));
}
