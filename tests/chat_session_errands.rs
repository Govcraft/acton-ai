//! What a front end does itself, in its place among what waits.

mod mock_llm;

use std::time::Duration;

use acton_ai::input::{MessageQueue, Waiting};
use acton_ai::prelude::*;
use acton_ai::session::chat::{Clear, Resume, Submit, TakeBack, TryAgain, CLOSE_LIMIT};
use acton_ai::session::errand::{Errand, ErrandOver, YourTurn};
use acton_ai::session::next::NextIsSentWith;
use acton_ai::session::row::{Question, RowId, What};
use acton_ai::session::sessions::{OpenSession, Session, Sessions};
use acton_ai::session::view::View;
use mock_llm::{runtime_pointed_at, MockServer, Round};
use tokio::sync::mpsc;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(30);

/// Says when its turn has come.
#[acton_actor]
struct FrontEnd;

struct App {
    server: MockServer,
    session: Session,
    front_end: ActorHandle,
    turns: mpsc::UnboundedReceiver<YourTurn>,
    ai: ActonAI,
}

impl App {
    async fn new(script: Vec<Round>) -> Self {
        let server = MockServer::start(script).await;
        let ai = runtime_pointed_at(&server, "chat-session-errands").await;
        let conversation = ai.conversation().build().await;
        let sessions = Sessions::start(&ai).await;
        let session = OpenSession::new(&ai, &conversation).ask(&sessions).await;
        let (tells, turns) = mpsc::unbounded_channel();
        let mut front_end = ai.runtime().clone().new_actor::<FrontEnd>();
        front_end.mutate_on_sync::<YourTurn>(move |_, ctx| {
            let _ = tells.send(ctx.message().clone());
        });
        Self {
            server,
            session: session.expect("the session starts"),
            front_end: front_end.start().await,
            turns,
            ai,
        }
    }

    async fn chat(&self) -> ActorHandle {
        self.session.running().await.expect("it runs")
    }

    async fn say(&self, text: &str) {
        let submit = Submit::new(Question::new(text));
        let submitted = self.chat().await.ask(submit).await;
        assert_eq!(submitted.expect("it answers").refused, None);
    }

    async fn wants(&self, text: &str) -> RowId {
        let errand = Errand::new(text, &self.front_end);
        let sent = self.chat().await.ask(errand).await.expect("it answers");
        assert_eq!(sent.refused, None);
        sent.row
    }

    async fn turn(&mut self) -> YourTurn {
        let turn = timeout(PATIENCE, self.turns.recv()).await;
        turn.expect("in time").expect("the front end is there")
    }

    async fn over(&self, row: RowId) {
        self.chat().await.send(ErrandOver { row }).await;
    }

    async fn once(&self, wanted: impl Fn(&View) -> bool + Sync) -> View {
        let mut watch = self.session.watch();
        let seen = timeout(PATIENCE, watch.wait_for(|view| wanted(view))).await;
        match seen {
            Ok(view) => view.expect("the session is there").clone(),
            Err(_) => panic!("it did not come to that: {:#?}", self.session.view()),
        }
    }

    /// The chat with so many rows, and nothing that runs.
    async fn at_rest(&self, rows: usize) -> Vec<String> {
        let there =
            |view: &View| view.rows.len() == rows && view.turn.is_none() && view.errand.is_none();
        let view = self.once(there).await;
        let read = view.rows.iter().map(|row| match &row.what {
            What::Question(asked) => format!("> {}", asked.text),
            What::Answer(answer) => answer.text.to_string(),
            other => format!("{other:?}"),
        });
        read.collect()
    }
}

fn slow(text: &str) -> Round {
    Round::text_by_word(text).paced(Duration::from_millis(150))
}

#[tokio::test]
async fn an_errand_waits_for_its_turn_and_what_follows_waits_for_it() {
    let mut app = App::new(vec![slow("One by one."), Round::text("Two.")]).await;
    app.say("one").await;
    let dropped = app.wants("/history").await;
    let receipt = app.wants("/receipt").await;
    app.say("two").await;

    let view = app.session.view();
    let waits: Vec<_> = view.queue.waiting().iter().collect();
    assert_eq!((&*waits[1].text, waits[1].errand), ("/receipt", true));
    assert!(!waits[2].errand);
    app.chat().await.send(TakeBack { row: dropped }).await;

    let turn = app.turn().await;
    assert_eq!((&turn.row, &*turn.text), (&receipt, "/receipt"));
    let view = app.once(|view| view.errand.is_some()).await;
    assert_eq!(view.errand.expect("it is done now").row, receipt);
    assert_eq!((view.rows.len(), view.queue.waiting().len()), (2, 1));
    // The front end can read there how the chat is set, to do it.
    let said = app.chat().await.ask(NextIsSentWith).await;
    assert!(said.expect("it answers").result.is_ok());
    // Another name ends nothing.
    app.over(RowId::new()).await;
    assert!(app.session.view().errand.is_some());
    assert_eq!(app.server.requests().len(), 1);

    app.over(receipt).await;
    let read = app.at_rest(4).await;
    assert_eq!(read, ["> one", "One by one.", "> two", "Two."]);
}

#[tokio::test]
async fn an_errand_may_clear_the_chat_before_what_waits() {
    let mut app = App::new(vec![slow("One by one."), Round::text("Two.")]).await;
    app.say("one").await;
    let clear = app.wants("/clear").await;
    app.say("two").await;

    app.turn().await;
    let cleared = app.chat().await.ask(Clear).await.expect("it answers");
    assert!(cleared.done);
    app.over(clear).await;
    assert_eq!(app.at_rest(2).await, ["> two", "Two."]);
    assert!(!app.server.requests()[1].to_string().contains("One by one."));
}

#[tokio::test]
async fn an_errand_may_be_another_try_at_the_question() {
    let mut app = App::new(vec![slow("One by one."), Round::text("Again.")]).await;
    app.say("one").await;
    app.wants("/retry").await;
    app.turn().await;
    assert!(app.session.view().retry().is_some());
    app.chat().await.send(TryAgain).await;
    assert_eq!(app.at_rest(4).await[3], "Again.");
}

#[tokio::test]
async fn an_errand_ends_with_its_front_end_a_restart_or_the_chat() {
    let mut app = App::new(["One.", "Two."].map(Round::text).into()).await;
    // Nothing runs, so it begins at once. A session that starts again goes
    // on with what waits.
    app.wants("/again").await;
    app.turn().await;
    app.say("one").await;
    app.chat().await.stop().await.expect("it stops");
    assert_eq!(app.at_rest(2).await, ["> one", "One."]);

    app.wants("/again").await;
    app.turn().await;
    app.say("two").await;
    app.front_end.stop().await.expect("it stops");
    assert_eq!(app.at_rest(4).await[3], "Two.");

    // This one is gone already.
    app.wants("/again").await;
    app.at_rest(4).await;
}

#[tokio::test]
async fn an_errand_moves_with_the_queue_to_another_session() {
    let mut app = App::new(vec![Round::text("One.")]).await;
    let mut queue = MessageQueue::default();
    queue.push(Waiting::new(RowId::new(), "/receipt").as_errand());
    queue.push(Waiting::new(RowId::new(), "one"));
    let conversation = app.ai.conversation().build().await;
    let sessions = Sessions::start(&app.ai).await;
    let open = OpenSession::new(&app.ai, &conversation).with_queue(queue.carried());
    app.session = open.ask(&sessions).await.expect("the session starts");

    let waits = app.session.view().queue.waiting()[0].clone();
    let errand = Errand::from_queue(&waits, &app.front_end);
    let sent = app.chat().await.ask(errand).await.expect("it answers");
    assert_eq!((sent.row, sent.refused), (waits.id.clone(), None));
    assert_eq!(app.session.view().queue.waiting().len(), 2);
    app.chat().await.send(Resume).await;
    assert_eq!(app.turn().await.row, waits.id);
    app.over(waits.id).await;
    assert_eq!(app.at_rest(2).await, ["> one", "One."]);
}

#[tokio::test]
async fn a_chat_that_closes_does_not_wait_for_an_errand() {
    let mut app = App::new(Vec::new()).await;
    app.wants("/login").await;
    app.turn().await;
    let closed = timeout(PATIENCE / 6, app.session.close(CLOSE_LIMIT)).await;
    assert!(closed.expect("at once").errand.is_none());
}
