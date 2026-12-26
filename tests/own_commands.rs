//! A front end of its own, outside the CLI, that lets the person run
//! commands: it uses only what `acton_ai::shell` makes public.

mod mock_llm;

use std::time::Duration;

use acton_ai::memory::note::{self, Noted};
use acton_ai::prelude::*;
use acton_ai::shell::{
    command_in, CommandEnded, CommandPrinted, CommandStarted, Ending, OutputShown, RunCommand,
    Shell, ShellOptions, StopCommand, NOTE_OPENING,
};
use mock_llm::{runtime_pointed_at, MockServer, Round};
use tokio::sync::mpsc;
use tokio::time::timeout;

/// Long enough for anything that is going to happen.
const PATIENCE: Duration = Duration::from_secs(20);

/// Stands in for an application's window.
#[acton_actor]
struct Window {
    conversation: Option<Conversation>,
    /// What the window shows.
    shows: Vec<String>,
    /// Told of each command that is over, with what the window shows by
    /// then.
    over: Option<mpsc::UnboundedSender<(CommandEnded, Vec<String>)>>,
}

async fn window(
    runtime: &mut ActorRuntime,
    conversation: &Conversation,
) -> (
    ActorHandle,
    mpsc::UnboundedReceiver<(CommandEnded, Vec<String>)>,
) {
    let (over, ended) = mpsc::unbounded_channel();
    let mut window = runtime.new_actor::<Window>();
    window.model.conversation = Some(conversation.clone());
    window.model.over = Some(over);
    window.mutate_on_sync::<CommandStarted>(|actor, ctx| {
        actor
            .model
            .shows
            .push(format!("$ {}", ctx.message().command));
    });
    window.mutate_on::<CommandPrinted>(|actor, ctx| {
        let printed = ctx.message();
        for line in &printed.lines {
            actor.model.shows.push(line.text().trim_end().to_string());
        }
        let shown = OutputShown {
            id: printed.id.clone(),
        };
        let shell = ctx.reply_envelope();
        Reply::pending(async move { shell.send(shown).await })
    });
    window.mutate_on::<CommandEnded>(|actor, ctx| {
        let ended = ctx.message().clone();
        let conversation = actor.model.conversation.clone();
        let over = actor.model.over.clone();
        let shows = actor.model.shows.clone();
        Reply::pending(async move {
            if let (Some(conversation), Some(note)) = (conversation, &ended.note) {
                conversation.note(note.as_str()).await;
            }
            if let Some(over) = over {
                let _ = over.send((ended, shows));
            }
        })
    });
    (window.start().await, ended)
}

#[tokio::test]
async fn an_application_runs_a_command_and_the_model_reads_it_with_the_next_message() {
    let server = MockServer::start(vec![Round::text("It says hello.")]).await;
    let ai = runtime_pointed_at(&server, "own-commands").await;
    let conversation = ai.conversation().build().await;
    let mut runtime = ai.runtime().clone();
    let (window, mut ended) = window(&mut runtime, &conversation).await;
    let dir = tempfile::tempdir().expect("a directory");
    let shell = Shell::start(&mut runtime, ShellOptions::new().dir(dir.path())).await;

    let command = command_in("!echo hello there").expect("a command");
    let run = RunCommand::new(command, &window).room(100, 30);
    let id = run.id().clone();
    shell.send(run).await;

    let (over, shows) = timeout(PATIENCE, ended.recv())
        .await
        .expect("the command ends")
        .expect("the window runs");
    assert_eq!(over.id, id);
    assert_eq!(over.ending, Ending::Exited(Some(0)));
    assert_eq!(over.shared.left_out, 0);
    assert_eq!(shows, ["$ echo hello there", "hello there"]);
    assert_eq!(
        server.request_count(),
        0,
        "running it asks the model nothing"
    );
    // Stopping what is over is harmless.
    shell.send(StopCommand { id }).await;

    conversation
        .send("What did it say?")
        .await
        .expect("an answer");
    let asked = server.requests()[0].to_string();
    let note = asked
        .find(NOTE_OPENING)
        .expect("the model is sent the note");
    let question = asked.find("What did it say?").expect("and the question");
    assert!(note < question, "{asked}");
    assert!(asked.contains("$ echo hello there"), "{asked}");

    // A window that opens the saved chat tells the two apart.
    let history = conversation.history();
    let ran = note::read(&history[0]).expect("a user message");
    assert!(!ran.asks);
    let [Noted::Command(ran)] = ran.notes.as_slice() else {
        panic!("{ran:?}");
    };
    assert_eq!(ran.command, "echo hello there");
    assert_eq!(ran.printed, "hello there");
    assert_eq!(ran.ending, Some(Ending::Exited(Some(0))));
    let asked = note::read(&history[1]).expect("a user message");
    assert!(asked.asks && asked.notes.is_empty());
    assert_eq!(asked.words, "What did it say?");
    assert_eq!(note::read(&history[2]), None, "the answer");

    shell.stop().await.expect("the shell stops");
    ai.shutdown().await.expect("a clean shutdown");
}
