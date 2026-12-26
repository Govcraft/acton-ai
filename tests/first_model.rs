//! Setting up a first model through the library, as a front end does.

use std::time::Duration;

use acton_ai::first_model::{
    Asked, Choice, CreateError, FirstModel, ListModels, ModelsListed, Notes, Provider, Server,
    ServerAddress, ServerAnswer, Starter, Writing,
};
use acton_ai::prelude::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// A server that gives every request this answer, and passes on what it
/// was sent.
async fn answering(status: &str, body: &str) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = format!("http://{}", listener.local_addr().expect("an address"));
    let answer = format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    );
    let (heard, requests) = mpsc::channel(8);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut request = vec![0; 4096];
            let read = stream.read(&mut request).await.unwrap_or(0);
            let _ = heard.try_send(String::from_utf8_lossy(&request[..read]).into_owned());
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });
    (address, requests)
}

fn compatible(address: &str) -> Server {
    Server::OpenaiCompatible(ServerAddress::parse(address).expect("an address"))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_is_asked_for_its_models_without_a_key() {
    let (_host, mut actors) = ActorHost::launch().await.expect("the actors");
    let first = FirstModel::start(&mut actors).await;

    let (address, mut requests) = answering(
        "200 OK",
        r#"{"data": [{"id": "gemma"}, {"id": "embed-x"}]}"#,
    )
    .await;
    let answer = first.models_of(&compatible(&address)).await.expect("asked");
    let ServerAnswer::Models(models) = answer else {
        panic!("a list: {answer:?}");
    };
    let names: Vec<_> = models.iter().map(|model| model.name.as_str()).collect();
    assert_eq!(names, ["gemma"]);
    let request = requests.recv().await.expect("a request").to_lowercase();
    assert!(request.starts_with("get /models "), "{request}");
    assert!(!request.contains("authorization"), "{request}");

    let (address, _requests) = answering("200 OK", r#"{"models": []}"#).await;
    let ollama = Server::Ollama(ServerAddress::parse(&address).expect("an address"));
    assert_eq!(
        first.models_of(&ollama).await.expect("asked"),
        ServerAnswer::Models(Vec::new())
    );

    for (status, body, expected) in [
        ("401 Unauthorized", "{}", ServerAnswer::WantsKey),
        ("403 Forbidden", "{}", ServerAnswer::WantsKey),
        ("404 Not Found", "{}", ServerAnswer::NotAList),
        ("200 OK", "<html>", ServerAnswer::NotAList),
        ("200 OK", "{}", ServerAnswer::NotAList),
    ] {
        let (address, _requests) = answering(status, body).await;
        let answer = first.models_of(&compatible(&address)).await.expect("asked");
        assert_eq!(answer, expected, "{status} {body}");
    }

    // A port that was free a moment ago: nothing listens there.
    let gone = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let address = format!("http://{}", gone.local_addr().expect("an address"));
    drop(gone);
    assert_eq!(
        first.models_of(&compatible(&address)).await.expect("asked"),
        ServerAnswer::Unreachable
    );
    actors.shutdown_all().await.expect("a clean stop");
}

/// A front end that is an actor: the answer comes to its own mailbox.
#[acton_actor]
struct Window {
    first: Option<ActorHandle>,
    heard: Option<mpsc::Sender<ModelsListed>>,
}

#[acton_message]
struct AskFor(Server);

#[tokio::test(flavor = "multi_thread")]
async fn an_actor_gets_the_answer_in_its_mailbox() {
    let (_host, mut actors) = ActorHost::launch().await.expect("the actors");
    let first = FirstModel::start(&mut actors).await;
    let (address, _requests) = answering("200 OK", r#"{"data": [{"id": "gemma"}]}"#).await;
    let (heard, mut answers) = mpsc::channel(1);

    let mut window = actors.new_actor::<Window>();
    window.model.first = Some(first.handle().clone());
    window.model.heard = Some(heard);
    window
        .mutate_on::<AskFor>(|actor, ctx| {
            let server = ctx.message().0.clone();
            let to = actor.model.first.as_ref().map(ActorHandle::reply_address);
            let envelope = actor.handle().create_envelope(to);
            Reply::pending(async move { envelope.send(ListModels { server }).await })
        })
        .mutate_on_sync::<ModelsListed>(|actor, ctx| {
            if let Some(heard) = &actor.model.heard {
                let _ = heard.try_send(ctx.message().clone());
            }
        });
    let window = window.start().await;

    let server = compatible(&address);
    window.send(AskFor(server.clone())).await;
    let listed = tokio::time::timeout(Duration::from_secs(10), answers.recv())
        .await
        .expect("in time")
        .expect("an answer");
    assert_eq!(listed.server, server);
    assert!(matches!(listed.answer, ServerAnswer::Models(models) if models.len() == 1));
    actors.shutdown_all().await.expect("a clean stop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_does_not_wait_for_a_server_that_says_nothing() {
    let (_host, mut actors) = ActorHost::launch().await.expect("the actors");
    let first = FirstModel::start(&mut actors).await;
    // Takes the connection and never answers.
    let silent = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let server = compatible(&format!(
        "http://{}",
        silent.local_addr().expect("an address")
    ));
    let asking = tokio::spawn({
        let first = first.clone();
        async move { first.models_of(&server).await }
    });
    let _connection = silent.accept().await.expect("it is asked");

    let started = std::time::Instant::now();
    actors.shutdown_all().await.expect("a clean stop");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the server's own limit is four seconds"
    );
    assert!(asking.await.expect("no panic").is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_file_goes_where_the_caller_says_and_loads() {
    let (_host, mut actors) = ActorHost::launch().await.expect("the actors");
    let first = FirstModel::start(&mut actors).await;
    let folder = tempfile::tempdir().expect("a folder");
    let file = folder.path().join("my-app/config.toml");
    let starter = Starter::new(Provider::Openai, "a-model").expect("a model");
    let notes = Notes {
        above: "# Written by my app.".to_owned(),
        ..Notes::default()
    };

    let text = first
        .create(&file, &starter, notes.clone())
        .await
        .expect("created");
    assert!(text.starts_with("# Written by my app.\n\ndefault_provider"));
    let config = acton_ai::config::from_path(&file).expect("it loads");
    assert_eq!(config.providers["openai"].model, "a-model");

    assert_eq!(
        first.create(&file, &starter, notes).await,
        Err(CreateError::AlreadyThere(file))
    );
    actors.shutdown_all().await.expect("a clean stop");
}

/// From the first look to the written file, through an actor that holds
/// the choosing. A front end only sends choices and reads the view.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_chosen_through_an_actor_that_holds_the_choosing() {
    let (_host, mut actors) = ActorHost::launch().await.expect("the actors");
    let first = FirstModel::start(&mut actors).await;
    let notes = Notes {
        above: "# Mine.".to_owned(),
        ..Notes::default()
    };
    let chooser = first.chooser(&mut actors, notes).await;
    let mut view = chooser.view();
    let folder = tempfile::tempdir().expect("a folder");
    let file = folder.path().join("config.toml");
    std::fs::write(&file, "theirs").expect("written");

    chooser.send(Choice::Look).await;
    view.wait_for(|view| view.machine.is_some() && !view.looking)
        .await
        .expect("looked at");

    let (address, _requests) = answering("200 OK", r#"{"data": [{"id": "gemma"}]}"#).await;
    chooser.send(Choice::AskAt(address.clone())).await;
    let view_now = view
        .wait_for(|view| matches!(view.server, Asked::Answered { .. }))
        .await
        .expect("answered")
        .clone();
    let Asked::Answered { server, answer } = view_now.server else {
        panic!("an answer");
    };
    assert_eq!(server, compatible(&address));
    assert!(matches!(answer, ServerAnswer::Models(models) if models[0].name == "gemma"));

    // A file that is there is left alone, and another can be named.
    let used = |file: &std::path::Path| Choice::Use {
        provider: Provider::Server(server.clone()),
        model: "gemma".to_owned(),
        file: file.to_path_buf(),
    };
    chooser.send(used(&file)).await;
    view.wait_for(|view| matches!(view.writing, Writing::Failed(CreateError::AlreadyThere(_))))
        .await
        .expect("refused");
    assert_eq!(std::fs::read_to_string(&file).expect("read"), "theirs");

    let other = folder.path().join("other.toml");
    chooser.send(used(&other)).await;
    view.wait_for(|view| view.writing == Writing::Done(other.clone()))
        .await
        .expect("written");
    let text = std::fs::read_to_string(&other).expect("read");
    assert!(
        text.starts_with("# Mine.") && text.contains("gemma"),
        "{text}"
    );

    actors.shutdown_all().await.expect("a clean stop");
}
