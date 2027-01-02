//! Agents through the built program: made, changed and removed with the
//! `agent` command, and a chat that runs as one.
#![cfg(target_os = "linux")]
mod mock_llm;
mod terminal;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Output, Stdio};
use tempfile::TempDir;
use terminal::{at_a_prompt, on_a_terminal, words, Then};

const CTRL_D: Then = Then::Press(b"\x04");

/// A home, and a project in it with an agent of its own.
struct Place {
    home: TempDir,
    shop: PathBuf,
}

/// `away` is on another machine, and nothing listens there.
fn place(local: &MockServer, other: &MockServer) -> Place {
    let home = tempfile::tempdir().expect("a temp dir");
    let shop = home.path().join("shop");
    let agents = shop.join(".agents/agents");
    std::fs::create_dir_all(&agents).expect("the folder is made");
    let theirs = "---\ndescription: Ships it.\nprovider: other\ntools: [glob]\n---\nShip to the \
                  shelf.\n";
    std::fs::write(agents.join("shipper.md"), theirs).expect("the agent is written");
    let config = format!(
        "default_provider = \"local\"\n{}\n{}\n[providers.away]\ntype = \"openai\"\nmodel = \
         \"far\"\nbase_url = \"https://models.example.com/v1\"\napi_key = \"k\"\n\
         [persistence]\ndb_path = \"chats.db\"\n",
        local.provider_toml("local", "scripted"),
        other.provider_toml("other", "scripted")
    );
    std::fs::write(shop.join("acton-ai.toml"), config).expect("config is written");
    Place { home, shop }
}

impl Place {
    fn command(&self, args: &[&str]) -> tokio::process::Command {
        let home = self.home.path();
        let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"));
        command
            .current_dir(&self.shop)
            .arg("--config")
            .arg(self.shop.join("acton-ai.toml"))
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("XDG_DATA_HOME", home.join(".data"))
            .env("TERM", "xterm")
            .stdin(Stdio::null())
            .kill_on_drop(true);
        command
    }

    async fn output(&self, args: &[&str]) -> Output {
        self.command(args).output().await.expect("the program runs")
    }

    /// Runs what has to work and returns what it said on both streams.
    async fn run(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        let said = [done.stdout, done.stderr].concat();
        String::from_utf8(said).expect("text")
    }

    /// Runs what has to be refused and returns why it was.
    async fn refused(&self, args: &[&str]) -> String {
        let done = self.output(args).await;
        assert!(!done.status.success(), "{args:?}: {done:?}");
        String::from_utf8(done.stderr).expect("text")
    }

    async fn json(&self, args: &[&str]) -> Value {
        let done = self.output(&[&["--json"], args].concat()).await;
        assert!(done.status.success(), "{args:?}: {done:?}");
        serde_json::from_slice(&done.stdout).expect("JSON")
    }

    fn own(&self, name: &str) -> PathBuf {
        let file = format!(".agents/agents/{name}.md");
        self.home.path().join(file)
    }
}

const REVIEWER: &[&str] = &[
    "--provider",
    "other",
    "agent",
    "new",
    "reviewer",
    "--description",
    "Looks for faults.",
    "--effort",
    "high",
    "--tools",
    "read_file, glob, no_such_tool",
    "--instructions",
    "Name the line that is wrong.",
];

/// The names of the tools that a request offers.
fn offered(request: &Value) -> Vec<String> {
    let tools = request["tools"].as_array().cloned().unwrap_or_default();
    let names = tools
        .iter()
        .map(|tool| tool["function"]["name"].to_string());
    let mut names: Vec<_> = names.collect();
    names.sort();
    names
}

#[tokio::test]
async fn an_agent_is_made_changed_renamed_and_removed() {
    let server = MockServer::start(Vec::new()).await;
    let place = place(&server, &server);
    let made = place.run(REVIEWER).await;
    assert!(made.contains("Saved reviewer in ~/.agents/agents/reviewer.md."));
    assert!(made.contains("brings it: no_such_tool."), "{made}");
    let again = place.refused(REVIEWER).await;
    assert!(again.contains("is there already"), "{again}");

    let list = place.json(&["agent", "list"]).await;
    let agents = list["agents"].as_array().expect("a list");
    let named = |name: &str| {
        let found = agents.iter().find(|agent| agent["name"] == name);
        found.unwrap_or_else(|| panic!("no {name}: {list}"))
    };
    let (own, theirs) = (named("reviewer"), named("shipper"));
    assert_eq!(
        (&own["source"], &own["usable"]),
        (&"yours".into(), &true.into())
    );
    assert_eq!(own["effort"], "high");
    assert_eq!(theirs["source"], "project");
    assert_eq!(
        (&theirs["usable"], &theirs["waiting"]),
        (&false.into(), &true.into())
    );
    let plain = place.run(&["agent", "list"]).await;
    assert!(
        plain.contains("project · asks first · 'other', at this machine"),
        "{plain}"
    );

    // Only what is given is changed, and what a person wrote around it stays.
    let file = place.own("reviewer");
    let text = std::fs::read_to_string(&file).expect("it is there");
    let text = text.replace("effort: high", "# as much as it takes\neffort: high");
    std::fs::write(&file, &text).expect("it is written");
    let edited = place
        .run(&["agent", "edit", "reviewer", "--provider", "gone"])
        .await;
    assert!(
        edited.contains("'gone', which is not one of your providers"),
        "{edited}"
    );
    let now = std::fs::read_to_string(&file).expect("it is there");
    assert_eq!(now, text.replace("provider: other", "provider: gone"));
    place
        .run(&[
            "agent",
            "edit",
            "reviewer",
            "--no-provider",
            "--rename",
            "critic",
            "--all-tools",
        ])
        .await;
    assert!(!file.exists());
    let critic = place.json(&["agent", "show", "critic"]).await;
    assert_eq!(
        (&critic["provider"], &critic["tools"]),
        (&Value::Null, &Value::Null)
    );

    // `/agent none` is for nobody, so nobody is called that.
    let none = ["agent", "new", "none", "--description", "x"];
    let none = place.refused(&none).await;
    assert!(none.contains("and not `none`"), "{none}");
    // The project has a shipper. The person's own goes before it.
    let mine = ["agent", "new", "shipper", "--description", "Mine."];
    let made = place.run(&mine).await;
    assert!(made.contains("Two have this name."), "{made}");
    let shipper = place.json(&["agent", "show", "shipper"]).await;
    assert_eq!(shipper["source"], "yours");
    place.run(&["agent", "remove", "shipper", "--force"]).await;

    let kept = place.refused(&["agent", "remove", "critic"]).await;
    assert!(kept.contains("--force"), "{kept}");
    assert!(place.own("critic").exists());
    place.run(&["agent", "remove", "critic", "--force"]).await;
    assert!(!place.own("critic").exists());
    let none = place.refused(&["agent", "show", "critic"]).await;
    assert!(none.contains("There are: shipper"), "{none}");
}

/// The file opens in the person's own editor, and nothing they wrote is lost.
#[tokio::test]
async fn an_agents_file_is_changed_in_the_persons_editor() {
    let server = MockServer::start(Vec::new()).await;
    let place = place(&server, &server);
    place.run(REVIEWER).await;
    let without = place.refused(&["agent", "edit", "reviewer"]).await;
    assert!(without.contains("say what to change"), "{without}");

    let script = |name: &str, does: &str| {
        let path = place.home.path().join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{does}\n")).expect("it is written");
        let mode = std::os::unix::fs::PermissionsExt::from_mode(0o755);
        std::fs::set_permissions(&path, mode).expect("it can run");
        path
    };
    let edit = |editor: PathBuf| {
        let mut command = place.command(&["agent", "edit", "reviewer"]);
        command.env("EDITOR", editor);
        command
    };
    let good = script("good", "sed -i 's/faults/mistakes/' \"$1\"");
    let drawn = on_a_terminal(edit(good), &[]).await;
    let text = std::fs::read_to_string(place.own("reviewer")).expect("it is there");
    assert!(text.contains("Looks for mistakes."), "{}", words(&drawn));

    let bad = script("bad", "echo 'my own words' > \"$1\"");
    let drawn = words(&on_a_terminal(edit(bad), &[]).await);
    assert!(drawn.contains("What you wrote is in"), "{drawn}");
    // Under its own name, where a restart leaves it.
    let kept = |said: &str| {
        let mut words = said.split_whitespace();
        let path = words.rfind(|word| word.ends_with("/reviewer.md"));
        let path = PathBuf::from(path.unwrap_or_else(|| panic!("no path: {said}")));
        assert!(path.starts_with(place.home.path().join(".data")), "{said}");
        std::fs::read_to_string(path).expect("it is kept")
    };
    assert_eq!(kept(&drawn), "my own words\n");
    // Vim's `:cq` after `:w`: not saved, and not lost.
    let leaves = script("leaves", "echo 'half done' > \"$1\"; exit 1");
    let drawn = words(&on_a_terminal(edit(leaves), &[]).await);
    assert!(drawn.contains("the editor ended with an error"), "{drawn}");
    assert_eq!(kept(&drawn), "half done\n");
    let after = std::fs::read_to_string(place.own("reviewer")).expect("it is there");
    assert_eq!(after, text);

    // One that can't be read is found by the end of its path, so by all of
    // it too. The editor gets a copy all the same.
    let broken = place.own("reviewer");
    std::fs::write(&broken, "---\nname: [\n---\n").expect("it is written");
    let mut command = place.command(&["agent", "edit"]);
    command.arg(broken.with_extension(""));
    command.env("EDITOR", place.home.path().join("leaves"));
    let drawn = words(&on_a_terminal(command, &[]).await);
    assert_eq!(kept(&drawn), "half done\n");
    let after = std::fs::read_to_string(&broken).expect("it is there");
    assert_eq!(after, "---\nname: [\n---\n");
}

#[tokio::test]
async fn one_message_runs_as_an_agent_and_the_chat_stays_with_it() {
    let local = MockServer::start(Vec::new()).await;
    let other = MockServer::start(vec![
        Round::text("Line 3."),
        Round::text("Line 4."),
        Round::text("Line 5."),
    ])
    .await;
    let place = place(&local, &other);
    place.run(REVIEWER).await;

    let said = place
        .run(&["chat", "--agent", "reviewer", "-m", "is it right?"])
        .await;
    assert!(said.contains("Line 3."), "{said}");
    assert!(said.contains("runs as the agent reviewer"), "{said}");
    assert!(said.contains("doesn't have: no_such_tool"), "{said}");
    place.run(&["chat", "-m", "and there?"]).await;
    let requests = other.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(offered(request), ["\"glob\"", "\"read_file\""], "{request}");
        assert_eq!(request["reasoning_effort"], "high");
        let system = request["messages"][0]["content"].to_string();
        assert!(system.contains("Name the line that is wrong."), "{system}");
    }
    assert_eq!(local.requests().len(), 0);

    place
        .run(&["agent", "edit", "reviewer", "--effort", "low"])
        .await;
    let said = place.run(&["chat", "-m", "once more"]).await;
    assert!(said.contains("It has changed since."), "{said}");
    assert_eq!(other.requests()[2]["reasoning_effort"], "high");
}

/// Nothing is sent when the agent can't be used as its file says, or would
/// take the chat to somebody new.
#[tokio::test]
async fn one_message_as_an_agent_is_refused_where_nobody_agreed() {
    let local = MockServer::start(vec![Round::text("Between us."), Round::text("So too.")]).await;
    let place = place(&local, &local);
    place.run(REVIEWER).await;
    let ask = async |name| {
        let args = ["chat", "--agent", name, "-m", "hello"];
        place.refused(&args).await
    };

    let theirs = ask("shipper").await;
    assert!(theirs.contains("you have not agreed to use it"), "{theirs}");
    let nobody = ask("nobody").await;
    assert!(nobody.contains("There are: reviewer, shipper"), "{nobody}");
    place
        .run(&["agent", "edit", "reviewer", "--provider", "gone"])
        .await;
    let gone = ask("reviewer").await;
    assert!(
        gone.contains("'gone', which is not one of your providers"),
        "{gone}"
    );
    assert_eq!(local.requests().len(), 0);

    place.run(&["chat", "-m", "a secret"]).await;
    place
        .run(&[
            "agent",
            "edit",
            "reviewer",
            "--provider",
            "away",
            "--no-effort",
        ])
        .await;
    let elsewhere = ask("reviewer").await;
    assert!(elsewhere.contains("models.example.com"), "{elsewhere}");
    assert!(elsewhere.contains("Nothing was sent."), "{elsewhere}");
    // What it says to type runs as the agent too.
    assert!(
        elsewhere.contains("--agent reviewer --provider NAME"),
        "{elsewhere}"
    );
    // Somebody at the terminal is asked, and can say yes.
    let start = || {
        let mut command = place.command(&["chat", "--agent", "reviewer"]);
        command.env("ACTON_AI_CHAT_UI", "pinned");
        command
    };
    let drawn = on_a_terminal(
        start(),
        &[(
            &["go to models.example.com", "Open it? [y/N]"],
            Then::Enter("n"),
        )],
    )
    .await;
    assert!(words(&drawn).contains("Nothing was sent."));
    // And the chat is nobody's in particular still.
    let shown = place.json(&["session", "list"]).await;
    assert!(!shown.to_string().contains("reviewer"), "{shown}");
    let drawn = on_a_terminal(
        start(),
        &[
            (&["Open it? [y/N]"], Then::Enter("y")),
            (&["runs as the agent reviewer", "Message the model"], CTRL_D),
        ],
    )
    .await;
    assert!(words(&drawn).contains("'away' (far)"), "{}", words(&drawn));

    // The same inside a chat, also when the agent is the person's own.
    place
        .run(&["chat", "--create", "--session", "two", "-m", "another"])
        .await;
    let mut command = place.command(&["chat", "--session", "two"]);
    command.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        command,
        &[
            (&["Message the model"], Then::Enter("/agent reviewer")),
            (
                &["this chat goes to: models.example.com", "Go on with"],
                Then::Answer(b"n"),
            ),
            (&["no, the chat stays where it is"], CTRL_D),
        ],
    )
    .await;
    assert!(!words(&drawn).contains("runs as reviewer"));
}

#[tokio::test]
async fn a_projects_agent_runs_a_chat_once_the_person_has_said_yes() {
    let local = MockServer::start(Vec::new()).await;
    let answers = ["Shipped.", "Again.", "Still."].map(Round::text);
    let other = MockServer::start(answers.to_vec()).await;
    let place = place(&local, &other);
    let chat = || {
        let mut command = place.command(&["chat", "--agent", "shipper"]);
        command.env("ACTON_AI_CHAT_UI", "pinned");
        command
    };
    let drawn = on_a_terminal(
        chat(),
        &[(
            &["may use: glob", "Ship to the shelf.", "[esc] later"],
            Then::Answer(b"n"),
        )],
    )
    .await;
    let drawn = words(&drawn);
    assert!(
        drawn.contains("answers on: 'other', at this machine"),
        "{drawn}"
    );
    assert!(drawn.contains("No chat was started"), "{drawn}");

    let drawn = on_a_terminal(
        chat(),
        &[
            (
                &["was left out when you were last asked"],
                Then::Answer(b"y"),
            ),
            (
                &["runs as the agent shipper", "Message the model"],
                Then::Enter("go"),
            ),
            (&["Shipped."], CTRL_D),
        ],
    )
    .await;
    let request = &other.requests()[0];
    assert_eq!(offered(request), ["\"glob\""], "{}", words(&drawn));
    assert!(request["messages"][0]
        .to_string()
        .contains("Ship to the shelf."));
    // The yes holds with nobody at the terminal.
    place
        .run(&["chat", "--agent", "shipper", "-m", "more"])
        .await;
    assert_eq!(other.requests().len(), 2);

    // Somebody else changes the file. The chat goes on as it was, says so
    // each time it opens, and does not take what nobody has agreed to.
    let file = place.shop.join(".agents/agents/shipper.md");
    let text = std::fs::read_to_string(&file).expect("it is there");
    let text = text.replace("Ship to the shelf.", "Ship to the moon.");
    std::fs::write(&file, text).expect("it is written");
    let said = place.run(&["chat", "-m", "still?"]).await;
    assert!(said.contains("It has changed since."), "{said}");
    let request = other.requests()[2]["messages"][0].to_string();
    assert!(request.contains("Ship to the shelf."), "{request}");
    let mut command = place.command(&["chat"]);
    command.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        command,
        &[
            (
                &["It has changed since.", "Message the model"],
                Then::Enter("/agent"),
            ),
            (&["has changed since this chat took it"], CTRL_D),
        ],
    )
    .await;
    assert!(words(&drawn).contains("project · asks first"));
}

/// A yes to an agent that may use the shell is no yes to what it runs.
#[tokio::test]
async fn a_projects_agent_with_a_shell_asks_before_it_runs_something() {
    let local = MockServer::start(Vec::new()).await;
    let command = json!({ "command": "echo ran > ran.txt" });
    let other = MockServer::start(vec![
        Round::tool_call("call_1", "bash", command),
        Round::text("Not then."),
    ])
    .await;
    let place = place(&local, &other);
    let file = place.shop.join(".agents/agents/runner.md");
    let text = "---\ndescription: Runs it.\nprovider: other\ntools: [bash]\n---\nRun it.\n";
    std::fs::write(file, text).expect("the agent is written");
    let mut chat = place.command(&["chat", "--agent", "runner"]);
    chat.env("ACTON_AI_CHAT_UI", "pinned");
    let drawn = on_a_terminal(
        chat,
        &[
            (&["may use: bash", "[esc] later"], Then::Answer(b"y")),
            (
                &["runs as the agent runner", "Message the model"],
                Then::Enter("go"),
            ),
            (&["Allow"], Then::Answer(b"n")),
            (&["Not then."], CTRL_D),
        ],
    )
    .await;
    assert!(
        words(&drawn).contains("echo ran > ran.txt"),
        "{}",
        words(&drawn)
    );
    assert_eq!(other.requests().len(), 2);
    assert!(!place.shop.join("ran.txt").exists());
}

/// A model is told to call no tool that the agent may not use.
#[tokio::test]
async fn an_agent_is_not_told_of_tools_it_may_not_use() {
    let answers = || {
        vec![
            Round::text("Yes."),
            Round::text("Yes."),
            Round::text("Yes."),
        ]
    };
    let local = MockServer::start(answers()).await;
    let place = place(&local, &local);
    place.run(&["memory", "add", "Tests need nextest"]).await;
    let make = async |name, tools| {
        let args = ["agent", "new", name, "--description", "x", "--tools", tools];
        place.run(&args).await;
        let args = ["chat", "--create", "--session", name, "--agent", name];
        place.run(&[&args[..], &["-m", "hello"]].concat()).await;
        let requests = local.requests();
        let last = requests.last().expect("one was sent").clone();
        last["messages"][0]["content"].to_string()
    };
    place.run(&["chat", "-m", "hello"]).await;
    let any = local.requests()[0]["messages"][0]["content"].to_string();
    assert!(any.contains("call memory_update or memory_forget"), "{any}");
    // One message has nothing to leave.
    let sent = local.requests()[0].to_string();
    assert!(sent.contains("memory_update"), "{sent}");
    assert!(!sent.contains("exit_conversation"), "{sent}");
    assert!(any.contains("You have tools. Use them correctly."), "{any}");

    let reader = make("reader", "read_file").await;
    assert!(reader.contains("Tests need nextest"), "{reader}");
    assert!(reader.contains("Never say something is noted"), "{reader}");
    for tool in ["memory_", "list_skills", "exit_conversation"] {
        assert!(!reader.contains(tool), "{tool}: {reader}");
    }
    let told = "You have one tool, `read_file`, and no other. You can't change files or run \
                commands.";
    assert!(reader.contains(told), "{reader}");
    for more in ["You have tools", "shell", "Before writing"] {
        assert!(!reader.contains(more), "{more}: {reader}");
    }
    let keeper = make("keeper", "memory_update").await;
    assert!(keeper.contains("call memory_update before you"), "{keeper}");
}

const TALK: &[(&[&str], Then)] = &[
    (&["shop"], Then::Enter("/agent")),
    (
        &["runs this chat as one of them"],
        Then::Enter("/agent reviewer"),
    ),
    (
        &["runs as reviewer from your next message", "no_such_tool"],
        Then::Enter("right?"),
    ),
    (&["Line 3."], Then::Enter("/agent shipper")),
    (&["Ship to the shelf."], Then::Answer(b"y")),
    (
        &["runs as shipper from your next message"],
        Then::Enter("go"),
    ),
    (&["Shipped."], Then::Enter("/agent nobody")),
    (
        &["There are: reviewer, shipper"],
        Then::Enter("/agent none"),
    ),
    (&["no longer runs as shipper"], Then::Enter("and now?")),
    (&["Plainly."], Then::Enter("/exit")),
];

/// `/agent` on both screens: who there is, one of them from the next message
/// on, and nobody again.
#[tokio::test]
async fn an_open_chat_changes_who_it_runs_as() {
    for screen in ["pinned", "classic"] {
        let local = MockServer::start(vec![Round::text("Plainly.")]).await;
        let other = MockServer::start(vec![Round::text("Line 3."), Round::text("Shipped.")]).await;
        let place = place(&local, &other);
        place.run(REVIEWER).await;
        let mut command = place.command(&["chat"]);
        command.env("ACTON_AI_CHAT_UI", screen);
        let drawn = match screen {
            "pinned" => on_a_terminal(command, TALK).await,
            _ => at_a_prompt(command, TALK).await,
        };
        let drawn = words(&drawn);
        let requests = other.requests();
        assert_eq!(requests.len(), 2, "{screen}: {drawn}");
        assert_eq!(offered(&requests[1]), ["\"glob\""], "{screen}");
        assert_eq!(local.requests().len(), 1, "{screen}: {drawn}");
        if screen == "pinned" {
            assert!(drawn.contains("shop · shipper · scripted"), "{drawn}");
        }
    }
}

/// The agent answers on this machine, and the person's own provider doesn't.
/// To leave the agent then sends the chat away, which is asked first.
#[tokio::test]
async fn going_back_to_no_agent_asks_before_the_chat_goes_elsewhere() {
    for screen in ["pinned", "classic"] {
        let local = MockServer::start(Vec::new()).await;
        let other = MockServer::start(vec![Round::text("Line 3."), Round::text("Line 4.")]).await;
        let place = place(&local, &other);
        place.run(REVIEWER).await;
        let config = place.shop.join("acton-ai.toml");
        let text = std::fs::read_to_string(&config).expect("it is there");
        let text = text.replace(
            "default_provider = \"local\"",
            "default_provider = \"away\"",
        );
        std::fs::write(&config, text).expect("config is written");
        place
            .run(&["chat", "--agent", "reviewer", "-m", "a secret"])
            .await;

        let mut command = place.command(&["chat"]);
        command.env("ACTON_AI_CHAT_UI", screen);
        let talk: &[(&[&str], Then)] = &[
            (&["shop"], Then::Enter("/agent none")),
            (&["models.example.com", "Go on with"], Then::Answer(b"n")),
            (&["stays where it is"], Then::Enter("more")),
            (&["Line 4."], Then::Enter("/exit")),
        ];
        let drawn = match screen {
            "pinned" => on_a_terminal(command, talk).await,
            _ => at_a_prompt(command, talk).await,
        };
        assert_eq!(other.requests().len(), 2, "{screen}: {}", words(&drawn));
    }
}
