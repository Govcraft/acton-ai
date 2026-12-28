//! Settings through the real binary: the `settings` command, and `/settings`
//! typed into a chat on a real terminal.
//!
//! The unit tests cover which changes are accepted and how the panel
//! behaves. What is checked here is the whole path: that a change reaches
//! the file with its comments kept, that one made in a chat reaches the
//! approval desk and the next request to the model, and that loosening is
//! refused when nobody is at a terminal.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::Value;
use std::path::Path;
use std::process::{Output, Stdio};
use tempfile::TempDir;

/// A project whose configuration has comments worth keeping.
fn project(server: &MockServer) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let config = format!(
        r#"# The team's setup.
default_provider = "local"

[providers.local]
type = "openai-compatible"
model = "scripted"   # the mock answers to any name
base_url = "{}"
api_key = "sk-test-not-to-be-shown"

[cli]
approval = "ask"   # show each change first
"#,
        server.base_url()
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    dir
}

fn config(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("acton-ai.toml")).expect("the config is there")
}

/// Runs `acton-ai` in `dir` with nobody at a terminal.
async fn invoke(dir: &Path, args: &[&str]) -> Output {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(args)
        // The folder's file is this test's own. One step points it at a
        // far address, which a project's file may not do unasked.
        .env("ACTON_AI_TRUST_PROJECT_CONFIG", "1")
        .env_remove("ACTON_SESSION")
        .env_remove("ACTON_PROVIDER")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs")
}

#[tokio::test]
async fn the_list_says_where_each_value_came_from_and_shows_no_key() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);

    let listed = invoke(dir.path(), &["--json", "--approval", "deny", "settings"]).await;
    assert!(listed.status.success(), "{listed:?}");
    let stdout = String::from_utf8_lossy(&listed.stdout);
    assert!(!stdout.contains("sk-test-not-to-be-shown"), "{stdout}");
    let report: Value = serde_json::from_str(&stdout).expect("one JSON object");
    let setting = |word: &str| {
        report["settings"]
            .as_array()
            .expect("a list")
            .iter()
            .find(|setting| setting["word"] == word)
            .unwrap_or_else(|| panic!("`{word}` is listed: {report}"))
            .clone()
    };
    assert_eq!(setting("model")["value"], "scripted");
    assert_eq!(setting("model")["from"], "config file");
    assert_eq!(setting("model")["key"], "providers.local.model");
    assert_eq!(setting("approval")["value"], "deny");
    assert_eq!(setting("approval")["from"], "--approval flag");
    assert_eq!(setting("temperature")["from"], "default");
    assert_eq!(setting("key")["shown"], "set");
    assert_eq!(setting("key")["changeable"], false);

    let plain = invoke(dir.path(), &["settings"]).await;
    let text = String::from_utf8_lossy(&plain.stdout);
    assert!(text.contains("saved in"), "{text}");
    assert!(!text.contains("sk-test-not-to-be-shown"), "{text}");
    assert_eq!(server.request_count(), 0, "listing settings asks no model");
}

#[tokio::test]
async fn a_saved_change_is_checked_and_keeps_the_rest_of_the_file() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let before = config(dir.path());

    let refused = invoke(dir.path(), &["settings", "set", "temperature", "warm"]).await;
    assert!(!refused.status.success(), "{refused:?}");
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("takes a number from 0 to 2"),
        "{refused:?}"
    );
    assert_eq!(config(dir.path()), before);

    let saved = invoke(dir.path(), &["settings", "set", "temperature", "0.2"]).await;
    assert!(saved.status.success(), "{saved:?}");
    let after = config(dir.path());
    assert!(after.contains("temperature = 0.2"), "{after}");
    for kept in [
        "# The team's setup.",
        "# the mock answers to any name",
        "approval = \"ask\"   # show each change first",
    ] {
        assert!(after.contains(kept), "`{kept}` was kept: {after}");
    }
    // What was saved is what the next run reads.
    let listed = invoke(dir.path(), &["--json", "settings"]).await;
    let report: Value = serde_json::from_slice(&listed.stdout).expect("one JSON object");
    let temperature = report["settings"]
        .as_array()
        .expect("a list")
        .iter()
        .find(|setting| setting["word"] == "temperature")
        .expect("listed");
    assert_eq!(temperature["value"], "0.2");
    assert_eq!(temperature["from"], "config file");

    let unset = invoke(dir.path(), &["settings", "unset", "temperature"]).await;
    assert!(unset.status.success(), "{unset:?}");
    assert_eq!(
        config(dir.path()),
        before,
        "unsetting leaves the file as it was"
    );
}

#[tokio::test]
async fn loosening_is_refused_with_nobody_at_a_terminal() {
    let server = MockServer::start(vec![]).await;
    let dir = project(&server);
    let before = config(dir.path());

    // Where there is no sandbox by default there is none to switch off.
    let sandbox = cfg!(unix).then_some(["sandbox", "off"]);
    let loosening = [["approval", "auto"], ["cli.approval", "auto"]];
    for change in loosening.into_iter().chain(sandbox) {
        let refused = invoke(dir.path(), &["settings", "set", change[0], change[1]]).await;
        assert!(!refused.status.success(), "{change:?}: {refused:?}");
        assert!(
            String::from_utf8_lossy(&refused.stderr)
                .contains("a person has to confirm it at a terminal"),
            "{change:?}: {refused:?}"
        );
        assert_eq!(config(dir.path()), before, "{change:?}");
    }

    // Tightening needs nobody.
    let tightened = invoke(dir.path(), &["settings", "set", "approval", "deny"]).await;
    assert!(tightened.status.success(), "{tightened:?}");
    assert!(config(dir.path()).contains("approval = \"deny\"   # show each change first"));
}

/// `/settings` typed into a chat on a pseudo-terminal.
///
/// Linux only, as the other tests that drive a pseudo-terminal are: how one
/// behaves differs between systems, and this has only been run on Linux.
#[cfg(target_os = "linux")]
mod in_a_chat {
    use super::*;
    use serde_json::json;
    use std::os::fd::OwnedFd;
    use std::time::Duration;

    /// Something the person does once `after` has been drawn.
    struct Step {
        after: &'static str,
        /// What is typed, each part after a pause, so that the parts are
        /// keys pressed and not one paste.
        typed: &'static [&'static [u8]],
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }

    /// Plays a person who does `steps` in order, each once what it waits
    /// for has been drawn since the step before. Returns everything the
    /// chat drew.
    fn person(terminal: &OwnedFd, steps: &[Step]) -> Vec<u8> {
        let send = |bytes: &[u8]| {
            let _ = nix::unistd::write(terminal, bytes);
        };
        let mut drawn = Vec::new();
        let mut chunk = [0_u8; 4096];
        let (mut told, mut from, mut next) = (0, 0, 0);
        while let Ok(read) = nix::unistd::read(terminal, &mut chunk) {
            if read == 0 {
                break;
            }
            drawn.extend_from_slice(&chunk[..read]);
            // The chat asks where the cursor is when it starts, to put its
            // box at the bottom of the window. A terminal answers.
            let asked = drawn.windows(4).filter(|seen| seen == b"\x1b[6n").count();
            if asked > told {
                let row = drawn.iter().filter(|byte| **byte == b'\n').count() + 1;
                send(format!("\x1b[{row};1R").as_bytes());
                told = asked;
            }
            let Some(step) = steps.get(next) else {
                continue;
            };
            if contains(&drawn[from..], step.after.as_bytes()) {
                for part in step.typed {
                    std::thread::sleep(Duration::from_millis(300));
                    send(part);
                }
                from = drawn.len();
                next += 1;
            }
        }
        drawn
    }

    /// Runs the chat in `dir` with a person doing `steps`, and returns what
    /// was drawn.
    async fn played(dir: &Path, steps: &'static [Step]) -> String {
        played_with(dir, steps, &[]).await
    }

    /// The same, with more arguments on the chat's command line.
    async fn played_with(dir: &Path, steps: &'static [Step], more: &[&str]) -> String {
        let size = nix::pty::Winsize {
            ws_row: 30,
            ws_col: 100,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        let pty = nix::pty::openpty(Some(&size), None).expect("a pseudo-terminal opens");
        // Another test's chat must not inherit this terminal: the person's
        // reads end only when every holder of the chat's end has gone.
        for end in [&pty.master, &pty.slave] {
            nix::fcntl::fcntl(
                end,
                nix::fcntl::FcntlArg::F_SETFD(nix::fcntl::FdFlag::FD_CLOEXEC),
            )
            .expect("the terminal can be kept from other processes");
        }
        let end = || Stdio::from(pty.slave.try_clone().expect("the terminal can be shared"));
        let mut chat = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
            .current_dir(dir)
            .args(["chat", "--session", "settings", "--create"])
            .args(more)
            .env_remove("ACTON_SESSION")
            .env_remove("ACTON_PROVIDER")
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .env("HOME", dir)
            .env("XDG_CONFIG_HOME", dir.join(".config"))
            .env("XDG_DATA_HOME", dir.join(".data"))
            .env("TERM", "xterm")
            .env("ACTON_AI_CHAT_UI", "pinned")
            .stdin(end())
            .stdout(end())
            .stderr(end())
            .kill_on_drop(true)
            .spawn()
            .expect("the binary starts");
        drop(pty.slave);
        let master = pty.master;
        let mut played = tokio::task::spawn_blocking(move || person(&master, steps));
        let drawn = match tokio::time::timeout(Duration::from_secs(30), &mut played).await {
            Ok(drawn) => drawn.expect("the person does not panic"),
            Err(_) => {
                let _ = chat.kill().await;
                let drawn = played.await.unwrap_or_default();
                let drawn = String::from_utf8_lossy(&drawn).into_owned();
                panic!("the chat did not finish: {drawn}");
            }
        };
        let _ = chat.wait().await;
        String::from_utf8_lossy(&drawn).into_owned()
    }

    fn a_turn_that_writes_a_file() -> Vec<Round> {
        vec![
            Round::tool_call("call_1", "bash", json!({ "command": "echo ran > ran.txt" })),
            Round::text("all finished"),
        ]
    }

    /// Approval is loosened for the chat by typing its word, and the
    /// temperature is changed: the command the model then asks for runs
    /// without a question, and the request carries the new temperature.
    /// The file is not touched, because nothing was saved.
    #[tokio::test]
    async fn changes_made_in_a_chat_reach_the_desk_and_the_model() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"/settings approval auto\r"],
            },
            Step {
                after: "press Enter to confirm",
                typed: &[b"auto", b"\r"],
            },
            Step {
                after: "\u{b7} this chat",
                typed: &[b"/settings temperature 0.2 --session\r"],
            },
            Step {
                after: "From your next message.",
                typed: &[b"go\r"],
            },
            Step {
                after: "all finished",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(a_turn_that_writes_a_file()).await;
        let dir = project(&server);
        let before = config(dir.path());

        let drawn = played(dir.path(), STEPS).await;

        assert!(
            dir.path().join("ran.txt").exists(),
            "the command ran without a question: {drawn}"
        );
        assert!(!drawn.contains("Allow "), "nothing was asked: {drawn}");
        // The turn's record states what it ran under, not what the chat
        // was started with.
        let turns = dir.path().join(".data").join("acton-ai").join("turns");
        let record = std::fs::read_dir(&turns)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|conversation| std::fs::read_dir(conversation.path()).ok())
            .flat_map(|turns| turns.flatten().map(|turn| turn.path()))
            // The folder also holds the lock that says the chat is open.
            .find(|file| {
                file.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .unwrap_or_else(|| panic!("the turn was recorded under {}", turns.display()));
        let record: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&record).expect("the record can be read"),
        )
        .expect("the record is JSON");
        assert_eq!(
            record["meta"]["settings"]["approval"], "auto",
            "{:#}",
            record["meta"]["settings"]
        );
        let requests = server.requests();
        assert_eq!(requests.len(), 2, "{drawn}");
        assert_eq!(requests[0]["temperature"], 0.2, "{drawn}");
        assert_eq!(config(dir.path()), before, "nothing was saved");
    }

    /// A turn, then approval is loosened, then another turn. The second
    /// turn's record states the new mode, so it names another setup than
    /// the first, and the chat says under it that the safety part changed.
    #[tokio::test]
    async fn a_change_of_approval_gives_the_next_turn_another_setup() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"one\r"],
            },
            Step {
                after: "recorded ",
                typed: &[b"/settings approval auto\r"],
            },
            Step {
                after: "press Enter to confirm",
                typed: &[b"auto", b"\r"],
            },
            Step {
                after: "\u{b7} this chat",
                typed: &[b"two\r"],
            },
            Step {
                after: "setup changed since the last turn",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(vec![
            Round::text("first answer"),
            Round::text("second answer"),
        ])
        .await;
        let dir = project(&server);

        let drawn = played(dir.path(), STEPS).await;

        let turns = dir.path().join(".data").join("acton-ai").join("turns");
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&turns)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|conversation| std::fs::read_dir(conversation.path()).ok())
            .flat_map(|turns| turns.flatten().map(|turn| turn.path()))
            // The folder also holds the lock that says the chat is open.
            .filter(|file| {
                file.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .collect();
        // A turn's id sorts by when the turn began.
        files.sort();
        let records: Vec<serde_json::Value> = files
            .iter()
            .map(|file| {
                serde_json::from_str(&std::fs::read_to_string(file).expect("the record reads"))
                    .expect("the record is JSON")
            })
            .collect();
        assert_eq!(records.len(), 2, "{drawn}");
        assert_eq!(records[0]["meta"]["settings"]["approval"], "ask");
        assert_eq!(records[1]["meta"]["settings"]["approval"], "auto");
        let setup = |record: &serde_json::Value| {
            record["meta"]["setup"]["id"]
                .as_str()
                .expect("the record names its setup")
                .to_string()
        };
        let (was, now) = (setup(&records[0]), setup(&records[1]));
        assert_ne!(was, now);
        // Only the safety part differs.
        let parts = |record: &serde_json::Value| record["meta"]["setup"]["parts"].clone();
        let (mut before, mut after) = (parts(&records[0]), parts(&records[1]));
        assert_ne!(before["safety"], after["safety"]);
        before["safety"] = serde_json::Value::Null;
        after["safety"] = serde_json::Value::Null;
        assert_eq!(before, after);
        assert!(
            drawn.contains(&format!(
                "setup changed since the last turn: safety \u{b7} was \u{2026}{}, now \u{2026}{}",
                &was[was.len() - 6..],
                &now[now.len() - 6..]
            )),
            "{drawn}"
        );
    }

    /// The file gives the provider a temperature, and the provider sends
    /// it with every request that names no other. A reset to the default
    /// therefore cannot take effect in the running chat: for this chat it
    /// is refused, and saved it is reported for the next chat. The request
    /// that follows still carries what the chat was started with.
    #[tokio::test]
    async fn a_reset_to_the_default_is_not_reported_as_done_while_the_file_value_is_sent() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"/settings temperature default --session\r"],
            },
            // With no word on where to keep it, a change is saved.
            Step {
                after: "Nothing was changed.",
                typed: &[b"/settings temperature default\r"],
            },
            Step {
                after: "Starts with your next chat.",
                typed: &[b"go\r"],
            },
            Step {
                after: "all finished",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(vec![Round::text("all finished")]).await;
        let dir = project(&server);
        let with_temperature =
            config(dir.path()).replace("[cli]", "temperature = 0.7   # steady answers\n\n[cli]");
        std::fs::write(dir.path().join("acton-ai.toml"), &with_temperature)
            .expect("config is written");

        let drawn = played(dir.path(), STEPS).await;

        assert!(
            drawn.contains("started with temperature 0.7"),
            "the reset for this chat was refused: {drawn}"
        );
        let requests = server.requests();
        assert_eq!(requests.len(), 1, "{drawn}");
        assert_eq!(
            requests[0]["temperature"], 0.7,
            "the chat goes on with what it started with: {drawn}"
        );
        assert!(
            !config(dir.path()).contains("temperature"),
            "the next chat starts without it: {drawn}"
        );
    }

    /// A temperature changed in a chat without saving it belongs to the
    /// session: the chat that reopens the session sends it again, over the
    /// one in the file. Dropped there, the session is back to the file's
    /// value, and a later chat is too.
    #[tokio::test]
    async fn a_session_is_reopened_with_the_settings_changed_in_it() {
        static FIRST: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"/settings temperature 0.2 --session\r"],
            },
            Step {
                after: "this session",
                typed: &[b"go\r"],
            },
            Step {
                after: "first done",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        static SECOND: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"again\r"],
            },
            Step {
                after: "second done",
                typed: &[b"/settings temperature default\r"],
            },
            Step {
                after: "0.2 → 0.7",
                typed: &[b"once more\r"],
            },
            Step {
                after: "third done",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(vec![
            Round::text("first done"),
            Round::text("second done"),
            Round::text("third done"),
            Round::text("fourth done"),
        ])
        .await;
        let dir = project(&server);
        let with_temperature =
            config(dir.path()).replace("[cli]", "temperature = 0.7   # steady answers\n\n[cli]");
        std::fs::write(dir.path().join("acton-ai.toml"), &with_temperature)
            .expect("config is written");

        let first = played(dir.path(), FIRST).await;
        let second = played(dir.path(), SECOND).await;
        let later = invoke(dir.path(), &["chat", "--session", "settings", "-m", "hi"]).await;
        assert!(later.status.success(), "{later:?}");

        let sent: Vec<_> = server
            .requests()
            .iter()
            .map(|request| request["temperature"].clone())
            .collect();
        assert_eq!(
            sent,
            [json!(0.2), json!(0.2), json!(0.7), json!(0.7)],
            "first chat: {first}\nsecond chat: {second}"
        );
        assert_eq!(
            config(dir.path()),
            with_temperature,
            "nothing was saved to the file"
        );
    }

    /// `/model` moves a running chat to another configured provider from
    /// the next message, with the conversation so far, and the session
    /// stays there: a later chat on the session asks the same provider.
    /// The move is between two servers on this machine and to a larger
    /// window, so nothing is asked first.
    #[tokio::test]
    async fn a_chat_moved_to_another_model_stays_on_it_when_reopened() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"one\r"],
            },
            Step {
                after: "from the first",
                typed: &[b"/model larger\r"],
            },
            Step {
                after: "local → second",
                typed: &[b"two\r"],
            },
            Step {
                after: "from the second",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let first = MockServer::start(vec![
            Round::text("from the first"),
            Round::text("from the first again"),
            Round::text("from the first once more"),
        ])
        .await;
        let second = MockServer::start(vec![
            Round::text("from the second"),
            Round::text("from the second again"),
        ])
        .await;
        let dir = project(&first);
        let two = config(dir.path()).replace(
            "[cli]",
            &format!(
                "[providers.second]\ntype = \"openai-compatible\"\nmodel = \"larger\"\n\
                 base_url = \"{}\"\n\n[cli]",
                second.base_url()
            ),
        );
        std::fs::write(dir.path().join("acton-ai.toml"), &two).expect("config is written");

        let drawn = played(dir.path(), STEPS).await;
        let later = invoke(
            dir.path(),
            &["chat", "--session", "settings", "-m", "three"],
        )
        .await;
        assert!(later.status.success(), "{later:?}");

        assert_eq!(first.requests().len(), 1, "{drawn}");
        let moved = second.requests();
        assert_eq!(moved.len(), 2, "{drawn}");
        assert_eq!(moved[0]["model"], "larger");
        let said: Vec<&str> = moved[0]["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .filter(|message| message["role"] != "system")
            .filter_map(|message| message["content"].as_str())
            .collect();
        assert_eq!(
            said,
            ["one", "from the first", "two"],
            "the conversation went along"
        );
        assert_eq!(config(dir.path()), two, "nothing was saved to the file");

        // The provider the session is on is taken out of the configuration.
        // The default is on this machine too, so the session goes there and
        // says so, where a script's answer is not.
        let one = two
            .split("[providers.second]")
            .next()
            .expect("the start")
            .to_string()
            + "[cli]\napproval = \"ask\"\n";
        std::fs::write(dir.path().join("acton-ai.toml"), &one).expect("config is written");
        let back = invoke(dir.path(), &["chat", "--session", "settings", "-m", "four"]).await;
        assert!(back.status.success(), "{back:?}");
        let noted = String::from_utf8_lossy(&back.stderr);
        assert!(
            noted.contains("was on the provider 'second', which the configuration no longer has"),
            "{noted}"
        );
        assert_eq!(first.requests().len(), 2);

        // With a default that is somewhere else, a conversation that never
        // left this machine is not sent there for want of being asked.
        let hosted = one.replace(
            &format!("base_url = \"{}\"", first.base_url()),
            "base_url = \"https://api.example.invalid/v1\"\ncontext_window_tokens = 8192",
        );
        assert_ne!(hosted, one);
        std::fs::write(dir.path().join("acton-ai.toml"), &hosted).expect("config is written");
        let refused = invoke(dir.path(), &["chat", "--session", "settings", "-m", "five"]).await;
        assert!(!refused.status.success(), "{refused:?}");
        let why = String::from_utf8_lossy(&refused.stderr);
        assert!(
            why.contains("api.example.invalid") && why.contains("Nothing was sent"),
            "{why}"
        );
        // It says how to keep another choice, and nothing of where a
        // configuration file is looked for.
        assert!(
            why.contains("`/model NAME`") && !why.contains("search paths"),
            "{why}"
        );
        assert_eq!(first.requests().len(), 2);

        // Naming a provider answers for this run. The next one would find
        // the session's own gone again, so it is said here too.
        std::fs::write(dir.path().join("acton-ai.toml"), &one).expect("config is written");
        let named = ["--provider", "local", "chat", "--session", "settings"];
        let named = invoke(dir.path(), &[&named[..], &["-m", "six"]].concat()).await;
        assert!(named.status.success(), "{named:?}");
        let noted = String::from_utf8_lossy(&named.stderr);
        assert!(
            noted.contains("was on the provider 'second'") && noted.contains("`/model local`"),
            "{noted}"
        );
    }

    /// What was written after `/model` was meant for the model it names.
    /// When the chat does not move, because the name is wrong or its word
    /// is not given, the message waits for the person and does not go to
    /// the model they wanted to leave.
    #[tokio::test]
    async fn a_message_behind_a_move_that_is_not_made_waits_for_the_person() {
        static MISTYPED: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"one\r"],
            },
            Step {
                after: "beta",
                typed: &[b"/model mistyped\r", b"for the other one\r"],
            },
            Step {
                after: "not sent, the chat is on local · enter sends",
                typed: &[b"\r"],
            },
            Step {
                after: "sent by hand",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        static NO_WORD: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"one\r"],
            },
            Step {
                after: "beta",
                typed: &[b"/model hosted\r", b"for the other one\r"],
            },
            Step {
                after: "and press Enter to confirm",
                typed: &[b"\x1b"],
            },
            Step {
                after: "not sent, the chat is on local · enter sends",
                typed: &[b"\r"],
            },
            Step {
                after: "sent by hand",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        for steps in [MISTYPED, NO_WORD] {
            let server = MockServer::start(vec![
                Round::text_by_word("alpha beta gamma delta epsilon zeta eta theta")
                    .paced(Duration::from_millis(300)),
                Round::text("sent by hand"),
            ])
            .await;
            let dir = project(&server);
            let hosted = config(dir.path()).replace(
                "[cli]",
                "[providers.hosted]\ntype = \"openai-compatible\"\nmodel = \"larger\"\n\
                 base_url = \"https://api.example.invalid/v1\"\n\n[cli]",
            );
            std::fs::write(dir.path().join("acton-ai.toml"), hosted).expect("config is written");

            // Named by the person, so that it is not asked about.
            let named = ["--config", "acton-ai.toml"];
            let drawn = played_with(dir.path(), steps, &named).await;
            let requests = server.requests();
            assert_eq!(requests.len(), 2, "{drawn}");
            let sent = requests[1]["messages"].to_string();
            assert_eq!(sent.matches("for the other one").count(), 1, "{sent}");
        }
    }

    /// `/model` also offers what the provider's service has. Choosing one
    /// moves the chat to it and adds it to the file, which is how the
    /// session finds it again.
    #[tokio::test]
    async fn a_model_the_service_offers_is_picked_from_the_list() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"/model\r"],
            },
            Step {
                after: "local/bigger",
                typed: &[b"\x1b[F", b"\r"],
            },
            Step {
                after: "local → local/bigger",
                typed: &[b"one\r"],
            },
            Step {
                after: "from the bigger",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let rounds = vec![
            Round::text("from the bigger"),
            Round::text("from the bigger again"),
            Round::text("and once more"),
            Round::text("from the default"),
        ];
        let models = ["scripted", "text-embedding-small", "bigger"];
        let server = MockServer::start_with_models(rounds, &models).await;
        let dir = project(&server);

        let drawn = played(dir.path(), STEPS).await;
        assert_eq!(server.models_requested(), ["bigger"], "{drawn}");
        assert!(drawn.contains("The model was added to"), "{drawn}");
        let after = config(dir.path());
        assert!(after.contains("bigger"), "{after}");
        assert!(after.contains("default_provider = \"local\""), "{after}");

        let later = invoke(dir.path(), &["chat", "--session", "settings", "-m", "two"]).await;
        assert!(later.status.success(), "{later:?}");
        assert_eq!(server.models_requested(), ["bigger", "bigger"]);

        // Out of the file again, it is added for the run: the provider is
        // still there, and the person moved the chat to this model.
        let without: String = after
            .lines()
            .filter(|line| !line.contains("bigger"))
            .map(|line| format!("{line}\n"))
            .collect();
        std::fs::write(dir.path().join("acton-ai.toml"), &without).expect("config is written");
        let again = invoke(
            dir.path(),
            &["chat", "--session", "settings", "-m", "three"],
        )
        .await;
        let noted = String::from_utf8_lossy(&again.stderr);
        assert!(
            noted.contains("This session is on 'local/bigger' (bigger)"),
            "{noted}"
        );
        assert_eq!(server.models_requested(), ["bigger", "bigger", "bigger"]);
        assert_eq!(config(dir.path()), without, "nothing was saved to the file");

        // Under a cap in dollars a model without a price is not added, and
        // the default on this machine goes on.
        let capped = without.clone()
            + "\n[providers.local.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\n\
               \n[budget]\ntotal_usd = 5.0\n";
        std::fs::write(dir.path().join("acton-ai.toml"), capped).expect("config is written");
        let gone = invoke(dir.path(), &["chat", "--session", "settings", "-m", "four"]).await;
        let noted = String::from_utf8_lossy(&gone.stderr);
        assert!(
            noted.contains("was on the model 'local/bigger', which cannot be used now (")
                && noted.contains("It is on 'local' now."),
            "{noted}"
        );
        assert_eq!(server.models_requested().last().unwrap(), "scripted");
    }

    /// A chat started with `--config` in a folder that has a config file of
    /// its own. Asked where its config file is, the model looks it up, with
    /// no question to the person, and is told the file the chat runs on,
    /// not the one it could have found in the folder. No key is in what it
    /// is told.
    #[tokio::test]
    async fn the_model_is_told_which_config_file_the_chat_runs_on() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"where is the config file for this session?\r"],
            },
            Step {
                after: "it is the one you named",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(vec![
            Round::tool_call("call_1", "acton_settings", json!({})),
            Round::text("it is the one you named"),
        ])
        .await;
        let dir = project(&server);
        let elsewhere = tempfile::tempdir().expect("a temp dir");
        let named = elsewhere.path().join("team.toml");
        std::fs::write(&named, config(dir.path())).expect("config is written");
        // The folder's own file is not the one in use, and could not be:
        // it names a provider that does not exist.
        std::fs::write(
            dir.path().join("acton-ai.toml"),
            "default_provider = \"decoy\"\n",
        )
        .expect("config is written");

        let named_text = named.to_str().expect("a path that is text").to_string();
        let drawn = played_with(
            dir.path(),
            STEPS,
            &["--config", &named_text, "--approval", "deny"],
        )
        .await;

        let requests = server.requests();
        assert_eq!(requests.len(), 2, "{drawn}");
        let offered = requests[0]["tools"].to_string();
        assert!(offered.contains("acton_settings"), "{offered}");
        let told = requests[1]["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .find(|message| message["role"] == "tool")
            .map(|message| message["content"].to_string())
            .unwrap_or_else(|| panic!("the tool answered: {drawn}"));
        assert!(told.contains("team.toml"), "{told}");
        assert!(!told.contains("decoy"), "{told}");
        assert!(told.contains("refuses changes"), "the flag counts: {told}");
        assert!(!told.contains("sk-test-not-to-be-shown"), "{told}");
        assert!(told.contains("/settings NAME VALUE"), "{told}");
        // The person answered no question: the steps hold none, and the
        // turn still ran to its answer.
    }

    /// The word has to be typed. A paste that holds the word and its Enter
    /// confirms nothing, and neither does another word: approval stays as
    /// it was and the model's command waits for a yes it does not get.
    #[tokio::test]
    async fn loosening_takes_its_word_typed_at_the_keyboard() {
        static STEPS: &[Step] = &[
            Step {
                after: "Message the model",
                typed: &[b"/settings approval auto\r"],
            },
            // One write, as a paste arrives: its Enter is not the person's.
            Step {
                after: "press Enter to confirm",
                typed: &[b"auto\r", b"\x1b"],
            },
            Step {
                after: "stays asks before changes",
                typed: &[b"/settings approval auto\r"],
            },
            Step {
                after: "press Enter to confirm",
                typed: &[b"yes", b"\r"],
            },
            Step {
                after: "stays asks before changes",
                typed: &[b"go\r"],
            },
            Step {
                after: "Allow ",
                typed: &[b"", b"", b"", b"", b"", b"n"],
            },
            Step {
                after: "all finished",
                typed: &[b"\x03", b"\x04"],
            },
        ];
        let server = MockServer::start(a_turn_that_writes_a_file()).await;
        let dir = project(&server);

        let drawn = played(dir.path(), STEPS).await;

        assert!(
            !dir.path().join("ran.txt").exists(),
            "approval was not loosened, so the command was asked about and declined: {drawn}"
        );
        assert!(drawn.contains("not allowed"), "{drawn}");
    }
}
