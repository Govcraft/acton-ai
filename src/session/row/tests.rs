use super::*;
use crate::memory::{summary_message, COMPACTION_NOTICE};
use crate::messages::ToolCall;
use crate::session::note::{Bill, Consent, Cost, Dollars, Returned, Sent, TokenCap, VALUE_MAX};
use crate::shell::NOTE_OPENING;
use serde_json::{json, Value};

const TURN: &str = "turn_01h455vb4pex5vsknk084sn02q";

/// A note as the store gives it back: written, and read again.
fn kept(question: usize, note: &Note) -> Kept {
    let turn = TurnId::parse(TURN).expect("the name of a turn");
    let stored = note.for_turn(turn, question).expect("the note is written");
    note::read(&stored).expect("the note is read")
}

fn call(name: &str, at: usize, consent: Consent, result: Option<Returned>) -> Tool {
    let arguments = json!({ "path": "notes.txt" });
    let mut tool = Tool::new(format!("call_{name}"), name, arguments, consent);
    tool.at = at;
    tool.result = result;
    tool
}

fn returned(output: Value) -> Option<Returned> {
    Some(Returned::new(true, "read 14 lines").with_output(output))
}

fn by(model: &str) -> Option<Arc<AnsweredBy>> {
    Some(Arc::new(AnsweredBy::new("local", model, Sent::Here)))
}

/// What the rows are, without the names they happen to have.
fn drawn(said: &[Message], notes: &[Kept]) -> Vec<What> {
    rows(said, notes)
        .iter()
        .map(|row| row.what.clone())
        .collect()
}

fn answer(what: &What) -> &Answer {
    match what {
        What::Answer(answer) => answer,
        other => panic!("expected an answer, got {other:?}"),
    }
}

fn question(text: &str) -> What {
    What::Question(Question::new(text))
}

fn complete(text: &str) -> What {
    What::Answer(Arc::new(Answer::complete(text)))
}

/// The same answer, as the turn the tests save notes under.
fn in_turn(answer: &Answer) -> Answer {
    Answer {
        turn: Some(TurnId::parse(TURN).expect("the name of a turn")),
        ..answer.clone()
    }
}

/// A turn that searched, then read a page that is too long to be kept.
fn researched() -> Answer {
    let found = json!({ "results": [
        { "title": "Notes", "url": "https://a.example/notes", "snippet": "s" },
        { "title": "Forum", "url": "https://b.example/t/1", "snippet": "s" },
    ] });
    let page = json!({ "success": true, "read": "whole", "text": "x".repeat(VALUE_MAX) });
    let search = call("web_search", 0, Consent::NotAsked, returned(found));
    let mut fetch = call("web_fetch", 0, Consent::Allowed, returned(page));
    fetch.arguments = json!({ "url": "https://a.example/notes" });
    let tools: Arc<[Tool]> = [search, fetch].into();
    Answer {
        sources: Arc::new(sources(&tools)),
        tools,
        ..Answer::complete("Nothing is new.")
    }
}

#[test]
fn a_saved_chat_is_what_was_said_in_it() {
    let said = [
        Message::system("Be brief."),
        Message::user("one"),
        Message::assistant("First."),
        // What the engine wrote for the model when the chat grew long.
        summary_message("They asked for one."),
        Message::user("two"),
        // Stopped before an answer came.
        Message::user("three"),
        Message::assistant("Third."),
    ];

    assert_eq!(
        drawn(&said, &[]),
        [
            question("one"),
            complete("First."),
            question("two"),
            What::Answer(Arc::default()),
            question("three"),
            complete("Third."),
        ]
    );
}

#[test]
fn a_question_that_only_quotes_the_engines_notice_is_still_shown() {
    let quoted = format!("what does \"{COMPACTION_NOTICE}\" mean?");

    assert_eq!(drawn(&[Message::user(&*quoted)], &[])[0], question(&quoted));
}

#[test]
fn a_question_that_is_only_an_image_is_a_row_and_counts_as_a_question() {
    let image = Image::from_url("https://example.com/chart.png");
    let said = [
        Message::user(Content::new().image(image.clone())),
        Message::assistant("A chart."),
        Message::user("thanks"),
    ];
    let mut stopped = Note::ended(Ending::Stopped);
    stopped.shown = Some("You are".to_string());

    let rows = drawn(&said, &[kept(1, &stopped)]);

    let asked = Question::default().with_images([image]);
    assert_eq!(Message::user(asked.content()).content, said[0].content);
    assert_eq!(rows[0], What::Question(asked));
    assert_eq!(rows[1], complete("A chart."));
    assert_eq!(&*answer(&rows[3]).text, "You are");
}

#[test]
fn a_command_stands_where_it_was_run_and_takes_no_answers_place() {
    let noted = |body: &str| {
        let name = "note_01h455vb4pex5vsknk084sn02q";
        format!("[note {name}] The app wrote this.\n{body}\n[end of note {name}]")
    };
    let about = |command: &str, printed: &str, ended: &str| {
        noted(&format!("{NOTE_OPENING}\n$ {command}\n{printed}\n{ended}"))
    };
    let said = [
        Message::user(about("ls", "notes.txt", "[exit code 0]")),
        Message::user("one"),
        Message::assistant("first"),
        Message::user(noted("The build is green.")),
        Message::user(about("false", "(no output)", "[exit code 1]")),
    ];
    let command = |command: &str, printed: &[&str], code| {
        let lines = printed.iter().map(|line| OutputLine::plain(*line));
        What::Command(Command::new(
            command,
            Printed::default().followed_by(lines),
            shell::Ending::Exited(Some(code)),
        ))
    };

    assert_eq!(
        drawn(&said, &[]),
        [
            command("ls", &["notes.txt"], 0),
            question("one"),
            complete("first"),
            What::Noted(Arc::from("The build is green.")),
            command("false", &[], 1),
        ]
    );
}

#[test]
fn a_turn_with_calls_reads_back_as_the_person_saw_it() {
    // The text as it arrived: two rounds, with the calls between.
    let streamed = "Let me look.The file has fourteen lines.";
    let failed = Some(Returned::new(false, "exit code 2"));
    let given = Answer {
        tools: [
            call("read_file", 12, Consent::NotAsked, returned(json!("hi"))),
            call("write_file", 12, Consent::Declined, None),
            call("bash", 12, Consent::AlwaysAllowed, failed),
        ]
        .into(),
        answered_by: by("gemma3:27b"),
        elapsed: Some(Duration::from_millis(4_210)),
        receipt: Some(Receipt {
            elapsed_ms: 4_210,
            input_tokens: 1_200,
            cached_tokens: 800,
            output_tokens: 310,
            incomplete: false,
            cap: Some(TokenCap::exact(412_300, 2_000_000)),
            bill: Bill::of(
                Cost::Micros(42_100),
                Some(Dollars::exact(420_000, Some(5_000_000))),
            ),
            agents: Agents::NotSaid,
        }),
        ..Answer::complete(streamed)
    };
    // The engine keeps the answer in the pieces the rounds gave.
    let said = [
        Message::user("how long is notes.txt?"),
        Message::assistant("Let me look."),
        Message::assistant("The file has fourteen lines."),
    ];

    let note = given.note(&said[1..]);
    // The messages would give the pieces a blank line apart, where the calls
    // say they were made twelve bytes into the text.
    assert_eq!(note.shown.as_deref(), Some(streamed));

    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(rows.len(), 2);
    assert_eq!(answer(&rows[1]), &in_turn(&given));
}

#[test]
fn an_answer_the_messages_give_back_is_not_kept_twice() {
    let note = Answer::complete("Third.").note(&[Message::assistant("Third.")]);

    assert_eq!(note, Note::ended(Ending::Complete));
}

#[test]
fn an_answer_that_the_token_limit_ended_says_so_when_it_is_read_again() {
    let bill = Bill::of(Cost::NotReported, None).at_least(Some(42_100));
    let given = Answer {
        cut_at_limit: true,
        elapsed: Some(Duration::from_millis(900)),
        receipt: Some(Receipt {
            elapsed_ms: 900,
            bill,
            agents: Agents::NoneWorked,
            ..Receipt::default()
        }),
        ..Answer::complete("The three parts are the")
    };
    let said = [
        Message::user("go on"),
        Message::assistant("The three parts are the"),
    ];

    let note = given.note(&said[1..]);
    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(answer(&rows[1]), &in_turn(&given));

    // A chat of 0.44 has neither, and nothing is said of what is not there.
    let plain = Answer::complete("Third.").note(&[Message::assistant("Third.")]);
    let written = serde_json::to_value(&plain).expect("it is written");
    assert_eq!(written.get("cut_at_limit"), None);
    let bill = Bill::of(Cost::NotReported, None);
    let written = serde_json::to_value(bill).expect("it is written");
    assert_eq!(written, json!({ "cost": "not_reported" }));
}

#[test]
fn a_try_that_failed_keeps_its_text_and_why() {
    let given = Answer {
        ending: Ending::Failed,
        why: Some(Arc::from("the model server is gone")),
        ..Answer::complete("I will")
    };
    let said = [Message::user("go on"), Message::assistant("I will")];

    let note = given.note(&said[1..]);

    assert_eq!(note.shown.as_deref(), Some("I will"));
    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(answer(&rows[1]), &in_turn(&given));
}

#[test]
fn a_question_that_was_tried_twice_has_both_tries() {
    let first = Answer {
        ending: Ending::Stopped,
        tools: [call(
            "read_file",
            12,
            Consent::Allowed,
            returned(json!("hi")),
        )]
        .into(),
        ..Answer::complete("I will look.")
    };
    let second = Answer::complete("It says hi.");
    let asked = ToolCall {
        id: "call_read_file".to_string(),
        name: "read_file".to_string(),
        arguments: json!({ "path": "notes.txt" }),
    };
    let round = [
        Message::assistant_with_tools("I will look.", vec![asked]),
        Message::tool("call_read_file", "hi"),
    ];
    let notes = [
        kept(0, &first.note(&round)),
        // What only the second try left does not hold the first one's.
        kept(0, &second.note(&[])),
    ];
    let said: Vec<Message> = [Message::user("read it")]
        .into_iter()
        .chain(round)
        .chain([Message::assistant("It says hi."), Message::user("thanks")])
        .collect();

    assert_eq!(
        drawn(&said, &notes),
        [
            question("read it"),
            What::Answer(Arc::new(in_turn(&first))),
            What::Answer(Arc::new(in_turn(&second))),
            question("thanks"),
            What::Answer(Arc::default()),
        ]
    );
}

#[test]
fn a_long_page_a_turn_read_is_still_listed() {
    let given = researched();
    assert_eq!((given.sources.pages.len(), given.sources.excerpts), (1, 1));
    let said = [
        Message::user("news?"),
        Message::assistant("Nothing is new."),
    ];

    let rows = drawn(&said, &[kept(0, &given.note(&said[1..]).clipped())]);

    let again = answer(&rows[1]);
    let page = again.tools[1].result.as_ref().expect("it returned");
    assert!(page.output_clipped.is_some());
    assert_eq!(again.sources, given.sources);
}

#[test]
fn a_turn_saved_before_pages_were_listed_lists_them_only_when_all_is_there() {
    let said = [
        Message::user("news?"),
        Message::assistant("Nothing is new."),
    ];
    let listed = |note: &Note| answer(&drawn(&said, &[kept(0, note)])[1]).sources.clone();
    let mut note = researched().note(&said[1..]).clipped();
    note.sources = TurnSources::default();

    // How far the long page was read went with the rest of it.
    assert!(listed(&note).is_empty());

    // With every call whole, the calls say it.
    note.tools.truncate(1);
    assert_eq!(listed(&note).excerpts, 2);

    // Unless some of the calls had no room.
    note.tools_dropped = Some(1);
    assert!(listed(&note).is_empty());
}

#[test]
fn a_text_kept_in_part_gives_way_to_one_the_messages_hold_whole() {
    let mut note = Note::ended(Ending::Complete);
    note.shown = Some("Once upon".to_string());
    note.shown_clipped = Some(70_000);
    let asked = Message::user("a story");
    let whole = Message::assistant("Once upon a time.");

    let rows = drawn(&[asked.clone(), whole], &[kept(0, &note)]);
    assert_eq!(&*answer(&rows[1]).text, "Once upon a time.");
    assert_eq!(answer(&rows[1]).clipped, None);

    let rows = drawn(&[asked], &[kept(0, &note)]);
    assert_eq!(&*answer(&rows[1]).text, "Once upon");
    assert_eq!(answer(&rows[1]).clipped, Some(70_000));
}

#[test]
fn a_call_always_stands_between_two_characters_of_the_text() {
    let mut note = Note::ended(Ending::Stopped);
    note.shown = Some("aé".to_string());
    note.tools = vec![
        call("one", 2, Consent::NotAsked, None),
        call("two", 99, Consent::NotAsked, None),
    ];

    let rows = drawn(&[Message::user("go")], &[kept(0, &note)]);

    let places: Vec<_> = answer(&rows[1]).tools.iter().map(|tool| tool.at).collect();
    assert_eq!(places, [1, 3]);
}

#[test]
fn what_was_added_while_a_turn_ran_is_part_of_its_answer() {
    let added = |text: &str, at| Added::new(Question::new(text), at);
    let first = Answer {
        ending: Ending::Stopped,
        added: [added("in metres", 7)].into(),
        ..Answer::complete("Let me measure")
    };
    let second = Answer {
        added: [added("and feet", 0), added("thanks", 9)].into(),
        ..Answer::complete("3 m, 10 ft")
    };
    let said = [
        Message::user("how tall is it?"),
        Message::user("in metres"),
        Message::user("and feet"),
        Message::assistant("3 m, 10 ft"),
        Message::user("thanks"),
        Message::user("how wide?"),
        Message::assistant("2 m"),
    ];
    let third = Answer::complete("2 m");
    let notes = [
        kept(0, &first.note(&[])),
        kept(0, &second.note(&said[2..5])),
        kept(4, &third.note(&said[6..])),
    ];

    assert_eq!(
        drawn(&said, &notes),
        [
            question("how tall is it?"),
            What::Answer(Arc::new(in_turn(&first))),
            What::Answer(Arc::new(in_turn(&second))),
            question("how wide?"),
            What::Answer(Arc::new(in_turn(&third))),
        ]
    );
}

#[test]
fn what_an_older_note_does_not_count_stands_behind_the_call_before_it() {
    let calls = vec![crate::messages::ToolCall {
        id: "call_measure".to_string(),
        name: "measure".to_string(),
        arguments: json!({}),
    }];
    let said = [
        Message::user("how tall is it?"),
        Message::assistant_with_tools("Let me measure.", calls),
        Message::tool("call_measure", "3 m"),
        Message::user("in feet"),
        Message::assistant("10 ft."),
    ];
    let measured = Answer {
        tools: [call(
            "measure",
            15,
            Consent::NotAsked,
            returned(json!("3 m")),
        )]
        .into(),
        ..Answer::complete("Let me measure.10 ft.")
    };
    let mut note = measured.note(&said[1..]);
    note.added_at.clear();

    let rows = drawn(&said, &[kept(0, &note)]);

    assert_eq!(rows.len(), 2);
    let in_feet = Added::new(Question::new("in feet"), 15).after_calls(1);
    assert_eq!(*answer(&rows[1]).added, [in_feet]);
}

#[test]
fn what_an_agent_asked_is_kept_and_an_older_note_has_none() {
    let turn = TurnId::new();
    let asked = AgentCall::new("scout", turn, call("edit", 4, Consent::Unanswered, None));
    let answered = Answer {
        for_agents: [asked].into(),
        ..Answer::complete("Done.")
    };
    let said = [Message::user("edit it"), Message::assistant("Done.")];
    let note = answered.note(&said[1..]);
    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(answer(&rows[1]).for_agents, answered.for_agents);

    let mut older = serde_json::to_value(&note).expect("it is written");
    let fields = older.as_object_mut().expect("fields");
    assert!(fields.remove("for_agents").is_some());
    let older = serde_json::from_value(older).expect("it is read");
    let rows = drawn(&said, &[kept(0, &older)]);
    assert!(answer(&rows[1]).for_agents.is_empty());
}

#[test]
fn a_message_keeps_its_place_among_calls_with_no_words_between_them() {
    let looks = |name| call(name, 0, Consent::NotAsked, returned(json!("seen")));
    let in_feet = |calls| Added::new(Question::new("in feet"), 0).after_calls(calls);
    let measured = Answer {
        tools: [looks("one"), looks("two")].into(),
        added: [in_feet(1)].into(),
        ..Answer::complete("10 ft.")
    };
    let said = [
        Message::user("how tall is it?"),
        Message::user("in feet"),
        Message::assistant("10 ft."),
    ];
    let mut note = measured.note(&said[1..]);
    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(*answer(&rows[1]).added, [in_feet(1)]);

    // One from before that was kept can only go by the text.
    note.added_after.clear();
    let rows = drawn(&said, &[kept(0, &note)]);
    assert_eq!(*answer(&rows[1]).added, [in_feet(2)]);
}

#[test]
fn the_last_exchange_is_the_last_question_and_all_that_came_after() {
    let said = [
        Message::user("one"),
        Message::assistant("first"),
        Message::user("two"),
        Message::user("three"),
        Message::assistant("third"),
    ];
    let mut all = rows(&said, &[]).to_vec();
    let ran = Command::new("ls", Printed::default(), shell::Ending::Exited(Some(0)));
    all.push(Row::new(What::Command(ran)));

    let last = last_exchange(&all).expect("something was asked");

    // The second question got no answer, so nothing of one is counted.
    assert_eq!(last.earlier, 3);
    assert_eq!(*last.rows, all[4..]);
    assert_eq!(last_exchange(&[]), None);
}

/// An older note does not say whether agents worked. Without a call, none did.
#[test]
fn an_older_receipt_is_whole_only_when_nothing_was_called() {
    let agents = |tools: Vec<Tool>, dropped| {
        let mut note = Note::ended(Ending::Complete);
        note.receipt = Some(Receipt::default());
        note.tools = tools;
        note.tools_dropped = dropped;
        let said = [Message::user("one"), Message::assistant("First.")];
        match drawn(&said, &[kept(0, &note)]).pop() {
            Some(What::Answer(answer)) => answer.receipt.expect("a receipt").agents,
            other => panic!("not an answer: {other:?}"),
        }
    };
    let call = Tool::new("call_1", "ask_scout", json!({}), Consent::NotAsked);
    assert_eq!(agents(Vec::new(), None), Agents::NoneWorked);
    assert_eq!(agents(vec![call], None), Agents::NotSaid);
    assert_eq!(agents(Vec::new(), Some(3)), Agents::NotSaid);
}
