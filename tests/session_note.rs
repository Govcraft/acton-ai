//! The notes of saved turns, as an application outside the library reads
//! and writes them.
//!
//! The files in `session_notes` were written by the desktop app's own code,
//! at commit 319912c, before the format moved into the library. They stand
//! for the chats people have already saved, so they are never written
//! again: a change that breaks this test loses what those chats show.

use acton_ai::memory::TurnNote;
use acton_ai::messages::Message;
use acton_ai::session::note::{
    self, AnsweredBy, Bill, Consent, Cost, Dollars, Ending, Kept, Note, Receipt, Returned, Sent,
    TokenCap, Tool,
};
use acton_ai::tools::HowRead;
use acton_ai::types::TurnId;
use serde_json::{json, Value};

const ANSWERED: &str = include_str!("session_notes/answered.json");
const STOPPED: &str = include_str!("session_notes/stopped.json");
const FAILED: &str = include_str!("session_notes/failed.json");
const NO_PRICE: &str = include_str!("session_notes/no_price.json");

fn kept(text: &str) -> Kept {
    note::read(&TurnNote::new(TurnId::new(), text)).expect("a note of the desktop app is read")
}

#[test]
fn an_answered_turn_the_desktop_saved_reads_back_whole() {
    let Kept { question, note, .. } = kept(ANSWERED);

    assert_eq!(question, 0);
    assert_eq!(note.ending, Ending::Complete);
    assert_eq!(note.shown.as_deref(), Some("First this.Then that."));
    let by = note.answered_by.expect("what answered");
    assert_eq!((&*by.provider, &*by.model), ("far", "far-model"));
    assert_eq!(by.place, Sent::Host("api.example.com".to_string()));

    let receipt = note.receipt.expect("what it took");
    assert_eq!(receipt.elapsed_ms, 4_210);
    assert_eq!(
        (
            receipt.input_tokens,
            receipt.cached_tokens,
            receipt.output_tokens
        ),
        (1_200, 800, 310)
    );
    assert_eq!(
        receipt.cap,
        Some(TokenCap::exact(412_300, 2_000_000).about())
    );
    let stands = Dollars::exact(420_000, Some(5_000_000)).about().partly();
    assert_eq!(receipt.bill, Bill::of(Cost::Micros(42_100), Some(stands)));

    let consents: Vec<Consent> = note.tools.iter().map(|tool| tool.consent).collect();
    assert_eq!(
        consents,
        [
            Consent::NotAsked,
            Consent::AlwaysAllowed,
            Consent::Allowed,
            Consent::Declined
        ]
    );
    let places: Vec<usize> = note.tools.iter().map(|tool| tool.at).collect();
    assert_eq!(places, [0, 11, 11, 21]);
    assert_eq!(note.tools[2].arguments["content"], "é\n");
    let page = note.tools[1].result.as_ref().expect("the page came back");
    assert_eq!(page.output, None);
    let cut = page.output_clipped.as_ref().expect("its start was kept");
    assert_eq!((cut.bytes, cut.head.len()), (17_410, note::HEAD_MAX));
    let refused = note.tools[3].result.as_ref().expect("it was answered");
    assert!(!refused.success);

    assert_eq!(note.sources.pages.len(), 1);
    assert_eq!(note.sources.pages[0].how, HowRead::ReadInPart);
    assert_eq!(note.sources.pages[0].title.as_deref(), Some("Releases"));
    assert_eq!(note.sources.excerpts, 1);
}

#[test]
fn turns_without_an_answer_and_without_a_price_read_back_too() {
    let stopped = kept(STOPPED);
    assert_eq!(stopped.question, 1);
    assert_eq!(stopped.note.ending, Ending::Stopped);
    assert_eq!(
        stopped.note.shown.as_deref(),
        Some("The first half of an ans")
    );
    assert_eq!(stopped.note.tools[0].consent, Consent::Unanswered);
    assert_eq!(stopped.note.tools[0].result, None);
    assert_eq!(
        stopped.note.answered_by.expect("who").place,
        Sent::ChatGptPlan
    );

    let failed = kept(FAILED).note;
    assert_eq!(failed.ending, Ending::Failed);
    assert_eq!(failed.why.as_deref(), Some("the server did not answer"));
    assert_eq!(failed.answered_by.expect("who").place, Sent::Here);

    let free = kept(NO_PRICE).note;
    assert_eq!(free.answered_by.expect("who").place, Sent::BuiltIn);
    assert_eq!(free.receipt.expect("what it took").bill.cost, Cost::NoPrice);
}

/// Whatever is read is written the same way but for the name, so nothing a
/// saved chat shows is lost on the way.
#[test]
fn a_note_of_the_desktop_is_written_again_with_every_field() {
    for text in [ANSWERED, STOPPED, FAILED, NO_PRICE] {
        let Kept {
            question,
            turn_id,
            note,
            ..
        } = kept(text);
        let again = note.for_turn(turn_id, question).expect("it fits");

        let mut before: Value = serde_json::from_str(text).expect("JSON");
        assert_eq!(before["app"], "acton-ai-desktop");
        before["app"] = json!("acton-ai");
        let after: Value = serde_json::from_str(&again.text).expect("JSON");
        assert_eq!(after, before);
    }
}

/// An application can build every part of a note and place it in its chat.
#[test]
fn a_front_end_writes_a_note_and_finds_it_at_its_question() {
    let mut call = Tool::new(
        "call_1",
        "read_file",
        json!({ "path": "notes.txt" }),
        Consent::Allowed,
    );
    call.result = Some(Returned::new(true, "read 14 lines").with_output(json!("text")));
    let mut receipt = Receipt::default();
    receipt.elapsed_ms = 900;
    let mut written = Note::ended(Ending::Complete);
    written.answered_by = Some(AnsweredBy::new("local", "gemma3:27b", Sent::Here));
    written.receipt = Some(receipt);
    written.tools = vec![call];

    let said = [
        Message::user("one"),
        Message::assistant("First."),
        Message::user("two"),
    ];
    let question = note::questions(&said) - 1;
    let stored = written
        .clone()
        .clipped()
        .for_turn(TurnId::new(), question)
        .expect("it fits");

    let notes: Vec<Kept> = [stored].iter().filter_map(note::read).collect();
    assert_eq!(note::latest(&said, &notes), Some(Sent::Here));
    let placed = note::by_question(notes, note::questions(&said));
    assert!(placed[0].is_empty());
    assert_eq!(placed[1][0].note, written);
}
