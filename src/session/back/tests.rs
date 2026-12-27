use super::*;
use crate::kept_files::{FileNow, FileWas, NotKept};
use crate::session::note::{Consent, Returned, Tool};
use crate::session::row::Added;
use serde_json::Value;

fn asked(text: &str) -> Row {
    Row::new(What::Question(Question::new(text)))
}

fn answered(turn: Option<&TurnId>) -> Answer {
    Answer {
        turn: turn.cloned(),
        ..Answer::complete("done")
    }
}

fn row(answer: Answer) -> Row {
    Row::new(What::Answer(Arc::new(answer)))
}

fn file(path: &str, now: FileNow) -> FileChange {
    FileChange {
        path: path.into(),
        was: FileWas::There,
        now,
        seen: None,
    }
}

fn changed(turn: &TurnId, files: Vec<FileChange>, others: usize) -> TurnChanges {
    TurnChanges {
        turn: turn.clone(),
        going_back: false,
        with_later: files.clone(),
        files,
        others,
    }
}

fn paths(work: &Work) -> Vec<String> {
    let shown = |file: &FileChange| file.path.display().to_string();
    work.files.iter().map(shown).collect()
}

#[test]
fn a_point_says_what_its_turn_did_and_what_came_after() {
    let (one, two) = (TurnId::new(), TurnId::new());
    let rows = [
        asked("first"),
        row(answered(Some(&one))),
        asked("second"),
        row(answered(Some(&two))),
    ];
    let mut changes = [
        changed(
            &one,
            vec![
                file("a", FileNow::NotKept(NotKept::TooLarge)),
                file("b", FileNow::AsLeft),
            ],
            1,
        ),
        changed(
            &two,
            vec![file("a", FileNow::AsLeft), file("c", FileNow::ChangedSince)],
            2,
        ),
    ];
    let last = changes[1].files[1].clone();
    changes[0].with_later.push(last);

    let [first, second] = &points(&rows, &changes)[..] else {
        panic!("each question is a point");
    };

    assert_eq!(first.at, rows[0].id);
    assert_eq!(first.asked, one.began());
    assert_eq!(&*first.message.text, "first");
    assert_eq!(paths(&first.by_it), ["a", "b"]);
    assert_eq!(first.by_it.others, 1);
    assert_eq!(paths(&first.since), ["a", "b", "c"]);
    // From before the first turn, `a` can't come back.
    assert_eq!(
        first.since.files[0].now,
        FileNow::NotKept(NotKept::TooLarge)
    );
    assert_eq!(first.since.others, 3);
    assert_eq!(first.since.before, Some(one));
    assert_eq!(second.since, second.by_it);
    assert_eq!(second.since.before, Some(two));
    assert_eq!(second.since.unknown, 0);
}

#[test]
fn a_turn_that_is_not_on_the_list_is_not_known() {
    let (lost, kept, forgotten) = (TurnId::new(), TurnId::new(), TurnId::new());
    let rows = [
        asked("lost"),
        row(answered(Some(&lost))),
        asked("kept"),
        row(answered(Some(&kept))),
        asked("no note"),
        row(answered(None)),
        asked("forgotten"),
        row(answered(Some(&forgotten))),
    ];
    let changes = [changed(&kept, vec![file("a", FileNow::AsLeft)], 0)];

    let points = points(&rows, &changes);

    let first = &points[0];
    assert_eq!((first.by_it.unknown, &first.by_it.before), (1, &None));
    // What is known can still go back, and the rest is said to be missing.
    assert_eq!(first.since.unknown, 3);
    assert_eq!(first.since.before, Some(kept));
    assert_eq!(paths(&first.since), ["a"]);
    assert_eq!(points[1].by_it.unknown, 0);
    assert_eq!(
        (points[2].since.unknown, &points[2].since.before),
        (2, &None)
    );
}

#[test]
fn a_chat_without_notes_offers_the_conversation_alone() {
    let rows = [asked("hi"), row(answered(None))];
    let changes = [changed(&TurnId::new(), vec![file("a", FileNow::AsLeft)], 0)];

    let points = points(&rows, &changes);

    assert_eq!(points.len(), 1);
    assert_eq!(points[0].asked, None);
    assert_eq!(points[0].since.before, None);
    assert_eq!(points[0].since.files, []);
    assert_eq!(points[0].since.unknown, 1);
}

#[test]
fn a_going_back_is_no_point_and_counts_for_what_went_before_it() {
    let (one, two) = (TurnId::new(), TurnId::new());
    let rows = [
        asked("first"),
        row(answered(Some(&one))),
        asked("second"),
        row(answered(Some(&two))),
    ];
    let mut back = changed(&TurnId::new(), vec![file("b", FileNow::AsLeft)], 0);
    back.going_back = true;
    let list = |files: &[&TurnChanges]| files.iter().copied().cloned().collect::<Vec<_>>();
    let one = changed(&one, vec![file("a", FileNow::AsLeft)], 0);
    let two = changed(&two, Vec::new(), 0);
    let mut two_then = two.clone();
    two_then.with_later.clone_from(&back.files);

    let after_both = list(&[&one, &two_then, &back]);
    let points_then = points(&rows, &after_both);
    assert_eq!(points_then.len(), 2);
    assert_eq!(paths(&points_then[0].by_it), ["a"]);
    assert_eq!(paths(&points_then[1].by_it), [""; 0]);
    assert_eq!(paths(&points_then[1].since), ["b"]);
    assert_eq!(undoable(&after_both), Some(&back));

    let between = list(&[&one, &back, &two]);
    assert_eq!(paths(&points(&rows, &between)[1].since), [""; 0]);
    assert_eq!(undoable(&between), None);
    assert_eq!(undoable(&[]), None);
}

#[test]
fn every_try_of_a_message_and_what_was_added_belong_to_it() {
    let (one, two) = (TurnId::new(), TurnId::new());
    let mut second = answered(Some(&two));
    second.added = [Added::new(Question::new("in metres"), 0)].into();
    let rows = [asked("go"), row(answered(Some(&one))), row(second)];
    let changes = [
        changed(&one, vec![file("a", FileNow::AsLeft)], 0),
        changed(&two, vec![file("b", FileNow::AsLeft)], 0),
    ];

    let points = points(&rows, &changes);

    assert_eq!(points.len(), 1);
    assert_eq!(points[0].meanwhile, [Question::new("in metres")]);
    assert_eq!(paths(&points[0].by_it), ["a", "b"]);
    assert_eq!(points[0].by_it.before, Some(one));
}

#[test]
fn facts_count_when_the_tool_changed_them() {
    let call = |name: &str, success| {
        let mut tool = Tool::new("call", name, Value::Null, Consent::NotAsked);
        tool.result = Some(Returned::new(success, ""));
        tool
    };
    let mut answer = answered(None);
    answer.tools = [
        call(MEMORY_SAVE_TOOL, true),
        call(MEMORY_FORGET_TOOL, true),
        call(MEMORY_UPDATE_TOOL, false),
        call("memory_search", true),
    ]
    .into();

    let points = points(&[asked("remember"), row(answer)], &[]);

    assert_eq!(points[0].since.facts, 2);
}
