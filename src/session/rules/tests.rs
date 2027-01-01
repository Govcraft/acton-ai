use super::*;
use crate::policy::ToolInvocation;
use crate::session::row::AskedBy;
use crate::shell;
use crate::types::CorrelationId;
use serde_json::json;

/// This many seconds into a made-up day.
fn at(seconds: u32) -> EventTime {
    EventTime::parse_rfc3339(&format!("2026-12-27T00:00:{seconds:02}Z")).expect("a time")
}

fn submit(rules: &mut Rules, text: &str) -> (RowId, Vec<Effect>) {
    let row = RowId::new();
    let effects = rules.apply(Event::Submitted {
        row: row.clone(),
        said: Question::new(text),
        goes: Goes::default(),
        at: at(0),
    });
    (row, effects)
}

/// The one question that is put to the model by `effects`.
fn asked(effects: &[Effect]) -> (TurnId, &str, bool) {
    match effects {
        [Effect::Ask { turn, said, again }] => (turn.clone(), &said.text, *again),
        other => panic!("expected one question, got {other:?}"),
    }
}

/// The one row that is to be saved by `effects`.
fn to_save(effects: &[Effect]) -> RowId {
    match effects {
        [Effect::Save { row }] => row.clone(),
        other => panic!("expected one save, got {other:?}"),
    }
}

fn end(rules: &mut Rules, turn: &TurnId, outcome: Outcome) -> Vec<Effect> {
    let effects = rules.apply(Event::TurnEnded {
        turn: turn.clone(),
        outcome,
        at: at(9),
    });
    let settled = rules.apply(Event::TurnSettled { turn: turn.clone() });
    effects.into_iter().chain(settled).collect()
}

fn saved(rules: &mut Rules, row: RowId) -> Vec<Effect> {
    rules.apply(Event::Saved { row, at: at(10) })
}

fn not_saved(rules: &mut Rules, row: RowId) -> Vec<Effect> {
    rules.apply(Event::NotSaved {
        row,
        why: Arc::from("the disk is full"),
        at: at(10),
    })
}

fn wrote(rules: &mut Rules, turn: &TurnId, text: &str) {
    let (turn, text) = (turn.clone(), text.to_string());
    assert_eq!(rules.apply(Event::Wrote { turn, text }), []);
}

fn started(rules: &mut Rules, turn: &TurnId, call: &str) {
    rules.apply(Event::ToolStarted {
        turn: turn.clone(),
        call: call.to_string(),
        name: "bash".to_string(),
        arguments: json!({}),
    });
}

fn returned(rules: &mut Rules, turn: &TurnId, call: &str) {
    rules.apply(Event::ToolEnded {
        turn: turn.clone(),
        call: call.to_string(),
        returned: Returned::new(true, "done"),
        refused: None,
    });
}

fn last_answer(rules: &Rules) -> Arc<Answer> {
    match rules.view().rows.last().map(|row| row.what.clone()) {
        Some(What::Answer(answer)) => answer,
        other => panic!("expected an answer, got {other:?}"),
    }
}

/// The texts that wait.
fn waiting(rules: &Rules) -> Vec<String> {
    let queue = rules.view().queue;
    queue
        .waiting()
        .iter()
        .map(|waits| waits.text.to_string())
        .collect()
}

/// A chat with one question that ended this way and is saved.
fn after(outcome: Outcome) -> Rules {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut rules, &turn, outcome));
    assert_eq!(saved(&mut rules, row), []);
    rules
}

#[test]
fn a_question_is_asked_shown_answered_and_saved() {
    let mut rules = Rules::default();

    let (question, effects) = submit(&mut rules, "  what is new? ");
    let (turn, text, again) = asked(&effects);
    assert_eq!((text, again), ("what is new?", false));
    let view = rules.view();
    assert_eq!(view.rows[0].id, question);
    let live = view.turn.expect("a turn runs");
    assert_eq!((live.step, live.since), (Step::Sending, at(0)));

    rules.apply(round_started(&turn, false));
    assert_eq!(rules.view().turn.expect("runs").step, Step::Thinking);
    wrote(&mut rules, &turn, "Nothing");
    assert_eq!(rules.view().turn.expect("runs").step, Step::Answering);

    let effects = end(&mut rules, &turn, Outcome::answered("Nothing is new."));

    // The answer keeps the row it grew in, and the view says it is not
    // saved until the store has answered.
    assert_eq!(to_save(&effects), live.row);
    let view = rules.view();
    assert_eq!((view.turn, view.rows.len()), (None, 2));
    assert_eq!(view.rows[1].id, live.row);
    assert_eq!(view.unsaved.rows.to_vec(), vec![live.row.clone()]);
    let answer = last_answer(&rules);
    assert_eq!(&*answer.text, "Nothing is new.");
    assert_eq!(answer.turn, Some(turn));

    assert_eq!(saved(&mut rules, live.row), []);
    assert_eq!(rules.view().unsaved, Unsaved::default());
}

#[test]
fn a_call_stands_behind_the_words_written_before_it() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    wrote(&mut rules, &turn, "Let me ");
    started(&mut rules, &turn, "call_1");
    // Its last words come after the call was announced.
    wrote(&mut rules, &turn, "look.");
    assert_eq!(rules.view().turn.expect("runs").step, Step::Working);
    returned(&mut rules, &turn, "call_1");
    assert_eq!(rules.view().turn.expect("runs").step, Step::Answering);
    wrote(&mut rules, &turn, "Done.");
    // The server uses the name again, and that call never returns.
    started(&mut rules, &turn, "call_1");

    end(&mut rules, &turn, Outcome::answered("Done."));

    let answer = last_answer(&rules);
    assert_eq!(&*answer.text, "Let me look.Done.");
    let calls: Vec<_> = answer
        .tools
        .iter()
        .map(|tool| (tool.at, tool.result.is_some()))
        .collect();
    assert_eq!(calls, [(12, true), (17, false)]);
}

#[test]
fn what_is_sent_meanwhile_goes_once_the_answer_is_saved() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let (second, effects) = submit(&mut rules, "two");
    assert_eq!(effects, []);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    // Sent while the store is asked, it goes behind the one that waits.
    assert_eq!(submit(&mut rules, "three").1, []);
    assert_eq!(waiting(&rules), ["two", "three"]);

    let effects = saved(&mut rules, row);

    assert_eq!(asked(&effects).1, "two");
    assert_eq!(rules.view().rows[2].id, second);
    assert_eq!(waiting(&rules), ["three"]);
}

#[test]
fn images_wait_and_go_with_their_words() {
    let image = crate::messages::Image::from_url("https://example.com/chart.png");
    let mut rules = Rules::default().unstored();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let said = Question::new("!what is this?").with_images([image]);
    rules.apply(Event::Submitted {
        row: RowId::new(),
        said: said.clone(),
        goes: Goes::default(),
        at: at(1),
    });

    // With no store there is no save to wait for. And words that come with
    // an image are no command, whatever they begin with.
    match &end(&mut rules, &turn, Outcome::answered("1"))[..] {
        [Effect::Ask { said: sent, .. }] => assert_eq!(*sent, said),
        other => panic!("expected the question, got {other:?}"),
    }
}

#[test]
fn a_message_taken_back_does_not_go() {
    let mut rules = Rules::default().unstored();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let (row, _) = submit(&mut rules, "two");

    rules.apply(Event::TakenBack { row });

    assert_eq!(end(&mut rules, &turn, Outcome::answered("1")), []);
}

#[test]
fn a_failed_answer_holds_what_waits_until_the_person_sends_it() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    submit(&mut rules, "two");
    let row = to_save(&end(&mut rules, &turn, Outcome::failed("no server")));
    assert_eq!(saved(&mut rules, row), []);
    assert_eq!(last_answer(&rules).why.as_deref(), Some("no server"));

    let effects = rules.apply(Event::NextSent { at: at(20) });

    assert_eq!(asked(&effects).1, "two");
}

#[test]
fn a_stop_reaches_only_the_turn_it_names() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = rules.view().turn.expect("runs").row;
    wrote(&mut rules, &turn, "Half");

    let other = RowId::new();
    assert_eq!(rules.apply(Event::StopRequested { row: other }), []);
    let stop = Event::StopRequested { row };
    let cancel = Effect::CancelTurn {
        turn: turn.clone(),
        by_the_person: true,
    };
    assert_eq!(rules.apply(stop.clone()), [cancel]);
    assert_eq!(rules.apply(stop), []);

    // What the model still writes is not part of what the person saw.
    wrote(&mut rules, &turn, " and more");
    rules.apply(round_started(&turn, false));
    assert_eq!(rules.view().turn.expect("runs").step, Step::Stopping);
    end(&mut rules, &turn, Outcome::stopped());
    let answer = last_answer(&rules);
    assert_eq!((&*answer.text, answer.ending), ("Half", Ending::Stopped));
}

fn round_started(turn: &TurnId, starts_over: bool) -> Event {
    Event::RoundStarted {
        turn: turn.clone(),
        starts_over,
    }
}

#[test]
fn what_a_request_wrote_before_it_broke_off_is_no_part_of_the_answer() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let text = |rules: &Rules| {
        let live = rules.view().turn.expect("runs");
        (live.text.to_string(), live.round_at)
    };
    rules.apply(round_started(&turn, false));
    wrote(&mut rules, &turn, "I look.");
    started(&mut rules, &turn, "call_1");
    returned(&mut rules, &turn, "call_1");
    rules.apply(round_started(&turn, false));
    wrote(&mut rules, &turn, "The salt");
    assert_eq!(text(&rules), ("I look.The salt".to_string(), 7));

    rules.apply(round_started(&turn, true));
    assert_eq!(text(&rules), ("I look.".to_string(), 7));
    wrote(&mut rules, &turn, "Elias");
    end(&mut rules, &turn, Outcome::answered("Elias"));
    let answer = last_answer(&rules);
    assert_eq!((&*answer.text, answer.tools[0].at), ("I look.Elias", 7));
}

#[test]
fn news_of_another_turn_changes_nothing() {
    let mut rules = Rules::default();
    submit(&mut rules, "one");
    let before = rules.view();
    let old = TurnId::new();

    wrote(&mut rules, &old, "late");
    started(&mut rules, &old, "call_1");
    returned(&mut rules, &old, "call_1");
    assert_eq!(end(&mut rules, &old, Outcome::answered("late")), []);
    assert_eq!(saved(&mut rules, RowId::new()), []);
    assert_eq!(not_saved(&mut rules, RowId::new()), []);

    assert_eq!(rules.view(), before);
}

#[test]
fn a_command_runs_as_the_person_and_leaves_a_row() {
    let mut rules = Rules::default();
    let (row, effects) = submit(&mut rules, "!ls -l");
    let command: Arc<str> = Arc::from("ls -l");
    let run = Effect::RunCommand {
        row: row.clone(),
        command: Arc::clone(&command),
    };
    assert_eq!(effects, [run]);
    submit(&mut rules, "what are these?");
    let stop = Event::StopRequested { row: row.clone() };
    let stopping = Effect::StopCommand { row: row.clone() };
    assert_eq!(rules.apply(stop.clone()), [stopping]);
    assert_eq!(rules.apply(stop), []);
    assert!(rules.view().command.expect("it runs").stopping);

    let ran = Command::new(
        command,
        super::super::row::Printed::default(),
        shell::Ending::Stopped,
    );
    let effects = rules.apply(Event::CommandEnded {
        row: row.clone(),
        ran,
        at: at(3),
    });

    // The question waits until the store has the command.
    assert_eq!(to_save(&effects), row);
    match &rules.view().rows[0].what {
        What::Command(ran) => assert_eq!(ran.took, Some(std::time::Duration::from_secs(3))),
        other => panic!("expected the command, got {other:?}"),
    }
    assert_eq!(asked(&saved(&mut rules, row)).1, "what are these?");
}

#[test]
fn nothing_is_sent_for_nothing() {
    let mut rules = Rules::default();
    for text in ["", "  \n", "!", " ! "] {
        let (row, effects) = submit(&mut rules, text);
        let because = Refusal::Empty;
        assert_eq!(effects, [Effect::Refused { row, because }]);
    }
    assert_eq!(rules.view(), View::default());
}

#[test]
fn what_is_sent_after_a_failure_is_not_held_while_the_turn_is_saved() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let effects = end(&mut rules, &turn, Outcome::failed("no such host"));
    let [Effect::Save { row: saving }] = &effects[..] else {
        panic!("expected a save, got {effects:?}");
    };

    // The failure is on the screen, and the store has not answered yet.
    let row = RowId::new();
    let sent = Event::ErrandSent {
        row: row.clone(),
        text: "/login".into(),
        alone: false,
        at: at(1),
    };
    assert_eq!(rules.apply(sent), []);
    assert!(!rules.holds_what_waits());

    let text = "/login".into();
    assert_eq!(
        saved(&mut rules, saving.clone()),
        [Effect::BeginErrand { row, text }]
    );
}

#[test]
fn an_image_that_no_model_takes_is_refused_before_it_is_a_question() {
    let mut rules = Rules::default();
    let row = RowId::new();
    let image = crate::messages::Image::from_base64("image/tiff", "AAAA");
    let effects = rules.apply(Event::Submitted {
        row: row.clone(),
        said: Question::new("what is this?").with_images([image]),
        goes: Goes::default(),
        at: at(1),
    });
    assert!(
        matches!(&*effects, [Effect::Refused { row: named, because: Refusal::Image(_) }] if *named == row),
        "{effects:?}"
    );
    assert_eq!(rules.view(), View::default());
}

#[test]
fn an_unanswered_question_is_tried_where_it_stands() {
    let mut rules = after(Outcome::failed("no server"));
    assert_eq!(rules.view().retry(), Some(Retry::TryAgain));

    let effects = rules.apply(Event::Retried {
        row: RowId::new(),
        at: at(20),
    });

    let (_, text, again) = asked(&effects);
    assert_eq!((text, again), ("one", true));
    assert_eq!(rules.view().rows.len(), 2);
    assert_eq!(rules.view().retry(), None);
}

/// A chat whose one question ended this way, and what the store is at.
fn while_saving(outcome: Outcome) -> (Rules, RowId) {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    let row = to_save(&end(&mut rules, &turn, outcome));
    (rules, row)
}

fn try_again() -> Event {
    Event::Retried {
        row: RowId::new(),
        at: at(9),
    }
}

#[test]
fn another_try_waits_for_the_store() {
    type Save = fn(&mut Rules, RowId) -> Vec<Effect>;
    for over in [saved as Save, not_saved] {
        let (mut rules, row) = while_saving(Outcome::failed("no server"));
        assert_eq!(rules.view().retry(), Some(Retry::TryAgain));
        assert_eq!(rules.apply(try_again()), []);
        // What is sent after it stays behind it, and nobody goes back in
        // between.
        submit(&mut rules, "two");
        assert_eq!(
            rules.apply(Event::GoBackRequested),
            [Effect::NotBack(NotBack::Busy)]
        );

        let (turn, said, again) = {
            let effects = over(&mut rules, row);
            let (turn, said, again) = asked(&effects);
            (turn, said.to_string(), again)
        };

        assert_eq!((said.as_str(), again), ("one", true));
        assert_eq!(waiting(&rules), ["two"]);
        // It is made once: the next to go is what was sent after it.
        let mut next = end(&mut rules, &turn, Outcome::answered("1"));
        while let [Effect::Save { row }] = &*next {
            let row = row.clone();
            next = saved(&mut rules, row);
        }
        assert_eq!(asked(&next).1, "two");
    }
}

#[test]
fn another_try_waits_for_the_store_and_for_a_choice() {
    let chosen = |holds| Event::Chosen { holds, at: at(11) };
    for holds in [false, true] {
        // The store is done first, and then the choice.
        let (mut rules, row) = while_saving(Outcome::failed("no server"));
        rules.apply(try_again());
        rules.apply(Event::Choosing);
        assert_eq!(saved(&mut rules, row), []);
        assert_eq!(rules.apply(chosen(holds)).is_empty(), holds);

        // And the other way around.
        let (mut rules, row) = while_saving(Outcome::failed("no server"));
        rules.apply(try_again());
        rules.apply(Event::Choosing);
        assert_eq!(rules.apply(chosen(holds)), []);
        assert_eq!(saved(&mut rules, row).is_empty(), holds);
    }
}

#[test]
fn another_try_that_waits_stays_through_a_pause() {
    let (mut rules, row) = while_saving(Outcome::failed("no server"));
    rules.apply(try_again());
    rules.apply(Event::Paused);
    assert_eq!(saved(&mut rules, row), []);
    assert!(!rules.is_at_rest(), "a try waits");

    let effects = rules.apply(Event::Resumed { at: at(12) });

    assert_eq!(asked(&effects).1, "one");
}

#[test]
fn another_try_does_not_wait_for_a_model_to_be_picked() {
    let (mut rules, row) = while_saving(Outcome::failed("no server"));
    let may_ask = |may_ask| Event::MayAsk { may_ask, at: at(9) };
    rules.apply(may_ask(false));
    rules.apply(try_again());

    assert_eq!(saved(&mut rules, row), []);

    // Nothing is about to begin, now or once there is a model.
    assert_eq!(rules.apply(may_ask(true)), []);
    assert_eq!(rules.apply(Event::GoBackRequested), [Effect::GoBack]);
}

#[test]
fn a_held_message_sent_while_the_store_is_at_work_goes_after_it() {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    submit(&mut rules, "two");
    submit(&mut rules, "three");
    let row = to_save(&end(&mut rules, &turn, Outcome::failed("no server")));
    assert!(rules.view().queue.is_held());

    assert_eq!(rules.apply(Event::NextSent { at: at(9) }), []);
    assert!(!rules.view().queue.is_held());

    assert_eq!(asked(&saved(&mut rules, row)).1, "two");
    assert_eq!(waiting(&rules), ["three"]);
}

fn tasks_have_news() -> Event {
    Event::TasksHaveNews {
        row: RowId::new(),
        at: at(9),
    }
}

/// Whether this puts a question that nobody wrote.
fn goes_on(rules: &Rules, effects: &[Effect]) -> bool {
    let asks = effects
        .iter()
        .any(|effect| matches!(effect, Effect::Ask { .. }));
    let rows = rules.view().rows;
    let last = rows.iter().rev().find_map(|row| match &row.what {
        What::Question(said) => Some(said.by),
        _ => None,
    });
    asks && last == Some(AskedBy::TheirTasks)
}

#[test]
fn news_of_tasks_begins_a_turn_when_nothing_runs_or_waits() {
    let mut rules = Rules::default();
    let effects = rules.apply(tasks_have_news());
    assert!(goes_on(&rules, &effects), "{effects:?}");
    // Now it runs, and the news comes with what is asked next.
    assert_eq!(rules.apply(tasks_have_news()), []);

    // It waits for the store.
    let (mut rules, row) = while_saving(Outcome::answered("1"));
    assert_eq!(rules.apply(tasks_have_news()), []);
    let effects = saved(&mut rules, row);
    assert!(goes_on(&rules, &effects), "{effects:?}");

    // What the person sent meanwhile goes first, and takes the news along.
    let (mut rules, row) = while_saving(Outcome::answered("1"));
    assert_eq!(rules.apply(tasks_have_news()), []);
    submit(&mut rules, "two");
    let effects = saved(&mut rules, row);
    assert_eq!(asked(&effects).1, "two");
    assert!(!goes_on(&rules, &effects));
}

#[test]
fn news_of_tasks_waits_for_the_person_once_they_stopped_everything() {
    let mut rules = Rules::default();
    let effects = rules.apply(tasks_have_news());
    assert!(goes_on(&rules, &effects), "{effects:?}");
    let effects = rules.apply(Event::TasksStopped);
    assert!(
        matches!(effects[..], [Effect::CancelTurn { .. }]),
        "{effects:?}"
    );

    // It was on its way when they stopped everything.
    let (mut rules, row) = while_saving(Outcome::answered("1"));
    assert_eq!(rules.apply(tasks_have_news()), []);
    assert_eq!(rules.apply(Event::TasksStopped), []);
    let effects = saved(&mut rules, row);
    assert!(!goes_on(&rules, &effects), "{effects:?}");
    assert_eq!(rules.apply(tasks_have_news()), []);

    submit(&mut rules, "two");
    assert!(!rules.tasks_stopped);
}

#[test]
fn an_answered_question_is_asked_once_more() {
    let mut rules = after(Outcome::answered("1"));
    assert_eq!(rules.view().retry(), Some(Retry::AskAgain));

    let row = RowId::new();
    let effects = rules.apply(Event::Retried {
        row: row.clone(),
        at: at(20),
    });

    let (_, text, again) = asked(&effects);
    assert_eq!((text, again), ("one", false));
    assert_eq!(rules.view().rows[2].id, row);
}

#[test]
fn a_row_that_says_no_answer_is_on_record_makes_way_for_one() {
    let rows = [
        Row::new(What::Question(Question::new("one"))),
        Row::new(What::Answer(Arc::default())),
    ];
    let mut rules = Rules::new(rows.into());

    let effects = rules.apply(Event::Retried {
        row: RowId::new(),
        at: at(0),
    });

    assert!(asked(&effects).2);
    assert_eq!(rules.view().rows.len(), 1);
}

#[test]
fn a_failed_save_never_ends_the_chat_and_goes_first_with_the_next() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let first = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    assert_eq!(not_saved(&mut rules, first.clone()), []);
    let unsaved = rules.view().unsaved;
    assert_eq!(unsaved.rows.to_vec(), vec![first.clone()]);
    assert_eq!(unsaved.why.as_deref(), Some("the disk is full"));

    let (_, effects) = submit(&mut rules, "two");
    let (turn, ..) = asked(&effects);
    let effects = end(&mut rules, &turn, Outcome::answered("2"));

    assert_eq!(to_save(&effects), first);
    let second = to_save(&saved(&mut rules, first));
    assert_eq!(rules.view().unsaved.why, None);
    assert_eq!(saved(&mut rules, second), []);
    assert_eq!(rules.view().unsaved, Unsaved::default());
}

#[test]
fn what_waits_stays_while_another_model_takes_over() {
    let mut rules = Rules::default().unstored();
    rules.apply(Event::Paused);
    assert_eq!(submit(&mut rules, "one").1, []);
    let carried = rules.view().queue.carried();

    let mut next = Rules::default().unstored().queueing(carried);
    assert_eq!(submit(&mut next, "two").1, []);

    let effects = next.apply(Event::Resumed { at: at(5) });
    assert_eq!(asked(&effects).1, "one");
}

#[test]
fn what_was_meant_for_another_model_stays_until_it_is_sent() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    // The person picks a model while the answer is written.
    rules.apply(Event::Paused);
    submit(&mut rules, "two");
    submit(&mut rules, "three");
    rules.apply(Event::Held);
    assert_eq!(rules.apply(Event::Resumed { at: at(5) }), []);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("1")), []);
    assert!(rules.view().queue.is_held());

    // What is sent now goes, and lets nothing else go with it.
    let (turn, ..) = asked(&submit(&mut rules, "now").1);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("0")), []);

    // An errand waits with them, and one that is sent now begins.
    let errand = |rules: &mut Rules, text: &str| {
        let row = RowId::new();
        let sent = Event::ErrandSent {
            row: row.clone(),
            text: text.into(),
            alone: false,
            at: at(6),
        };
        (row, rules.apply(sent))
    };
    let (row, effects) = errand(&mut rules, "/receipt");
    assert!(matches!(&effects[..], [Effect::BeginErrand { .. }]));
    assert_eq!(rules.apply(Event::ErrandOver { row, at: at(7) }), []);

    let (turn, ..) = asked(&rules.apply(Event::NextSent { at: at(8) }));
    let effects = end(&mut rules, &turn, Outcome::answered("2"));
    assert_eq!(asked(&effects).1, "three");
}

#[test]
fn no_other_try_goes_to_a_model_that_is_being_replaced() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    end(&mut rules, &turn, Outcome::answered("1"));
    let again = || Event::Retried {
        row: RowId::new(),
        at: at(5),
    };
    rules.apply(Event::Paused);
    assert_eq!(rules.view().retry(), None);
    assert_eq!(rules.apply(again()), []);

    // Nothing waits, so nothing is held.
    rules.apply(Event::Held);
    assert!(!rules.view().queue.is_held());
    rules.apply(Event::Resumed { at: at(6) });
    assert!(rules.view().retry().is_some());
    assert_eq!(asked(&rules.apply(again())).1, "one");
}

#[test]
fn a_message_sent_after_a_failed_answer_goes_once_the_choice_is_made() {
    // The answer fails, and the person moves to another model and asks it.
    let failed = |rules: &mut Rules| {
        let (turn, ..) = asked(&submit(rules, "one").1);
        end(rules, &turn, Outcome::failed("no server"));
    };
    let mut rules = Rules::default().unstored();
    failed(&mut rules);
    rules.apply(Event::Choosing);
    assert_eq!(submit(&mut rules, "two").1, []);
    let holds = false;
    let effects = rules.apply(Event::Chosen { holds, at: at(5) });
    assert_eq!(asked(&effects).1, "two");

    // The same when there was nobody to ask.
    let mut rules = Rules::default().unstored();
    failed(&mut rules);
    let may = |may_ask| Event::MayAsk { may_ask, at: at(5) };
    rules.apply(may(false));
    assert_eq!(submit(&mut rules, "two").1, []);
    assert_eq!(asked(&rules.apply(may(true))).1, "two");
}

#[test]
fn what_is_sent_behind_a_refused_move_waits_with_what_is_held() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    rules.apply(Event::Choosing);
    submit(&mut rules, "two");
    let holds = true;
    assert_eq!(rules.apply(Event::Chosen { holds, at: at(5) }), []);
    // The person may not have seen yet that the chat stays where it is.
    assert_eq!(submit(&mut rules, "three").1, []);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("1")), []);
    assert_eq!(waiting(&rules), ["two", "three"]);

    let effects = rules.apply(Event::NextSent { at: at(6) });
    let (turn, said, _) = asked(&effects);
    assert_eq!(said, "two");
    let effects = end(&mut rules, &turn, Outcome::answered("2"));
    assert_eq!(asked(&effects).1, "three");
}

#[test]
fn another_try_waits_for_a_choice_and_not_for_one_that_is_refused() {
    let again = || Event::Retried {
        row: RowId::new(),
        at: at(5),
    };
    let chosen = |holds| Event::Chosen { holds, at: at(6) };
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    end(&mut rules, &turn, Outcome::failed("no server"));

    rules.apply(Event::Choosing);
    assert_eq!(rules.apply(again()), []);
    assert_eq!(rules.apply(chosen(true)), []);
    // It is gone, also for the next choice.
    rules.apply(Event::Choosing);
    assert_eq!(rules.apply(chosen(false)), []);

    // One that waits goes ahead of a message that was sent after it.
    rules.apply(Event::Choosing);
    assert_eq!(rules.apply(again()), []);
    assert_eq!(submit(&mut rules, "two").1, []);
    let effects = rules.apply(chosen(false));
    let (turn, said, _) = asked(&effects);
    assert_eq!(said, "one");
    let effects = end(&mut rules, &turn, Outcome::answered("1"));
    assert_eq!(asked(&effects).1, "two");
}

#[test]
fn nothing_goes_to_a_model_while_a_choice_waits() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    submit(&mut rules, "two");
    rules.apply(Event::Choosing);
    // Neither with the turn that runs nor after it, nor when the person asks
    // for it.
    assert_eq!(rules.hand_in(&turn), []);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("1")), []);
    assert_eq!(rules.apply(Event::NextSent { at: at(4) }), []);
    let row = RowId::new();
    assert_eq!(rules.apply(Event::Retried { row, at: at(4) }), []);
    assert_eq!(submit(&mut rules, "three").1, []);
    assert_eq!(waiting(&rules), ["two", "three"]);

    let chosen = |holds| Event::Chosen { holds, at: at(5) };
    let effects = rules.apply(chosen(false));
    let (turn, said, _) = asked(&effects);
    assert_eq!(said, "two");

    // The next choice is refused: what waits is the person's to send.
    rules.apply(Event::Choosing);
    assert_eq!(rules.apply(chosen(true)), []);
    assert_eq!(rules.hand_in(&turn), []);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("2")), []);
    assert!(rules.holds_what_waits());
    let effects = rules.apply(Event::NextSent { at: at(6) });
    let (turn, said, _) = asked(&effects);
    assert_eq!(said, "three");
    end(&mut rules, &turn, Outcome::answered("3"));

    // With nothing waiting there is nothing to hold.
    rules.apply(Event::Choosing);
    assert_eq!(rules.apply(chosen(true)), []);
    assert_eq!(asked(&submit(&mut rules, "four").1).1, "four");
}

#[test]
fn a_chat_is_cleared_only_at_rest() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let clear = || Event::ClearRequested;
    assert_eq!(rules.apply(clear()), [Effect::NotCleared]);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    assert_eq!(rules.apply(clear()), [Effect::NotCleared]);
    saved(&mut rules, row);

    assert_eq!(rules.apply(clear()), [Effect::Clear]);

    assert_eq!(rules.view(), View::default());
}

#[test]
fn closing_stops_the_turn_saves_it_and_waits_for_its_tools() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    submit(&mut rules, "two");

    let cancel = Effect::CancelTurn {
        turn: turn.clone(),
        by_the_person: false,
    };
    assert_eq!(
        rules.apply(Event::CloseRequested {
            turn_ends: Ending::Left
        }),
        [cancel]
    );
    let (row, effects) = submit(&mut rules, "three");
    let because = Refusal::Closing;
    assert_eq!(effects, [Effect::Refused { row, because }]);
    let ended = Event::TurnEnded {
        turn: turn.clone(),
        outcome: Outcome::stopped(),
        at: at(5),
    };
    let row = to_save(&rules.apply(ended));
    // What waits does not go any more. It is still there to be taken along.
    assert_eq!(saved(&mut rules, row), []);
    assert_eq!(waiting(&rules), ["two"]);

    let settled = Event::TurnSettled { turn };
    assert_eq!(rules.apply(settled.clone()), [Effect::Close]);
    assert_eq!(rules.apply(settled), []);
    assert!(rules.view().closing);
}

#[test]
fn a_turn_that_closing_stops_ends_as_what_it_was_closed_for() {
    for turn_ends in [Ending::Left, Ending::CutOff] {
        let mut rules = Rules::default();
        let (_, effects) = submit(&mut rules, "one");
        let (turn, ..) = asked(&effects);
        wrote(&mut rules, &turn, "Half an ans");
        rules.apply(Event::CloseRequested { turn_ends });
        // Whoever asks later does not change it.
        let turn_ends_otherwise = Ending::Stopped;
        rules.apply(Event::CloseRequested {
            turn_ends: turn_ends_otherwise,
        });
        end(&mut rules, &turn, Outcome::stopped());

        let What::Answer(answer) = &rules.view().rows[1].what.clone() else {
            panic!("an answer");
        };
        assert_eq!((&*answer.text, answer.ending), ("Half an ans", turn_ends));
    }
}

#[test]
fn closing_tries_once_more_to_save_and_closes_all_the_same() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    not_saved(&mut rules, row.clone());

    let effects = rules.apply(Event::CloseRequested {
        turn_ends: Ending::Left,
    });

    assert_eq!(to_save(&effects), row);
    assert_eq!(not_saved(&mut rules, row.clone()), [Effect::Close]);
    assert_eq!(*rules.view().unsaved.rows, [row]);
}

#[test]
fn a_chat_that_is_taken_up_ends_what_ran_and_then_goes_on() {
    let mut before = Rules::new(Arc::default());
    let (_, effects) = submit(&mut before, "one");
    let (turn, ..) = asked(&effects);
    wrote(&mut before, &turn, "Half an ans");
    submit(&mut before, "two");

    let mut rules = Rules::resumed(before.view());
    let running = rules.view().turn.expect("it is still shown");
    assert_eq!(running.step, Step::Stopping);
    assert_eq!(rules.apply(Event::Started), []);
    let row = to_save(&end(&mut rules, &turn, Outcome::stopped()));

    let What::Answer(answer) = &rules.view().rows[1].what.clone() else {
        panic!("an answer");
    };
    assert_eq!(&*answer.text, "Half an ans");
    assert_eq!(asked(&saved(&mut rules, row)).1, "two");
}

#[test]
fn a_chat_that_is_taken_up_saves_what_was_not_saved() {
    let mut before = Rules::new(Arc::default());
    let (_, effects) = submit(&mut before, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut before, &turn, Outcome::answered("First.")));

    let mut rules = Rules::resumed(before.view());
    assert_eq!(to_save(&rules.apply(Event::Started)), row);
    assert_eq!(saved(&mut rules, row), []);
    assert_eq!(rules.view().unsaved, Unsaved::default());
}

#[test]
fn a_chat_that_takes_too_long_to_close_closes_with_what_still_runs() {
    let mut rules = Rules::new(Arc::default());
    submit(&mut rules, "one");
    assert_eq!(rules.apply(Event::CloseOverdue), []);
    rules.apply(Event::CloseRequested {
        turn_ends: Ending::Left,
    });

    assert_eq!(rules.apply(Event::CloseOverdue), [Effect::Close]);
    assert_eq!(rules.apply(Event::CloseOverdue), []);
    assert!(rules.view().turn.is_some());
}

#[test]
fn a_chat_with_no_commands_asks_what_begins_with_the_mark() {
    let mut rules = Rules::new(Arc::default()).questions_only();
    let (_, effects) = submit(&mut rules, "!important");
    assert_eq!(asked(&effects).1, "!important");
}

#[test]
fn what_is_not_saved_is_still_to_be_saved_after_the_chat_is_cleared() {
    let mut rules = Rules::new(Arc::default());
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("First.")));
    not_saved(&mut rules, row.clone());

    assert_eq!(rules.apply(Event::ClearRequested), [Effect::Clear]);
    assert_eq!(rules.view().rows, Arc::default());
    assert_eq!(*rules.view().unsaved.rows, [row]);
}

#[test]
fn a_running_turn_takes_in_what_may_go_and_the_rest_goes_after_it() {
    let mut rules = Rules::new(Arc::default());
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    wrote(&mut rules, &turn, "Looking.");
    started(&mut rules, &turn, "one");
    returned(&mut rules, &turn, "one");
    let (tabs, _) = submit(&mut rules, "use tabs");
    submit(&mut rules, "!ls");
    submit(&mut rules, "and spaces?");

    // The command goes after the turn, and nothing overtakes it.
    let handed = rules.hand_in(&turn);
    assert_eq!(handed.len(), 1);
    assert_eq!(handed[0].id, tabs);
    assert_eq!(rules.hand_in(&TurnId::new()), []);
    rules.apply(Event::WentIn {
        turn: turn.clone(),
        rows: vec![tabs.clone()],
    });
    // The first call came before it. The second did not, although the model
    // wrote nothing in between.
    let added = Added::new(Question::new("use tabs"), "Looking.".len());
    let added = [added.after_calls(1).named(tabs)];
    started(&mut rules, &turn, "two");
    returned(&mut rules, &turn, "two");
    assert_eq!(*rules.view().turn.expect("it runs").added, added);

    wrote(&mut rules, &turn, " Tabs it is.");
    let row = to_save(&end(&mut rules, &turn, Outcome::answered(" Tabs it is.")));
    let What::Answer(answer) = &rules.view().rows[1].what.clone() else {
        panic!("an answer");
    };
    assert_eq!(*answer.added, added);
    assert_eq!(rules.view().queue.waiting().len(), 2);
    let next = saved(&mut rules, row);
    assert!(matches!(&next[..], [Effect::RunCommand { .. }]), "{next:?}");
}

fn call_asked(rules: &mut Rules, turn: &TurnId, ticket: u64, call: &str) {
    let round = CorrelationId::new();
    let call = ToolInvocation::new("bash", json!({}), call, round, turn.clone());
    let asked = AskedCall::new(ticket, call);
    assert_eq!(rules.apply(Event::CallAsked(asked)), []);
}

fn answers(rules: &mut Rules, ticket: u64, answer: Answers) -> Vec<Effect> {
    let words = None;
    rules.apply(Event::CallAnswered {
        ticket,
        answer,
        words,
    })
}

fn decided(rules: &mut Rules, turn: &TurnId, call: &str, by: DecidedBy) {
    let (turn, call) = (turn.clone(), call.to_string());
    let words = (by == DecidedBy::Declined).then(|| "not now".to_string());
    let decided = Event::CallDecided {
        turn,
        call,
        by,
        words,
    };
    assert_eq!(rules.apply(decided), []);
}

/// The question and the start of its call come from two places, so the turn
/// can end before the second is heard.
#[test]
fn a_call_that_the_person_was_asked_about_stays_when_its_turn_is_stopped() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    call_asked(&mut rules, &turn, 1, "first");
    started(&mut rules, &turn, "first");
    call_asked(&mut rules, &turn, 2, "second");
    decided(&mut rules, &turn, "second", DecidedBy::Declined);
    call_asked(&mut rules, &turn, 3, "third");
    // The same call, asked about once more.
    call_asked(&mut rules, &turn, 4, "third");
    end(&mut rules, &turn, Outcome::stopped());

    let answer = last_answer(&rules);
    let calls = answer.tools.iter();
    let calls: Vec<_> = calls.map(|tool| (&*tool.call, tool.consent)).collect();
    assert_eq!(
        calls,
        [
            ("first", Consent::Unanswered),
            ("second", Consent::Declined),
            ("third", Consent::Unanswered),
        ]
    );
}

#[test]
fn an_answer_keeps_what_the_person_was_asked_for_its_agents() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    let agents = TurnId::new();
    let asks = |rules: &mut Rules, ticket: u64, call: &str, begun_by: &TurnId| {
        let round = CorrelationId::new();
        let call = ToolInvocation::new("bash", json!({}), call, round, agents.clone());
        let mut asked = AskedCall::new(ticket, call);
        asked.agent = Some("scout".to_string());
        asked.begun_by = Some(begun_by.clone());
        assert_eq!(rules.apply(Event::CallAsked(asked)), []);
    };
    for (ticket, call) in ["yes", "no", "nobody", "open"].into_iter().enumerate() {
        asks(&mut rules, ticket as u64, call, &turn);
    }
    // One for a turn that is over is asked, and is no part of this one.
    asks(&mut rules, 9, "late", &TurnId::new());
    assert_eq!(rules.view().asked_calls.len(), 5);

    answers(&mut rules, 0, Answers::Yes);
    decided(&mut rules, &agents, "yes", DecidedBy::Person);
    answers(&mut rules, 1, Answers::No);
    decided(&mut rules, &agents, "no", DecidedBy::Declined);
    decided(&mut rules, &agents, "nobody", DecidedBy::Unanswered);
    // A call the rules let run was no question.
    decided(&mut rules, &agents, "other", DecidedBy::ReadOnly);

    let expected = [
        ("yes", Consent::Allowed, None),
        ("no", Consent::Declined, Some("not now".to_string())),
        ("nobody", Consent::Unanswered, None),
        ("open", Consent::Unanswered, None),
    ];
    let read = |calls: &[AgentCall]| {
        let calls = calls.iter().map(|asked| {
            assert_eq!((asked.agent.as_str(), &asked.turn), ("scout", &agents));
            let words = match asked.tool.refused.clone() {
                Some(Refused::Declined { words }) => words,
                _ => None,
            };
            (asked.tool.call.clone(), asked.tool.consent, words)
        });
        calls.collect::<Vec<_>>()
    };
    let expected = expected.map(|(call, consent, words)| (call.to_string(), consent, words));
    assert_eq!(
        read(&rules.view().turn.expect("it runs").for_agents),
        expected
    );
    end(&mut rules, &turn, Outcome::stopped());
    assert_eq!(read(&last_answer(&rules).for_agents), expected);
    assert!(last_answer(&rules).tools.is_empty());
}

#[test]
fn an_answer_says_who_let_each_of_its_calls_run() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    for (at, call) in ["a", "b", "c", "d"].into_iter().enumerate() {
        started(&mut rules, &turn, call);
        // Nobody is asked about the last one.
        if call != "d" {
            call_asked(&mut rules, &turn, at as u64, call);
        }
    }
    assert_eq!(rules.view().asked_calls.len(), 3);

    let took = |ticket, answer| Effect::AnswerCall {
        ticket,
        answer,
        words: None,
    };
    let always = answers(&mut rules, 0, Answers::Always);
    assert_eq!(always, [took(0, Answers::Always)]);
    // The desk calls that a yes.
    decided(&mut rules, &turn, "a", DecidedBy::Person);
    let no = answers(&mut rules, 1, Answers::No);
    assert_eq!(no, [took(1, Answers::No)]);
    let late = answers(&mut rules, 1, Answers::Yes);
    assert_eq!(late, [Effect::NotOpen]);
    // Of "c" nothing is heard any more.
    assert_eq!(rules.apply(Event::CallLetGo { ticket: 2 }), []);
    assert!(rules.view().asked_calls.is_empty());
    decided(&mut rules, &turn, "d", DecidedBy::PersonAlways);
    end(&mut rules, &turn, Outcome::answered("done"));

    let consents: Vec<_> = last_answer(&rules)
        .tools
        .iter()
        .map(|tool| tool.consent)
        .collect();
    let expected = [
        Consent::AlwaysAllowed,
        Consent::Declined,
        Consent::Unanswered,
        Consent::AlwaysAllowed,
    ];
    assert_eq!(consents, expected);
}

#[test]
fn who_let_a_call_run_may_be_heard_before_it_starts_or_after_it_ends() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    decided(&mut rules, &turn, "a", DecidedBy::PersonAlways);
    call_asked(&mut rules, &turn, 1, "b");
    answers(&mut rules, 1, Answers::No);
    for call in ["a", "b", "c"] {
        started(&mut rules, &turn, call);
    }
    // Or after it is over. The engine gives every call a name of its own.
    started(&mut rules, &turn, "d");
    returned(&mut rules, &turn, "d");
    decided(&mut rules, &turn, "d", DecidedBy::Person);
    let live = rules.view().turn.expect("it runs");
    let consents: Vec<_> = live.tools.iter().map(|tool| tool.consent).collect();
    let expected = [
        Consent::AlwaysAllowed,
        Consent::Declined,
        Consent::NotAsked,
        Consent::Allowed,
    ];
    assert_eq!(consents, expected);
}

#[test]
fn a_turn_that_is_being_stopped_asks_nothing() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    call_asked(&mut rules, &turn, 1, "a");
    let row = rules.view().turn.expect("it runs").row;
    rules.apply(Event::StopRequested { row });
    assert!(rules.view().asked_calls.is_empty());
    call_asked(&mut rules, &turn, 2, "b");
    assert!(rules.view().asked_calls.is_empty());
    let late = answers(&mut rules, 2, Answers::Yes);
    assert_eq!(late, [Effect::NotOpen]);
}

#[test]
fn going_back_waits_for_the_save_and_for_the_tools_and_takes_nothing_meanwhile() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let busy = rules.apply(Event::GoBackRequested);
    assert_eq!(busy, [Effect::NotBack(NotBack::Busy)]);
    assert!(!rules.view().going_back);

    let effects = rules.apply(Event::TurnEnded {
        turn: turn.clone(),
        outcome: Outcome::answered("First."),
        at: at(9),
    });
    let row = to_save(&effects);
    assert_eq!(rules.apply(Event::GoBackRequested), []);
    assert!(rules.view().going_back && rules.view().retry().is_none());
    let again = rules.apply(Event::GoBackRequested);
    assert_eq!(again, [Effect::NotBack(NotBack::GoingBack)]);
    let (said, refused) = submit(&mut rules, "two");
    let because = Refusal::GoingBack;
    assert_eq!(refused, [Effect::Refused { row: said, because }]);
    assert_eq!(saved(&mut rules, row), []);
    // A tool of the turn still lets go.
    let settled = rules.apply(Event::TurnSettled { turn });
    assert_eq!(settled, [Effect::GoBack]);
    assert_eq!(rules.apply(Event::ClearRequested), [Effect::NotCleared]);

    let row = RowId::new();
    let effects = rules.apply(Event::WentBack {
        noted: Some((row.clone(), Arc::from("Files changed."))),
        goes_on_elsewhere: false,
        at: at(11),
    });
    assert_eq!(to_save(&effects), row);
    let view = rules.view();
    assert!(!view.going_back);
    assert_eq!(view.rows[2].what, What::Noted(Arc::from("Files changed.")));
}

#[test]
fn nothing_goes_back_when_something_cannot_be_saved() {
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("First.")));
    assert_eq!(not_saved(&mut rules, row.clone()), []);

    // It gets one more try.
    let effects = rules.apply(Event::GoBackRequested);
    assert_eq!(to_save(&effects), row);
    let why = Arc::from("the disk is full");
    let not = [Effect::NotBack(NotBack::NotSaved { why })];
    assert_eq!(not_saved(&mut rules, row), not);
    assert!(!rules.view().going_back);
    let (_, effects) = submit(&mut rules, "two");
    asked(&effects);
}

#[test]
fn a_chat_that_waits_with_a_message_or_closes_does_not_go_back() {
    let mut rules = Rules::default();
    rules.apply(Event::Paused);
    submit(&mut rules, "one");
    let waits = rules.apply(Event::GoBackRequested);
    assert_eq!(waits, [Effect::NotBack(NotBack::Waiting)]);

    // Closing takes back one that has not begun, and waits for one that has.
    let mut rules = Rules::default();
    let (_, effects) = submit(&mut rules, "one");
    let (turn, ..) = asked(&effects);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("First.")));
    rules.apply(Event::GoBackRequested);
    let closing = rules.apply(Event::CloseRequested {
        turn_ends: Ending::Left,
    });
    assert_eq!(closing, [Effect::NotBack(NotBack::Closing)]);
    assert_eq!(saved(&mut rules, row), [Effect::Close]);

    let mut rules = Rules::default();
    assert_eq!(rules.apply(Event::GoBackRequested), [Effect::GoBack]);
    assert_eq!(
        rules.apply(Event::CloseRequested {
            turn_ends: Ending::Left
        }),
        []
    );
    let over = |goes_on_elsewhere| Event::WentBack {
        noted: None,
        goes_on_elsewhere,
        at: at(11),
    };
    assert_eq!(rules.apply(over(false)), [Effect::Close]);

    // One that goes on elsewhere closes this one.
    let mut rules = Rules::default();
    rules.apply(Event::GoBackRequested);
    assert_eq!(rules.apply(over(true)), [Effect::Close]);
}

#[test]
fn whoever_carries_on_goes_back_too() {
    let mut rules = Rules::default();
    rules.apply(Event::GoBackRequested);
    let mut next = Rules::resumed(rules.view());
    assert_eq!(next.apply(Event::Started), [Effect::GoBack]);
}

fn close_when_done(rules: &mut Rules) -> Vec<Effect> {
    rules.apply(Event::CloseWhenDone)
}

/// What keeps a chat open that was told to close when it is done.
fn still_open(rules: &Rules) -> Option<StillOpen> {
    let view = rules.view();
    assert!(!view.closing);
    view.still_open
}

#[test]
fn a_chat_with_nothing_to_do_closes_when_it_is_told_to_when_done() {
    for mut rules in [Rules::default(), after(Outcome::answered("1"))] {
        assert_eq!(rules.view().still_open, None);
        assert_eq!(close_when_done(&mut rules), [Effect::Close]);
        let view = rules.view();
        assert!(view.closing && view.still_open.is_none());
        assert_eq!(close_when_done(&mut rules), []);
    }
}

#[test]
fn a_chat_that_closes_when_done_stops_nothing_and_sends_what_waits() {
    let mut rules = Rules::default();
    let (one, ..) = asked(&submit(&mut rules, "one").1);
    submit(&mut rules, "two");

    assert_eq!(close_when_done(&mut rules), []);
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    // It takes what it took before.
    assert_eq!(submit(&mut rules, "three").1, []);

    let row = to_save(&end(&mut rules, &one, Outcome::answered("1")));
    let next = saved(&mut rules, row);
    let (two, text, _) = asked(&next);
    assert_eq!(text, "two");
    let row = to_save(&end(&mut rules, &two, Outcome::answered("2")));
    let next = saved(&mut rules, row);
    let (three, text, _) = asked(&next);
    assert_eq!(text, "three");

    let ended = Event::TurnEnded {
        turn: three.clone(),
        outcome: Outcome::answered("3"),
        at: at(9),
    };
    let row = to_save(&rules.apply(ended));
    assert_eq!(saved(&mut rules, row), []);
    // One of its tools still lets go.
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    let settled = Event::TurnSettled { turn: three };
    assert_eq!(rules.apply(settled), [Effect::Close]);
}

#[test]
fn a_chat_stays_open_when_it_is_told_so_before_it_closes_and_not_after() {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    close_when_done(&mut rules);
    assert_eq!(rules.apply(Event::StayOpen), []);
    assert_eq!(still_open(&rules), None);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    assert_eq!(saved(&mut rules, row), []);
    assert!(!rules.is_closing());

    assert_eq!(close_when_done(&mut rules), [Effect::Close]);
    assert_eq!(rules.apply(Event::StayOpen), []);
    assert!(rules.is_closing());
}

#[test]
fn a_message_that_crosses_with_the_close_goes_or_is_refused() {
    let mut rules = after(Outcome::answered("1"));
    let (turn, ..) = asked(&submit(&mut rules, "in time").1);
    assert_eq!(close_when_done(&mut rules), []);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("2")));
    assert_eq!(saved(&mut rules, row), [Effect::Close]);

    let (row, effects) = submit(&mut rules, "too late");
    let because = Refusal::Closing;
    assert_eq!(effects, [Effect::Refused { row, because }]);
}

#[test]
fn a_chat_does_not_close_over_what_the_store_refused() {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    close_when_done(&mut rules);
    let row = to_save(&end(&mut rules, &turn, Outcome::answered("1")));
    assert_eq!(not_saved(&mut rules, row.clone()), []);
    assert_eq!(still_open(&rules), Some(StillOpen::NotSaved));

    // Each time it is told, it tries once more.
    assert_eq!(to_save(&close_when_done(&mut rules)), row);
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    assert_eq!(not_saved(&mut rules, row.clone()), []);
    assert_eq!(still_open(&rules), Some(StillOpen::NotSaved));
    assert_eq!(to_save(&close_when_done(&mut rules)), row);
    assert_eq!(saved(&mut rules, row), [Effect::Close]);
}

#[test]
fn a_chat_with_no_store_closes_when_done_only_while_nothing_was_said() {
    let mut empty = Rules::default().unstored();
    assert_eq!(close_when_done(&mut empty), [Effect::Close]);

    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    close_when_done(&mut rules);
    assert_eq!(end(&mut rules, &turn, Outcome::answered("1")), []);
    assert_eq!(still_open(&rules), Some(StillOpen::NotSaved));
}

#[test]
fn a_chat_that_closes_when_done_waits_for_the_person() {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    submit(&mut rules, "two");
    close_when_done(&mut rules);
    call_asked(&mut rules, &turn, 1, "call");
    assert_eq!(still_open(&rules), Some(StillOpen::Asks));
    answers(&mut rules, 1, Answers::Yes);
    assert_eq!(still_open(&rules), Some(StillOpen::Works));

    // What waits does not go after an answer that failed.
    let failed = Outcome::failed("no server");
    let row = to_save(&end(&mut rules, &turn, failed));
    assert_eq!(saved(&mut rules, row), []);
    assert_eq!(still_open(&rules), Some(StillOpen::Waits));
    let two = rules.view().queue.waiting()[0].id.clone();
    assert_eq!(
        rules.apply(Event::TakenBack { row: two }),
        [Effect::Close],
        "nothing waits any more"
    );
}

#[test]
fn what_the_rules_can_not_see_keeps_a_chat_open_too() {
    let mut rules = Rules::default();
    let outside = |held_open, choices| Outside { held_open, choices };
    // It is known before the event is judged.
    rules.outside_is(outside(true, Kept::Soon));
    assert_eq!(close_when_done(&mut rules), []);
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    for (choices, why) in [
        (Kept::Refused, StillOpen::NotSaved),
        (Kept::Yes, StillOpen::HeldOpen),
    ] {
        assert_eq!(rules.apply(Event::Outside(outside(true, choices))), []);
        assert_eq!(still_open(&rules), Some(why));
    }
    let nothing = Event::Outside(outside(false, Kept::Yes));
    assert_eq!(rules.apply(nothing), [Effect::Close]);
}

#[test]
fn a_chat_that_closes_when_done_still_does_after_it_is_taken_up() {
    let mut before = Rules::default();
    let (turn, ..) = asked(&submit(&mut before, "one").1);
    close_when_done(&mut before);

    let mut rules = Rules::resumed(before.view());
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    let row = to_save(&end(&mut rules, &turn, Outcome::stopped()));
    assert_eq!(rules.apply(Event::Started), []);
    assert_eq!(saved(&mut rules, row), [Effect::Close]);

    // With nothing left to do, it closes once it has started.
    let mut held = Rules::default();
    held.outside_is(Outside {
        held_open: true,
        ..Outside::default()
    });
    close_when_done(&mut held);
    let mut rules = Rules::resumed(held.view());
    let none = Event::Outside(Outside::default());
    assert_eq!(rules.apply(none), []);
    assert_eq!(still_open(&rules), Some(StillOpen::Works));
    assert_eq!(rules.apply(Event::Started), [Effect::Close]);
}

#[test]
fn a_turn_shows_that_its_request_or_its_agents_wait_for_room() {
    let mut rules = Rules::default();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    let agent = TurnId::new();
    let waits = |rules: &mut Rules, turn: &TurnId, by: &TurnId| {
        let (turn, by) = (turn.clone(), by.clone());
        assert_eq!(rules.apply(Event::WaitsForRoom { turn, by }), []);
    };
    let over = |rules: &mut Rules, by: &TurnId| {
        assert_eq!(rules.apply(Event::WaitForRoomOver { by: by.clone() }), []);
    };
    let shown = |rules: &Rules| {
        let turn = rules.view().turn.expect("runs");
        (turn.step, turn.agents_waiting_for_room)
    };

    // What waits for the turn of another chat is not this one's.
    waits(&mut rules, &TurnId::new(), &agent);
    assert_eq!(shown(&rules), (Step::Sending, 0));

    waits(&mut rules, &turn, &turn);
    assert_eq!(shown(&rules), (Step::WaitingForRoom, 0));
    over(&mut rules, &turn);
    assert_eq!(shown(&rules), (Step::Sending, 0));

    waits(&mut rules, &turn, &agent);
    assert_eq!(shown(&rules), (Step::Sending, 1));
    waits(&mut rules, &turn, &turn);
    assert_eq!(shown(&rules), (Step::WaitingForRoom, 1));
    assert!(rules.waits_for_room(&agent) && rules.waits_for_room(&turn));

    let row = rules.view().turn.expect("runs").row;
    let _ = rules.apply(Event::StopRequested { row });
    assert_eq!(shown(&rules).0, Step::Stopping, "it is being stopped now");
    over(&mut rules, &agent);
    assert_eq!(shown(&rules).1, 0);
}

#[test]
fn nothing_goes_on_beside_an_errand_that_is_alone() {
    let mut rules = Rules::default().unstored();
    let (turn, ..) = asked(&submit(&mut rules, "one").1);
    let row = RowId::new();
    let sent = Event::ErrandSent {
        row: row.clone(),
        text: "check".into(),
        alone: true,
        at: at(1),
    };
    assert_eq!(rules.apply(sent), [], "it waits for the turn");
    let effects = end(&mut rules, &turn, Outcome::answered("1"));
    assert!(matches!(&effects[..], [Effect::BeginErrand { row: begun, .. }] if *begun == row));
    assert!(rules.view().errand.is_some_and(|errand| errand.alone));

    // Another turn would work with the same files.
    assert_eq!(rules.view().retry(), None);
    let again = Event::Retried {
        row: RowId::new(),
        at: at(2),
    };
    assert_eq!(rules.apply(again), []);
    assert_eq!(rules.apply(Event::ClearRequested), [Effect::NotCleared]);
    assert_eq!(submit(&mut rules, "two").1, []);

    let stop = || Event::StopRequested { row: row.clone() };
    let stopped = Effect::StopErrand { row: row.clone() };
    assert_eq!(rules.apply(stop()), [stopped]);
    assert_eq!(rules.apply(stop()), [], "it is told once");
    assert!(rules.view().errand.is_some_and(|errand| errand.stopping));

    let over = rules.apply(Event::ErrandOver { row, at: at(3) });
    assert_eq!(asked(&over).1, "two");
}
