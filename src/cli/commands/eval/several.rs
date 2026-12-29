//! `eval` with more than one `--model`: what runs, what a person sees
//! meanwhile, and the table at the end.
//!
//! Which model waits for which, and which two are shown to differ, is
//! [`crate::eval::Lineup`]'s. Here are the words.

use std::fmt::Write as _;
use std::path::Path;

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use tokio::sync::mpsc;

use super::progress::{end_the_line, line, of_a_cap, seconds, unanswered, waits};
use super::report::{
    between, compared_others, counted, first_reason_in, for_the_bar, has_no_counts, not_judged,
    not_judged_of, of_the_bar, over_cases, passed, plainly, stood_in, WhyNotJudged,
    NOTHING_COMPARED,
};
use super::{
    has_a_bar, in_copies, in_words, not_copied, not_prepared, or_not_written, say_copies_left,
    say_what_is_there, EvalArgs,
};
use crate::accounting::pricing::Usd;
use crate::accounting::BudgetEvent;
use crate::cli::chat_ui::text::width;
use crate::cli::commands::job::{self, Described};
use crate::cli::error::CliError;
use crate::cli::output::{fitted, room_on, OutputMode, OutputWriter};
use crate::cli::stopping;
use crate::error::ActonAIError;
use crate::eval::TrialOutcome::Wrong;
use crate::eval::{
    percent, Candidate, CandidateOver, CandidateStarted, CaseResult, EvalSetup, EvaluationWaits,
    Lineup, LineupError, LineupErrorKind, LineupNotice, LineupOver, LineupResults, LineupSetup,
    LineupStarted, NotFinished, Pair, StartLineup, StopLineup, TrialFinished, TrialUnanswered,
    Verdict, WhyInTurn, WhyNotFinished,
};
use crate::types::EvalId;

/// How many pairs without a difference are named one by one.
const NAMED_PAIRS: usize = 3;

/// Runs `setup` for each of `candidates`.
pub(super) async fn execute(
    args: &EvalArgs,
    output: &OutputWriter,
    described: Described,
    setup: EvalSetup,
    candidates: Vec<Candidate>,
    ended: &CancellationToken,
) -> Result<(), CliError> {
    let mut lineup = LineupSetup::new(setup);
    for candidate in candidates {
        lineup = lineup.candidate(candidate);
    }
    let preparing = Lineup::prepare(described.setup, lineup);
    let lineup = stopping::unless(ended, preparing)
        .await
        .ok_or_else(ActonAIError::turn_cancelled)?
        .map_err(|error| did_not_start(error, described.no_provider))?;
    let facts = lineup.candidates();
    if let Some(first) = facts.first() {
        job::has_started(&first.job);
    }
    if !output.is_quiet() {
        for notice in lineup.notices() {
            if let Some(said) = noticed(notice, &args.name) {
                let _ = output.status(&said);
            }
        }
    }

    let lines = (!output.is_quiet()).then(|| OutputWriter::new(output.mode()));
    let ran = until_over(&lineup, lines, ended).await;
    let used = lineup.shutdown(job::LONGEST_COUNT).await;
    say_copies_left(used.copies_left.as_deref(), output);
    let Ran { over, candidates } = ran?;
    let results = &over.results;
    let has_a_bar = has_a_bar(args);
    match output.mode() {
        OutputMode::Json => output.write_json(results)?,
        OutputMode::Plain => {
            let room = room_on(&std::io::stdout());
            output.write_line(render(&over, &candidates, room, has_a_bar).trim_end())?;
        }
    }
    for candidate in &candidates {
        say_what_is_there(&candidate.over, output);
    }

    // The results are out. Whatever failed after this point fails the
    // command without taking them back.
    let failed = fails(results, &candidates, has_a_bar);
    let of_each = candidates.iter().filter_map(|it| {
        let why = it.over.not_written.as_ref()?;
        Some(format!("'{}': {why}", it.name))
    });
    let not_written = over.not_written.iter().cloned().chain(of_each);
    let failure = or_not_written(failed, not_written, output)
        .or_else(|| used.usage.stopped.err().map(CliError::from));
    failure.map_or(Ok(()), |failure| Err(CliError::after_answer(failure)))
}

/// What fails the command: with a bar any model that missed it, and with or
/// without one any that has no result. Without a bar the command is a
/// question and not a gate.
///
/// Every model that did not pass is named, so that none reads as passed
/// because another one missed the bar.
fn fails(results: &LineupResults, ran: &[CandidateOver], has_a_bar: bool) -> Option<CliError> {
    let has_no_result = |name: &str| results.not_finished.iter().any(|it| it.name == name);
    let mut missed: Vec<(&str, String)> = Vec::new();
    let mut undecided = Vec::new();
    for CandidateOver { name, over, .. } in ran.iter().filter(|_| has_a_bar) {
        let Verdict {
            passed,
            undecided: is_open,
            reasons,
            ..
        } = &over.results.verdict;
        // What says nothing of the answers stands last in an open verdict.
        let why = if *is_open {
            reasons.last()
        } else {
            reasons.first()
        };
        let why = why.map(|it| of_the_bar(it, &over.results));
        let why = why.unwrap_or_default();
        if *is_open && !has_no_result(name) {
            undecided.push(format!("'{name}' is undecided: {why}"));
        } else if !passed && !is_open {
            missed.push((name, format!("'{name}': {why}")));
        }
    }
    // One that a cap ended can have missed the bar all the same.
    let has_missed = |name: &str| missed.iter().any(|(it, _)| *it == name);
    let open = results.not_finished.iter();
    let open = open.filter(|it| !has_missed(&it.name));
    let open = open.map(|it| format!("'{}' has no result: {}", it.name, how_it_ended(it)));
    let open: Vec<String> = open.chain(undecided).collect();
    if !missed.is_empty() {
        let missed = missed.into_iter().map(|(_, said)| said);
        return Some(CliError::eval_failed(missed.chain(open).collect()));
    }
    (!open.is_empty()).then(|| CliError::eval_undecided(open))
}

/// What to tell a person whose models did not start.
fn did_not_start(error: LineupError, no_provider: Option<CliError>) -> CliError {
    let left = error.copies_left.clone();
    let said = match error.kind {
        LineupErrorKind::Setup(why) => not_prepared(*why, no_provider),
        LineupErrorKind::Candidate { name, why } => {
            let why = not_prepared(*why, no_provider);
            // One with an exit code of its own names the provider already.
            let usual = CliError::request("").exit_code();
            if why.exit_code() == usual {
                CliError::request(format!("the model '{name}' can't run: {why}"))
            } else {
                why
            }
        }
        kind => CliError::request(kind.to_string()),
    };
    match left {
        None => said,
        Some(folder) => CliError::request(format!(
            "{said}. The copies of the files could not be removed: '{}'",
            folder.display()
        )),
    }
}

/// What came of it: the whole, and each model that began.
struct Ran {
    over: LineupOver,
    candidates: Vec<CandidateOver>,
}

/// Listens for the command.
#[acton_actor]
struct Progress {
    lines: Option<OutputWriter>,
    /// The models by their evaluations, which the trials name.
    names: Vec<(EvalId, String)>,
    candidates: Vec<CandidateOver>,
    over: Option<mpsc::UnboundedSender<Ran>>,
}

impl Progress {
    fn say(&self, line: &str) {
        if let Some(lines) = &self.lines {
            let _ = lines.status(line);
        }
    }
}

/// Runs the line-up to its end and prints a line for each trial. A person
/// who ends it gets what there is.
async fn until_over(
    lineup: &Lineup,
    lines: Option<OutputWriter>,
    ended: &CancellationToken,
) -> Result<Ran, CliError> {
    let unfinished = |why: &dyn std::fmt::Display| {
        CliError::request(format!("the evaluation did not finish: {why}"))
    };
    let (over, mut is_over) = mpsc::unbounded_channel();
    let mut runtime = lineup.runtime();
    let mut progress = runtime.new_actor_with_name::<Progress>("eval_progress".to_string());
    progress.model.lines = lines;
    progress.model.over = Some(over);
    progress.mutate_on_sync::<CandidateStarted>(|actor, ctx| {
        let CandidateStarted {
            name,
            evaluation,
            trials,
            ..
        } = ctx.message();
        let model = &mut actor.model;
        model.names.push((evaluation.clone(), name.clone()));
        model.say(&format!("{name}: {} to run", counted(*trials, "trial")));
    });
    progress.act_on_sync::<TrialFinished>(|actor, ctx| {
        let finished = ctx.message();
        let mut names = actor.model.names.iter();
        if let Some((_, name)) = names.find(|(id, _)| *id == finished.id) {
            actor.model.say(&format!("{name} {}", line(finished)));
        }
    });
    progress.act_on_sync::<TrialUnanswered>(|actor, ctx| {
        let told = ctx.message();
        let mut names = actor.model.names.iter();
        if let Some((_, name)) = names.find(|(id, _)| *id == told.id) {
            actor.model.say(&format!("{name} {}", unanswered(told)));
        }
    });
    progress.act_on_sync::<EvaluationWaits>(|actor, ctx| {
        let told = ctx.message();
        let mut names = actor.model.names.iter();
        if let Some((_, name)) = names.find(|(id, _)| *id == told.id) {
            // A model is often called what its provider is.
            let named = if *name == told.provider {
                String::new()
            } else {
                format!("{name}: ")
            };
            actor.model.say(&format!("{named}{}", waits(told)));
        }
    });
    progress.act_on_sync::<BudgetEvent>(|actor, ctx| {
        if let Some(said) = of_a_cap(ctx.message()) {
            actor.model.say(&said);
        }
    });
    progress.mutate_on_sync::<CandidateOver>(|actor, ctx| {
        actor.model.candidates.push(ctx.message().clone());
    });
    progress.mutate_on_sync::<LineupOver>(|actor, ctx| {
        let candidates = std::mem::take(&mut actor.model.candidates);
        if let Some(told) = actor.model.over.take() {
            let over = ctx.message().clone();
            let _ = told.send(Ran { over, candidates });
        }
    });
    progress.handle().subscribe::<BudgetEvent>().await;
    let progress = progress.start().await;

    let LineupStarted { result, .. } = lineup
        .handle()
        .ask(StartLineup::new(&progress))
        .await
        .map_err(|error| unfinished(&error))?;
    result.map_err(|error| unfinished(&error))?;
    let over = tokio::select! {
        over = is_over.recv() => over,
        () = ended.cancelled() => {
            end_the_line();
            lineup.handle().send(StopLineup).await;
            is_over.recv().await
        }
    };
    let mut ran = over.ok_or_else(|| unfinished(&"its jobs stopped"))?;
    // In the order they were asked for, not the one they ended in.
    let order = lineup.candidates();
    let place = |name: &str| order.iter().position(|it| it.name == name);
    ran.candidates.sort_by_key(|it| place(&it.name));
    Ok(ran)
}

/// What to say of the models before the trials. `None` for a notice this
/// version has no words for.
fn noticed(notice: &LineupNotice, job: &str) -> Option<String> {
    Some(match notice {
        LineupNotice::Cases(notice) => return in_words(notice, job),
        LineupNotice::TooFewCases { cases, needed } => too_few(*cases, *needed),
        LineupNotice::InTurn { candidates, why } => {
            let why: Vec<String> = why.iter().filter_map(shared).collect();
            let because = if why.is_empty() {
                String::new()
            } else {
                format!(", because they {}", listed(&why))
            };
            format!("{} run one after another{because}", quoted(candidates))
        }
        LineupNotice::OneTrialAtATime { candidates } => {
            let (runs, their) = match candidates.as_slice() {
                [_] => ("runs", "its model is"),
                _ => ("run", "their models are"),
            };
            format!(
                "{} {runs} one trial at a time whatever --concurrency says, because {their} on a \
                 machine of yours, where trials would wait for each other",
                quoted(candidates)
            )
        }
        LineupNotice::WorkInCopies { each, shared } => in_copies(*each, *shared),
        LineupNotice::NotCopied { servers, folders } => format!(
            "{} can't be copied, so one trial can find there what another did",
            not_copied(servers, folders)
        ),
        LineupNotice::LeftOver { folder } => format!(
            "'{}' holds results of an earlier run that was ended while they were put in place. \
             This run does not use them",
            folder.display()
        ),
    })
}

/// What models share that makes them wait, to go after "they".
fn shared(why: &WhyInTurn) -> Option<String> {
    Some(match why {
        WhyInTurn::ThisMachine => "are on this machine".to_string(),
        WhyInTurn::OneHost { host } => format!("are on the machine {host}"),
        WhyInTurn::OneProvider { name } => {
            format!("are asked through the provider '{name}', which has one limit on requests")
        }
        WhyInTurn::OneCap { setting } => {
            format!("spend under one cap, {}", setting.join("."))
        }
    })
}

fn too_few(cases: usize, needed: usize) -> String {
    format!(
        "{} can't show a difference here, whatever the answers are. It takes at least {needed}",
        counted(cases, "case")
    )
}

/// `'a'`, `'a' and 'b'`, or `'a', 'b' and 'c'`.
pub(super) fn quoted(names: &[impl AsRef<str>]) -> String {
    let quoted: Vec<String> = names
        .iter()
        .map(|it| format!("'{}'", it.as_ref()))
        .collect();
    listed(&quoted)
}

pub(super) fn listed(parts: &[String]) -> String {
    match parts {
        [] => String::new(),
        [only] => only.clone(),
        [before @ .., last] => format!("{} and {last}", before.join(", ")),
    }
}

/// The table, and what it shows, in lines of at most `room` columns.
fn render(
    over: &LineupOver,
    ran: &[CandidateOver],
    room: Option<usize>,
    has_a_bar: bool,
) -> String {
    let results = &over.results;
    let mut text = format!(
        "{} over {}: {}, {} each\n",
        results.job,
        results.dataset.path,
        counted(results.dataset.cases, "case"),
        counted(results.trials_per_case, "trial")
    );
    if !results.finished.is_empty() {
        table(&mut text, results, room, has_a_bar);
        shown(&mut text, results);
    }
    without_a_result(&mut text, results);
    failed_cases(&mut text, over, ran);
    against_the_baseline(&mut text, results, ran);
    if let Some(file) = &over.file {
        let _ = writeln!(text, "\nresults: {}", file.display());
        if let Some(earlier) = &over.earlier_file {
            let earlier = earlier.display();
            let _ = writeln!(
                text,
                "'{earlier}' is of an earlier run and was left as it was, with its results."
            );
        }
    }
    fitted(&text, room, 0)
}

/// The models that are not compared: those that were ended early, and apart
/// from them those of which nothing could be judged.
fn without_a_result(text: &mut String, results: &LineupResults) {
    let (not_judged, ended): (Vec<_>, Vec<_>) = results
        .not_finished
        .iter()
        .partition(|it| matches!(it.why, WhyNotFinished::NothingJudged { .. }));
    for (heading, candidates) in [
        ("Not finished, and not compared:", ended),
        ("Not judged, and not compared:", not_judged),
    ] {
        if candidates.is_empty() {
            continue;
        }
        let _ = writeln!(text, "\n{heading}");
        for candidate in candidates {
            let _ = write!(text, "  {}  {}", candidate.name, how_it_ended(candidate));
            if let WhyNotFinished::NothingJudged { why } = &candidate.why {
                let provider = candidate.provider["name"].as_str().unwrap_or_default();
                let _ = write!(text, ": {}", plainly(why, provider));
            }
            text.push('\n');
        }
    }
}

/// What stands between two columns.
const GAP: usize = 2;

fn table(text: &mut String, results: &LineupResults, room: Option<usize>, has_a_bar: bool) {
    let rows: Vec<[String; 4]> = results
        .finished
        .iter()
        .map(|candidate| {
            let summary = &candidate.summary;
            let rate = summary.rate_of_judged();
            let time = summary.time_of_judged();
            let mut passed = rate.map_or_else(|| "not judged".to_string(), percent);
            if let Some(interval) = between(summary) {
                let _ = write!(passed, " ({interval})");
            }
            let cost = match (summary.cost_usd, summary.at_least_usd) {
                (Some(cost), _) => Usd::from_dollars(cost).to_string(),
                (None, Some(least)) => format!("at least {}", Usd::from_dollars(least)),
                (None, None) if summary.unreported > 0 && has_no_counts(summary) => {
                    "not known".to_string()
                }
                (None, None) => "no price".to_string(),
            };
            [
                candidate.name.clone(),
                passed,
                cost,
                time.map_or_else(String::new, |time| seconds(time.p50)),
            ]
        })
        .collect();
    let head = ["", "passed", "cost", "per trial"].map(ToString::to_string);
    let widest = |column: usize| {
        let cells = rows.iter().chain([&head]).map(|row| width(&row[column]));
        cells.max().unwrap_or(0)
    };
    let widths = [widest(0), widest(1), widest(2), widest(3)];
    let whole = widths.iter().sum::<usize>() + 3 * GAP;
    // Where a name leaves no room for its figures, they go under it.
    let under = room.is_some_and(|room| whole > room);
    text.push('\n');
    for [name, passed, cost, time] in [&head].into_iter().chain(&rows) {
        if under {
            if !name.is_empty() {
                let _ = writeln!(text, "{name}");
            }
            text.push_str("  ");
        } else {
            let _ = write!(text, "{name}{:1$}", "", widths[0] - width(name) + GAP);
        }
        let _ = writeln!(
            text,
            "{passed:<0$}  {cost:>1$}  {time:>2$}",
            widths[1], widths[2], widths[3]
        );
    }
    text.push_str(
        "In brackets is the 95% interval: with other cases of the same kind the rate would \
         most likely be somewhere in it.\n",
    );
    for candidate in &results.finished {
        let summary = &candidate.summary;
        let provider = candidate.provider["name"].as_str().unwrap_or_default();
        for other in candidate.stand_ins() {
            let said = stood_in(&other, provider);
            let _ = writeln!(text, "'{}': {said}", candidate.name);
        }
        let answers = summary.answers();
        if answers.not_judged > 0 {
            let _ = writeln!(
                text,
                "'{}': {}, {} {}.{}",
                candidate.name,
                passed(answers),
                answers.not_judged,
                not_judged(summary),
                if has_a_bar {
                    format!(" {}", for_the_bar(summary))
                } else {
                    String::new()
                }
            );
        }
        for (count, what) in [
            (
                summary.errors.saturating_sub(summary.not_judged),
                "did not finish",
            ),
            (summary.cut_off, "reached the token limit (max_tokens)"),
        ] {
            if count > 0 {
                let of = counted(summary.trials, "trial");
                let _ = writeln!(text, "'{}': {count} of {of} {what}", candidate.name);
            }
        }
    }
}

/// A change in a rate that the report shows as one: `0.0 points` is none.
fn is_a_change(change: f64) -> bool {
    change.abs() >= 0.0005
}

/// Which models are shown to differ, in sentences.
fn shown(text: &mut String, results: &LineupResults) {
    if results.finished.len() < 2 {
        return;
    }
    text.push('\n');
    let needed = LineupResults::cases_needed(results.finished.len());
    if results.dataset.cases < needed {
        let _ = writeln!(text, "{}.", too_few(results.dataset.cases, needed));
        return;
    }
    not_compared(text, results);
    on_shared_cases(text, results);
    told_apart(text, results);
}

/// Whether there is a case that both models of `pair` have a judged answer
/// for.
const fn can_be_compared(pair: &Pair) -> bool {
    pair.shared_cases > 0
}

/// Names the pairs with nothing to compare. No other sentence is about them.
fn not_compared(text: &mut String, results: &LineupResults) {
    for pair in results.pairs.iter().filter(|pair| !can_be_compared(pair)) {
        let _ = writeln!(
            text,
            "'{}' and '{}' can't be compared: there is no case that both have a judged answer for.",
            pair.one, pair.other
        );
    }
}

/// Which pairs are not on all of the cases, since one of the two has no
/// judged answer for some.
fn on_shared_cases(text: &mut String, results: &LineupResults) {
    let cases = results.dataset.cases;
    let some: Vec<&Pair> = results
        .pairs
        .iter()
        .filter(|pair| can_be_compared(pair) && pair.shared_cases < cases)
        .collect();
    if some.len() > NAMED_PAIRS {
        text.push_str("Two models are compared on the cases that both have a judged answer for.\n");
        return;
    }
    for pair in some {
        let _ = writeln!(
            text,
            "'{}' and '{}' are compared on {} of {}: those that both have a judged answer for.",
            pair.one,
            pair.other,
            pair.shared_cases,
            counted(cases, "case")
        );
    }
}

/// Names the pairs that the trials nobody could judge may settle. Returns
/// the others.
fn once_judged<'a>(
    text: &mut String,
    results: &LineupResults,
    open: Vec<&'a Pair>,
) -> Vec<&'a Pair> {
    let (settled, open): (Vec<&Pair>, Vec<&Pair>) = open
        .into_iter()
        .partition(|pair| pair.may_be_shown_once_judged());
    let not_judged = |name: &str| -> usize {
        let of = results.finished.iter().filter(|it| it.name == name);
        of.map(|it| it.summary.not_judged).sum()
    };
    for pair in settled {
        let _ = writeln!(
            text,
            "'{}' and '{}' can't be told apart because {} could not be judged. Another run may \
             settle it.",
            pair.one,
            pair.other,
            counted(not_judged(&pair.one) + not_judged(&pair.other), "trial")
        );
    }
    open
}

/// What to call the cases that `pairs` were compared on, when those are not
/// all `cases`.
fn the_shared(pairs: &[&Pair], cases: usize) -> Option<String> {
    let first = pairs.first()?.shared_cases;
    if pairs.iter().all(|pair| pair.shared_cases == cases) {
        return None;
    }
    Some(if pairs.iter().any(|pair| pair.shared_cases != first) {
        "the cases compared".to_string()
    } else if first == 1 {
        "this one case".to_string()
    } else {
        format!("these {first} cases")
    })
}

/// That none of the `open` pairs is shown to differ, by the cases they were
/// compared on out of `cases`.
fn too_few_to_tell(text: &mut String, open: &[&Pair], cases: usize) {
    let shared = open[0].shared_cases;
    let are_alike = open.iter().all(|pair| pair.shared_cases == shared);
    let few = if are_alike {
        counted(shared, "case")
    } else {
        "the cases".to_string()
    };
    let are = if are_alike && shared == 1 {
        "is"
    } else {
        "are"
    };
    let _ = write!(
        text,
        "The pass rates differ, but {few} {are} too few to tell whether that is more than chance."
    );
    if are_alike && shared < cases {
        let _ = write!(
            text,
            " Answers for {} are missing.",
            match cases - shared {
                1 => "the other one".to_string(),
                more => format!("the other {more}"),
            }
        );
    }
    text.push('\n');
}

/// The sentences about each pair, or about all of them.
fn told_apart(text: &mut String, results: &LineupResults) {
    let (differ, open): (Vec<&Pair>, Vec<&Pair>) = results
        .pairs
        .iter()
        .filter(|pair| can_be_compared(pair))
        .partition(|pair| pair.is_shown());
    let differs = |pair: &&Pair| is_a_change(pair.change);
    if differ.is_empty() {
        let open = once_judged(text, results, open);
        if open.is_empty() {
            return;
        }
        if open.iter().any(differs) {
            too_few_to_tell(text, &open, results.dataset.cases);
        } else {
            let _ = writeln!(
                text,
                "{} the same. That does not mean that the answers are equally good.",
                match the_shared(&open, results.dataset.cases) {
                    Some(these) => format!("On {these} the pass rates are"),
                    None => "The pass rates are".to_string(),
                }
            );
        }
        return;
    }
    let best = results.best().filter(|_| results.finished.len() > 2);
    if let Some(best) = best {
        let _ = writeln!(
            text,
            "'{}' passes more often than all the others here.",
            best.name
        );
    }
    for worse in &results.finished {
        let better: Vec<&str> = differ
            .iter()
            .filter(|pair| pair.worse() == worse.name)
            .map(|pair| pair.better())
            .filter(|better| best.is_none_or(|best| best.name != *better))
            .collect();
        let pass = match better.as_slice() {
            [] => continue,
            [_] => "passes",
            [_, _] => "both pass",
            _ => "all pass",
        };
        let _ = writeln!(
            text,
            "{} {pass} more often than '{}'.",
            quoted(&better),
            worse.name
        );
    }
    let open = once_judged(text, results, open);
    if open.len() > NAMED_PAIRS {
        let _ = writeln!(
            text,
            "What the other {} pairs differ by may be chance.",
            open.len()
        );
        return;
    }
    for pair in open {
        let (one, other) = (&pair.one, &pair.other);
        // The table's rates are over all judged cases, so these may differ.
        let these = the_shared(&[pair], results.dataset.cases);
        let on = these.map_or_else(String::new, |these| format!(" on {these}"));
        let _ = if differs(&pair) {
            writeln!(
                text,
                "'{one}' and '{other}' are {:.1} points apart{on}, which may be chance.",
                pair.change.abs() * 100.0
            )
        } else {
            writeln!(text, "'{one}' and '{other}' have the same pass rate{on}.")
        };
    }
}

/// How many failed cases of a model are listed.
const NAMED_CASES: usize = 5;

/// The cases that each model failed, and apart from them those that say
/// nothing about it because an answer was not judged. Each with the first
/// reason, unless none was judged for one and the same.
fn failed_cases(text: &mut String, over: &LineupOver, ran: &[CandidateOver]) {
    for candidate in &over.results.finished {
        let Some(ran) = ran.iter().find(|it| it.name == candidate.name) else {
            continue;
        };
        let cases = &ran.over.results.cases;
        let provider = ran.over.results.provider["name"].as_str();
        let provider = provider.unwrap_or_default();
        let short = cases.iter().filter(|case| case.passed < case.trials.len());
        let (failed, open): (Vec<_>, Vec<_>) = short.partition(|case| came_out_wrong(case));
        let file = over.file.as_ref();
        let file = file.and_then(|file| candidate.file_beside(file));
        if !failed.is_empty() {
            let of = counted(cases.len(), "case");
            let _ = writeln!(text, "\n'{}' failed {} of {of}:", ran.name, failed.len());
            list_cases(text, &failed, file.as_deref(), |case| {
                let wrong = case.trials.iter().filter(|it| it.outcome() == Wrong);
                let reason = first_reason_in(wrong, provider).unwrap_or_default();
                format!("{}/{}  {reason}", case.passed, case.trials.len())
            });
        }
        if !open.is_empty() {
            let count = counted(open.len(), "case");
            let _ = write!(text, "\n{count} of '{}' could not be judged:", ran.name);
            let why = WhyNotJudged::of(open.iter().copied(), provider);
            if let Some(why) = why.the_one() {
                let _ = write!(text, " {why}");
            }
            text.push('\n');
            text.push_str(&why.repeated());
            list_cases(text, &open, file.as_deref(), |case| {
                let mark = not_judged_of(case);
                match why.of_its_own(case, provider) {
                    Some(reason) => format!("{mark}  {reason}"),
                    None => mark,
                }
            });
        }
    }
}

/// Whether a trial of `case` had a wrong answer.
fn came_out_wrong(case: &CaseResult) -> bool {
    case.trials.iter().any(|trial| trial.outcome() == Wrong)
}

/// Lists the first of `cases`, each with what `says` has of it, and says
/// where the others are.
fn list_cases(
    text: &mut String,
    cases: &[&CaseResult],
    file: Option<&Path>,
    says: impl Fn(&CaseResult) -> String,
) {
    let width = cases.iter().take(NAMED_CASES).map(|case| width(&case.id));
    let width = width.max().unwrap_or(0).min(40);
    for case in cases.iter().take(NAMED_CASES) {
        let _ = writeln!(text, "  {:<width$}  {}", case.id, says(case));
    }
    let more = cases.len().saturating_sub(NAMED_CASES);
    if more == 0 {
        return;
    }
    let _ = match file {
        Some(file) => writeln!(text, "  and {more} more, in {}", file.display()),
        None => writeln!(text, "  and {more} more. --out keeps them all"),
    };
}

/// How far each model is from the earlier run, when there is one.
fn against_the_baseline(text: &mut String, results: &LineupResults, ran: &[CandidateOver]) {
    let finished = |name: &str| results.finished.iter().any(|it| it.name == name);
    let compared: Vec<_> = ran
        .iter()
        .filter(|it| finished(&it.name))
        .filter_map(|it| Some((&it.name, it.over.results.comparison.as_ref()?)))
        .collect();
    let Some((_, first)) = compared.first() else {
        return;
    };
    let _ = writeln!(text, "\nAgainst {}:", first.baseline);
    if let Some(said) = compared_others(&[], &first.baseline_stand_ins) {
        let _ = writeln!(text, "  {said}");
    }
    for (name, comparison) in compared {
        if comparison.compared_cases() == 0 {
            let _ = writeln!(text, "  {name}  {NOTHING_COMPARED}");
            continue;
        }
        let sure = if !is_a_change(comparison.change) {
            ""
        } else if comparison.is_shown() {
            ", more than chance"
        } else {
            ", this may be chance"
        };
        let _ = writeln!(
            text,
            "  {name}  {:+.1} points over {}{sure}",
            comparison.change * 100.0,
            over_cases(comparison)
        );
    }
}

/// How a model came to have no result. Why nothing could be judged stands in
/// the report alone, since the command's last line comes right after it.
fn how_it_ended(candidate: &NotFinished) -> String {
    let NotFinished { done, of, .. } = candidate;
    match &candidate.why {
        WhyNotFinished::Stopped if *done == 0 => "stopped before a trial finished".to_string(),
        WhyNotFinished::Stopped => format!("stopped after {done} of {of} trials"),
        WhyNotFinished::Capped { cap } => format!("{done} of {of} trials, then {cap}"),
        WhyNotFinished::NothingJudged { .. } if *of == 1 => {
            "its one trial could not be judged".to_string()
        }
        WhyNotFinished::NothingJudged { .. } => format!("none of {of} trials could be judged"),
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::eval::{EvalResults, LineupEntry};
    use serde_json::json;

    /// Models by their names, each with whether it passed each case.
    fn compared(models: &[(&str, &[bool])]) -> LineupResults {
        let entries = models
            .iter()
            .map(|(name, passed)| LineupEntry::new(*name, results(passed)));
        LineupResults::of(entries).expect("they are alike")
    }

    fn results(passed: &[bool]) -> EvalResults {
        let cases: Vec<_> = passed
            .iter()
            .enumerate()
            .map(|(id, passed)| {
                let trial = json!({
                    "trial": 1, "passed": passed, "duration_ms": 1000,
                    "input_tokens": 10, "output_tokens": 5,
                });
                let rate = f64::from(u8::from(*passed));
                json!({
                    "id": format!("case-{id}"), "passed": u8::from(*passed),
                    "pass_rate": rate, "trials": [trial],
                })
            })
            .collect();
        let right = passed.iter().filter(|passed| **passed).count();
        let text = json!({
            "schemaVersion": 1, "acton_ai_version": "0.45.0", "job": "ask",
            "started_at": "2026-12-28T10:00:00Z", "duration_ms": 1000,
            "dataset": {"path": "cases.jsonl", "blake3": "", "cases": cases.len()},
            "trials_per_case": 1, "concurrency": 1,
            "provider": {"name": "local", "model": "a"},
            "summary": {
                "cases": cases.len(), "trials": cases.len(), "passed": right, "errors": 0,
                "pass_rate": right as f64 / cases.len() as f64, "pass_rate_stderr": 0.183,
                "input_tokens": 10, "output_tokens": 5, "cost_usd": null,
                "duration_ms": {"mean": 1000, "p50": 1000, "p95": 1000},
            },
            "verdict": {"passed": true, "undecided": false, "reasons": []},
            "cases": cases,
        });
        serde_json::from_value(text).expect("they read")
    }

    const FIVE: &[bool] = &[true, true, true, true, true, false, false, false];
    const ONE: &[bool] = &[true, false, false, false, false, false, false, false];

    fn said(results: &LineupResults) -> String {
        let mut text = String::new();
        shown(&mut text, results);
        text.trim().to_string()
    }

    #[test]
    fn a_model_that_another_stood_in_for_is_named() {
        let mut lineup = compared(&[("a", &[true; 2]), ("b", &[true; 2])]);
        let a = &mut lineup.finished[0];
        a.provider = json!({ "name": "a", "model": "large" });
        let by = json!([
            { "provider": "a", "model": "large", "trials": 1, "of": 2 },
            { "provider": "a", "model": "small", "trials": 2, "in_part": 1, "of": 2 },
        ]);
        a.summary.answered_by = serde_json::from_value(by).expect("it reads");

        let mut text = String::new();
        table(&mut text, &lineup, None, false);

        let said = "'a': 'a' (small) answered 2 of 2 trials, 1 of them in part, in the place of \
                    its usual model\n";
        assert!(text.contains(said), "{text}");
    }

    #[test]
    fn rates_that_differ_are_not_called_the_same() {
        assert_eq!(
            said(&compared(&[("a", FIVE), ("b", ONE)])),
            "The pass rates differ, but 8 cases are too few to tell whether that is more than \
             chance."
        );
        assert!(said(&compared(&[("a", FIVE), ("b", FIVE)])).starts_with("The pass rates are"));
        let all = &[true; 8];
        let none = &[false; 8];
        assert_eq!(
            said(&compared(&[("a", all), ("b", none), ("c", all)])),
            "'a' and 'c' both pass more often than 'b'.\n'a' and 'c' have the same pass rate."
        );
    }

    /// `results`, with the provider down for the first `cases`.
    fn down_for(cases: usize, passed: &[bool]) -> LineupEntry {
        LineupEntry::new("down", down_in(0..cases, passed))
    }

    /// `results`, with the provider down for `cases`.
    fn down_in(cases: Range<usize>, passed: &[bool]) -> EvalResults {
        let mut results = results(passed);
        for case in &mut results.cases[cases] {
            case.passed = 0;
            let error = json!({"kind": "provider", "message": "no connection"});
            let trial = json!({
                "trial": 1, "passed": false, "duration_ms": 1000, "error": error,
                "input_tokens": 0, "output_tokens": 0,
            });
            case.trials = vec![serde_json::from_value(trial).expect("a trial")];
        }
        results.summary.passed = results.cases.iter().map(|case| case.passed).sum();
        results.summary.pass_rate = results.summary.passed as f64 / passed.len() as f64;
        results
    }

    #[test]
    fn answers_that_nobody_judged_are_named_where_they_may_settle_it() {
        let against = |passed: &[bool], down| {
            let entries = [LineupEntry::new("a", results(passed)), down];
            said(&LineupResults::of(entries).expect("they are alike"))
        };
        assert_eq!(
            against(&[false; 8], down_for(3, &[true; 8])),
            "'a' and 'down' are compared on 5 of 8 cases: those that both have a judged answer \
             for.\n'a' and 'down' can't be told apart because 3 trials could not be judged. \
             Another run may settle it."
        );
        // Nor would they be told apart with all of them.
        let apart = against(FIVE, down_for(1, FIVE));
        assert!(!apart.contains("Another run"), "{apart}");
        assert_eq!(
            apart,
            "'a' and 'down' are compared on 7 of 8 cases: those that both have a judged answer \
             for.\nOn these 7 cases the pass rates are the same. That does not mean that the answers are equally \
             good."
        );
        let apart = against(ONE, down_for(2, FIVE));
        assert!(
            apart.ends_with(
                "The pass rates differ, but 6 cases are too few to tell whether that is more \
                 than chance. Answers for the other 2 are missing."
            ),
            "{apart}"
        );
    }

    #[test]
    fn a_pair_that_shares_no_judged_case_is_not_compared() {
        // The one was down where the other was not.
        let late = LineupEntry::new("late", down_in(4..8, &[true; 8]));
        let entries = [down_for(4, &[true; 8]), late];
        let results = LineupResults::of(entries).expect("they are alike");
        assert_eq!(results.pairs[0].shared_cases, 0);
        assert_eq!(
            said(&results),
            "'down' and 'late' can't be compared: there is no case that both have a judged answer for."
        );
    }

    #[test]
    fn the_table_goes_by_the_judged_answers_and_says_what_the_bar_does() {
        let entries = [LineupEntry::new("a", results(ONE)), down_for(6, &[true; 8])];
        let mut text = String::new();
        table(
            &mut text,
            &LineupResults::of(entries).expect("they are alike"),
            None,
            true,
        );
        assert!(text.contains("down  100.0% (34% to 100%)"), "{text}");
        let said = "'down': 2 of 2 judged answers passed, 6 could not be judged. The bar counts \
                    them as failed, which makes a pass rate of 25.0%";
        assert!(text.contains(said), "{text}");
    }

    #[test]
    fn figures_go_under_a_name_that_leaves_no_room() {
        let long = "gemma4-communication, temperature=0.2, max_tokens=1";
        let results = compared(&[(long, FIVE), ("b", ONE)]);
        let drawn = |room| {
            let mut text = String::new();
            table(&mut text, &results, room, false);
            text
        };

        let wide = drawn(None);
        assert!(
            wide.contains(&format!("{long}  62.5% (31% to 86%)  no price")),
            "{wide}"
        );
        let narrow = drawn(Some(80));
        assert!(
            narrow.contains(&format!("\n{long}\n  62.5% (31% to 86%)  no price")),
            "{narrow}"
        );
        assert_eq!(narrow.matches("In brackets is").count(), 1);
        for line in fitted(&narrow, Some(80), 0).lines() {
            assert!(width(line) <= 80, "{line}");
        }
    }
}
