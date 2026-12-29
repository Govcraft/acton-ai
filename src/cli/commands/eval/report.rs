//! The evaluation as a person reads it at a terminal.

use super::progress::seconds;
use super::several::listed;
use crate::accounting::pricing::Usd;
use crate::again::Doubt;
use crate::error::FailureClass;
use crate::eval::TrialOutcome::{NotJudged, Wrong};
use crate::eval::{
    percent, AnsweredTrials, Answers, CaseResult, Comparison, EvalResults, Missed, Summary,
    TrialResult,
};
use crate::record::AnsweredBy;
use std::fmt::Write as _;

/// How wide a failure reason may run before it is cut.
const REASON_WIDTH: usize = 100;

/// Renders `results` as the text `eval` prints without `--json`. `has_a_bar`
/// says whether the person set one.
pub(super) fn render(results: &EvalResults, results_file: Option<&str>, has_a_bar: bool) -> String {
    let mut text = String::new();
    let summary = &results.summary;
    let model = results.provider["model"]
        .as_str()
        .unwrap_or("default model");
    let provider = results.provider["name"].as_str().unwrap_or("default");
    let _ = writeln!(
        text,
        "eval {}: {} x {} on {provider} ({model})\n",
        results.job,
        counted(results.dataset.cases, "case"),
        counted(results.trials_per_case, "trial")
    );
    for other in results.stand_ins() {
        let _ = writeln!(text, "{}", stood_in(&other, provider));
    }
    if !results.stand_ins().is_empty() {
        text.push('\n');
    }

    let width = results
        .cases
        .iter()
        .map(|case| case.id.chars().count())
        .max()
        .unwrap_or(0)
        .min(40);
    // Said once, under the cases, when several of them have the same.
    let why = WhyNotJudged::of(results.cases.iter(), provider);
    for case in &results.cases {
        let came_out = |outcome| case.trials.iter().filter(move |it| it.outcome() == outcome);
        let wrong = came_out(Wrong).next().is_some();
        let (mark, count) = if case.passed == case.trials.len() {
            ("PASS", format!("{}/{}", case.passed, case.trials.len()))
        } else if wrong {
            ("FAIL", format!("{}/{}", case.passed, case.trials.len()))
        } else {
            ("----", not_judged_of(case))
        };
        let _ = write!(text, "  {mark}  {:<width$}  {count}", case.id);
        // What was wrong comes before what says nothing of the answers.
        let reason = if wrong {
            first_reason_in(came_out(Wrong).chain(came_out(NotJudged)), provider)
        } else {
            why.of_its_own(case, provider)
        };
        if let Some(reason) = reason {
            let _ = write!(text, "  {reason}");
        }
        text.push('\n');
    }

    if results.interrupted {
        let reasons = &results.verdict.reasons;
        let capped = reasons.iter().any(|it| matches!(it, Missed::Capped { .. }));
        let how = if capped {
            "Ended early at a spending cap"
        } else {
            "Stopped early"
        };
        let _ = writeln!(
            text,
            "\n{how}. These are the trials that had finished, not a full run."
        );
    }
    let answers = results.answers();
    let _ = write!(text, "\n{}", passed(answers));
    // The rate is the mean over the cases. Where some have fewer trials it
    // is not that of the count beside it, and it is no measure anyway.
    if !results.interrupted {
        if let Some(rate) = summary.rate_of_judged() {
            let _ = write!(text, ", pass rate {}", percent(rate));
        }
        if let Some(trust) = trust(summary) {
            let _ = write!(text, " ({trust})");
        }
    }
    text.push('\n');
    if answers.not_judged > 0 {
        let trials = counted(answers.not_judged, "trial");
        let _ = write!(text, "{trials} {}", not_judged(summary));
        if let Some(why) = why.the_one() {
            let _ = write!(text, ": {why}");
        }
        if has_a_bar && !results.interrupted && answers.judged > 0 {
            let _ = write!(text, ". {}", for_the_bar(summary));
        }
        text.push('\n');
        text.push_str(&why.repeated());
    }
    // What is left of the errors ended without an answer to judge.
    let not_finished = summary.errors.saturating_sub(answers.not_judged);
    if not_finished > 0 {
        let are = if not_finished == 1 { "is" } else { "are" };
        let _ = writeln!(
            text,
            "{} did not finish and {are} counted as failed",
            counted(not_finished, "trial")
        );
    }
    if summary.history_shortened > 0 {
        let _ = writeln!(
            text,
            "{} not sent all of the case's history: it did not fit the model's context window",
            match summary.history_shortened {
                1 => "1 trial was".to_string(),
                count => format!("{count} trials were"),
            }
        );
    }
    if summary.cut_off > 0 {
        let _ = writeln!(
            text,
            "{} complete: the token limit (max_tokens) was reached",
            match summary.cut_off {
                1 => "1 trial's answer is not".to_string(),
                count => format!("{count} trials' answers are not"),
            }
        );
    }
    text.push_str(&tokens(summary));
    if let Some(cost) = summary.cost_usd {
        let _ = write!(text, ", cost {}", Usd::from_dollars(cost));
    } else if let Some(least) = summary.at_least_usd {
        let _ = write!(text, ", cost at least {}", Usd::from_dollars(least));
    }
    if let Some(time) = summary.time_of_judged() {
        let _ = write!(
            text,
            ", trial time {} median, {} p95",
            seconds(time.p50),
            seconds(time.p95)
        );
    }
    text.push('\n');

    if let Some(comparison) = &results.comparison {
        compared(&mut text, comparison, &results.stand_ins());
    }
    if let Some(file) = results_file {
        let _ = writeln!(text, "results: {file}");
    }
    text
}

/// Who answered in the place of `provider`:
/// `'gemma' (gemma-4) answered 4 of 4 trials in the place of 'first'`.
pub(super) fn stood_in(other: &AnsweredTrials, provider: &str) -> String {
    let AnsweredBy {
        model,
        provider: by,
        ..
    } = &other.by;
    // The fallback model of the provider itself.
    let place = if by == provider {
        "its usual model".to_string()
    } else {
        format!("'{provider}'")
    };
    let part = match other.in_part {
        0 => String::new(),
        all if all == other.trials => ", in part".to_string(),
        some => format!(", {some} of them in part"),
    };
    format!(
        "'{by}' ({model}) answered {} of {}{part}, in the place of {place}",
        other.trials,
        counted(other.of, "trial")
    )
}

/// The names of those who stood in: `'gemma' and 'luna'`.
fn names(others: &[AnsweredTrials]) -> String {
    let mut names: Vec<String> = Vec::new();
    for other in others {
        let name = format!("'{}' ({})", other.by.provider, other.by.model);
        if !names.contains(&name) {
            names.push(name);
        }
    }
    listed(&names)
}

/// Whose answers a comparison is about, when they are not of the models that
/// the two runs were addressed to.
pub(super) fn compared_others(
    stand_ins: &[AnsweredTrials],
    baseline: &[AnsweredTrials],
) -> Option<String> {
    let of = match (stand_ins, baseline) {
        ([], []) => return None,
        (now, []) => format!("this run has answers of {}", names(now)),
        ([], then) => format!("the baseline has answers of {}", names(then)),
        (now, then) => format!(
            "this run has answers of {}, the baseline of {}",
            names(now),
            names(then)
        ),
    };
    Some(format!("{of}, who stood in for the model that was asked"))
}

/// How many trials passed, of those that could be judged.
pub(super) fn passed(answers: Answers) -> String {
    let Answers { right, judged, .. } = answers;
    match (answers.not_judged, judged) {
        (0, _) => format!("{right} of {} passed", counted(judged, "trial")),
        (_, 0) => "no answer could be judged".to_string(),
        (_, judged) => format!("{right} of {} passed", counted(judged, "judged answer")),
    }
}

/// What the bar makes of trials that could not be judged. It is not what the
/// report leads with, and explains a bar that a rate above it seems to meet.
pub(super) fn for_the_bar(summary: &Summary) -> String {
    let them = if summary.not_judged == 1 {
        "it"
    } else {
        "them"
    };
    format!(
        "The bar counts {them} as failed, which makes a pass rate of {}",
        percent(summary.pass_rate)
    )
}

/// `1 trial`, `2 trials`.
pub(super) fn counted(count: usize, what: &str) -> String {
    let plural = if count == 1 { "" } else { "s" };
    format!("{count} {what}{plural}")
}

/// How far the pass rate can be trusted, in words. `None` when nothing was
/// judged.
fn trust(summary: &Summary) -> Option<String> {
    let interval = between(summary)?;
    if summary.not_judged > 0 && summary.judged_cases < summary.cases {
        let over = counted(summary.judged_cases, "case");
        return Some(format!("over {over}, 95% interval {interval}"));
    }
    // The trials of one case don't tell how others would go.
    let of = if summary.cases == 1 {
        " for this one case"
    } else {
        ""
    };
    Some(format!("95% interval{of} {interval}"))
}

/// The interval of the pass rate: `61% to 100%`.
pub(super) fn between(summary: &Summary) -> Option<String> {
    let interval = summary.interval()?;
    Some(format!(
        "{:.0}% to {:.0}%",
        interval.low * 100.0,
        interval.high * 100.0
    ))
}

/// How far a pass rate of `units` observations can be trusted, in words,
/// for the chat's `/again`.
///
/// At the two ends the standard error of the runs is zero, and "0.0
/// points" after five runs reads as certainty. What is said there is how
/// far from the end the true rate can still be: five passes of five are
/// consistent with a true rate of 57%.
/// `unit` is what one of them is called.
pub(crate) fn doubted(doubt: Doubt, (units, unit): (usize, &str)) -> String {
    let units = counted(units, unit);
    match doubt {
        Doubt::StandardError(error) => format!("standard error {:.1} points", error * 100.0),
        Doubt::AsLowAs(low) => format!(
            "{units}: the true rate may be as low as {:.0}%",
            low * 100.0
        ),
        Doubt::AsHighAs(high) => format!(
            "{units}: the true rate may be as high as {:.0}%",
            high * 100.0
        ),
    }
}

/// Whether no provider said what any request used.
pub(super) fn has_no_counts(summary: &Summary) -> bool {
    let counts = [
        summary.input_tokens,
        summary.cache_read_tokens,
        summary.cache_creation_tokens,
        summary.output_tokens,
    ];
    counts == [0; 4]
}

/// The tokens every trial used, named as `results.json` names them.
/// A prompt cache's reads and writes appear only when there were any. What
/// requests used without a word from their provider is not in the counts, and
/// is said beside them.
fn tokens(summary: &Summary) -> String {
    let requests = match summary.unreported {
        1 => "1 request".to_string(),
        more => format!("{more} requests"),
    };
    if summary.unreported > 0 && has_no_counts(summary) {
        return format!("tokens not known: {requests} ended before saying what was used");
    }
    let least = if summary.unreported > 0 {
        "at least "
    } else {
        ""
    };
    let mut text = format!("tokens {least}{} in", summary.input_tokens);
    for (count, label) in [
        (summary.cache_read_tokens, "cache read"),
        (summary.cache_creation_tokens, "cache write"),
    ] {
        if count > 0 {
            let _ = write!(text, ", {count} {label}");
        }
    }
    let _ = write!(text, ", {} out", summary.output_tokens);
    if summary.unreported > 0 {
        let _ = write!(text, " ({requests} ended before saying all that was used)");
    }
    text
}

/// The first thing that went wrong in `trials` of a model of `provider`,
/// with a count of the rest.
pub(super) fn first_reason_in<'a>(
    trials: impl Iterator<Item = &'a TrialResult>,
    provider: &str,
) -> Option<String> {
    first_of(trials.flat_map(|trial| reasons_of(trial, provider)))
}

fn first_of(mut reasons: impl Iterator<Item = String>) -> Option<String> {
    let first = reasons.next()?;
    let more = reasons.count();
    let mut shown = cut(&first);
    if more > 0 {
        let _ = write!(shown, " (+{more} more)");
    }
    Some(shown)
}

/// Why trials of some cases could not be judged. An outage gives many of them
/// the same few reasons, and those are said once for all.
pub(super) struct WhyNotJudged(Vec<Reason>);

struct Reason {
    said: String,
    /// The most waits after which a trial with it was given up.
    waits: usize,
    /// How many trials have it.
    trials: usize,
    /// How many cases have such a trial.
    cases: usize,
}

impl Reason {
    /// The reason, and that the evaluation waited in vain, when it did.
    fn in_words(&self) -> String {
        let said = &self.said;
        match self.waits {
            0 => said.clone(),
            1 => format!("{said} (after a wait it still did not answer)"),
            waits => format!("{said} (after {waits} waits it still did not answer)"),
        }
    }
}

impl WhyNotJudged {
    /// The reasons in `cases`, of a model of `provider`.
    pub(super) fn of<'a>(cases: impl Iterator<Item = &'a CaseResult>, provider: &str) -> Self {
        let mut reasons: Vec<Reason> = Vec::new();
        for case in cases {
            let mut here: Vec<String> = Vec::new();
            let trials = not_judged_in(case);
            let all = trials.flat_map(|trial| {
                let waits = trial.error.as_ref().map_or(0, |error| error.waits);
                let reasons = reasons_of(trial, provider).into_iter();
                reasons.map(move |said| (said, waits))
            });
            for (said, waits) in all {
                let place = reasons.iter().position(|it| it.said == said);
                let place = place.unwrap_or_else(|| {
                    reasons.push(Reason {
                        said: said.clone(),
                        waits: 0,
                        trials: 0,
                        cases: 0,
                    });
                    reasons.len() - 1
                });
                reasons[place].trials += 1;
                reasons[place].waits = reasons[place].waits.max(waits);
                if !here.contains(&said) {
                    reasons[place].cases += 1;
                    here.push(said);
                }
            }
        }
        Self(reasons)
    }

    /// The reason that all have, when there is only one.
    pub(super) fn the_one(&self) -> Option<String> {
        match self.0.as_slice() {
            [only] => Some(only.in_words()),
            _ => None,
        }
    }

    /// The reasons that more than one case has, when there are others too: a
    /// line for each, with the number of trials.
    pub(super) fn repeated(&self) -> String {
        let mut text = String::new();
        if self.the_one().is_none() {
            for reason in self.0.iter().filter(|it| it.cases > 1) {
                let trials = counted(reason.trials, "trial");
                let _ = writeln!(text, "  {trials}: {}", reason.in_words());
            }
        }
        text
    }

    /// The first reason that only `case` has, unless it is
    /// [the one](Self::the_one).
    pub(super) fn of_its_own(&self, case: &CaseResult, provider: &str) -> Option<String> {
        if self.the_one().is_some() {
            return None;
        }
        let reasons = not_judged_in(case).flat_map(|trial| reasons_of(trial, provider));
        first_of(reasons.filter_map(|said| {
            let of_all = self.0.iter().find(|it| it.said == said)?;
            (of_all.cases == 1).then(|| of_all.in_words())
        }))
    }
}

/// The trials of `case` that could not be judged.
fn not_judged_in(case: &CaseResult) -> impl Iterator<Item = &TrialResult> {
    let trials = case.trials.iter();
    trials.filter(|trial| trial.outcome() == NotJudged)
}

fn reasons_of(trial: &TrialResult, provider: &str) -> Vec<String> {
    let error = trial.error.iter().map(|error| {
        let said = plainly(&error.message, provider);
        // What a provider or a grader failed with says itself who it was.
        let named = [FailureClass::Provider.name(), "grader"].contains(&error.kind.as_str());
        if named || said.len() < error.message.len() {
            said.to_string()
        } else {
            format!("{}: {said}", error.kind)
        }
    });
    let failures = trial.failures.iter().map(ToString::to_string);
    error.chain(failures).collect()
}

/// What went wrong, without what a reader knows who has just read which
/// model it is about: that `provider` failed.
pub(super) fn plainly<'a>(message: &'a str, provider: &str) -> &'a str {
    let said = message
        .strip_prefix("LLM provider error: ")
        .unwrap_or(message);
    said.strip_prefix(&format!("provider '{provider}': "))
        .unwrap_or(said)
}

/// `reason`, cut after a word when it is long.
fn cut(reason: &str) -> String {
    let Some((end, _)) = reason.char_indices().nth(REASON_WIDTH) else {
        return reason.to_string();
    };
    let shown = &reason[..end];
    let ends_a_word = reason[end..].starts_with(' ');
    let whole = shown.rfind(' ').filter(|_| !ends_a_word).unwrap_or(end);
    format!("{}...", shown[..whole].trim_end())
}

/// What to say after the number of trials that could not be judged: how many
/// of them the provider was never asked about.
pub(super) fn not_judged(summary: &Summary) -> String {
    let were = |count| if count == 1 { "was" } else { "were" };
    match summary.not_sent {
        0 => "could not be judged".to_string(),
        all if all == summary.not_judged => format!("{} not sent", were(all)),
        some => format!("could not be judged ({some} {} not sent)", were(some)),
    }
}

/// How many trials of `case` could not be judged, in words.
pub(super) fn not_judged_of(case: &CaseResult) -> String {
    let trials = case.trials.len();
    match case.answers().not_judged {
        count if count == trials => "not judged".to_string(),
        count => format!("{count} of {trials} not judged"),
    }
}

/// What of the bar `results` missed, in words that name the flag to change it
/// by.
pub(super) fn of_the_bar(missed: &Missed, results: &EvalResults) -> String {
    let comparison = results.comparison.as_ref();
    if let Missed::NothingJudged { why, .. } = missed {
        // It comes after "could not be judged".
        let provider = results.provider["name"].as_str().unwrap_or_default();
        return plainly(why, provider).to_string();
    }
    let Missed::Fell { from, to, allowed } = missed else {
        return missed.to_string();
    };
    let counting = if comparison.is_some_and(|it| it.counted_as_failed.is_some()) {
        ", with answers that could not be judged counted as failed"
    } else {
        ""
    };
    let fell = format!(
        "the pass rate fell {:.1} points from the baseline ({} to {}{counting})",
        (from - to) * 100.0,
        percent(*from),
        percent(*to)
    );
    let may_be_chance = comparison.is_some_and(|it| !it.is_shown());
    match (*allowed > 0.0, may_be_chance) {
        (true, false) => format!(
            "{fell}, more than the {:.1} points that --max-drop allows",
            allowed * 100.0
        ),
        (true, true) => format!(
            "{fell}, more than the {:.1} points that --max-drop allows. It may be chance",
            allowed * 100.0
        ),
        (false, false) => format!(
            "{fell}. Without --max-drop any fall fails. --max-drop 0.05 would allow five points"
        ),
        (false, true) => format!(
            "{fell}. It may be chance, but without --max-drop any fall fails. --max-drop 0.05 \
             would allow five points"
        ),
    }
}

/// Whether the change is more than chance, in words. `None` when nothing
/// changed, or when the results don't say.
fn by_chance(comparison: &Comparison) -> Option<String> {
    let chance = comparison.change_by_chance?;
    if comparison.regressed.is_empty() && comparison.improved.is_empty() {
        return None;
    }
    let interval = comparison.change_interval_95;
    let leaves_out_zero = interval.is_some_and(|[low, high]| low > 0.0 || high < 0.0);
    let (says, and_so) = if comparison.is_shown() {
        ("this is more than chance", "")
    } else if leaves_out_zero {
        (
            "too few cases to rule out chance",
            ". The interval leaves out zero because it is too narrow for so few",
        )
    } else {
        ("this may be chance", "")
    };
    let goes_by = match comparison.trials_compared {
        None => String::new(),
        Some(1) => "going by the first trial of each case, ".to_string(),
        Some(first) => format!("going by the first {first} trials of each case, "),
    };
    Some(format!(
        "{goes_by}{says}: two equally good runs differ this much {} of the time{and_so}",
        share(chance)
    ))
}

/// A chance in percent, finer near the 5% that decides and never nothing.
fn share(chance: f64) -> String {
    match chance * 100.0 {
        under if under < 0.1 => "less than 0.1%".to_string(),
        under if under < 10.0 => format!("{under:.2}%"),
        whole => format!("{whole:.1}%"),
    }
}

/// What is said of two runs that no shared case has a judged answer in.
pub(super) const NOTHING_COMPARED: &str =
    "nothing to compare, since no case has a judged answer in both runs";

/// The cases that a comparison goes by: `6 shared cases`, or
/// `4 of 6 shared cases` when the others have no judged answer in a run.
pub(super) fn over_cases(comparison: &Comparison) -> String {
    let shared = counted(comparison.shared_cases, "shared case");
    match comparison.compared_cases() {
        all if all == comparison.shared_cases => shared,
        some => format!("{some} of {shared}"),
    }
}

fn compared(text: &mut String, comparison: &Comparison, stand_ins: &[AnsweredTrials]) {
    let _ = write!(text, "baseline {}: ", comparison.baseline);
    let _ = if comparison.compared_cases() == 0 {
        write!(text, "{NOTHING_COMPARED}")
    } else {
        write!(
            text,
            "{} then, {} now over {}, change {}",
            percent(comparison.baseline_pass_rate),
            percent(comparison.pass_rate),
            over_cases(comparison),
            signed(comparison.change)
        )
    };
    if let Some([low, high]) = comparison.change_interval_95 {
        let _ = write!(text, " (95% interval {} to {})", signed(low), signed(high));
    }
    text.push('\n');
    if let Some(said) = compared_others(stand_ins, &comparison.baseline_stand_ins) {
        let _ = writeln!(text, "  {said}");
    }
    if let Some(counted) = &comparison.counted_as_failed {
        let _ = writeln!(
            text,
            "  the bar counts answers that could not be judged as failed: {} then, {} now, change \
             {}",
            percent(counted.baseline_pass_rate),
            percent(counted.pass_rate),
            signed(counted.change)
        );
    }
    if let Some(said) = by_chance(comparison) {
        let _ = writeln!(text, "  {said}");
    }
    for (label, moved) in [
        ("regressed", &comparison.regressed),
        ("improved", &comparison.improved),
    ] {
        for case in moved {
            let _ = writeln!(
                text,
                "  {label}: {} {} then, {} now",
                case.id,
                percent(case.baseline),
                percent(case.now)
            );
        }
    }
    for (label, ids) in [
        ("only in the baseline", &comparison.only_in_baseline),
        ("only in this run", &comparison.only_in_this_run),
    ] {
        if !ids.is_empty() {
            let _ = writeln!(text, "  {label}: {}", ids.join(", "));
        }
    }
    if comparison.dataset_changed {
        let _ = writeln!(text, "  the dataset file has changed since the baseline");
    }
}

/// A change in a rate, with its direction: `-0.05` as `-5.0 points`.
fn signed(change: f64) -> String {
    format!("{:+.1} points", change * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ActonAIError;
    use serde_json::json;

    /// Two cases run twice each: one passed both times, one failed a check
    /// and then broke, and an earlier run had passed both.
    const TWO_CASES: &str = r#"{
        "schemaVersion": 1,
        "acton_ai_version": "0.0.0",
        "job": "support",
        "started_at": "2026-12-25T00:00:00Z",
        "duration_ms": 5000,
        "dataset": { "path": "cases.jsonl", "blake3": "now", "cases": 2 },
        "trials_per_case": 2,
        "concurrency": 1,
        "provider": { "name": "local", "model": "scripted" },
        "summary": {
            "cases": 2, "trials": 4, "passed": 2, "errors": 1, "not_judged": 1,
            "judged_rate": 0.5, "judged_cases": 2, "pass_rate": 0.4, "pass_rate_stderr": 0.5,
            "input_tokens": 400, "cache_read_tokens": 0, "cache_creation_tokens": 0,
            "output_tokens": 80, "cost_usd": 0.006,
            "duration_ms": { "mean": 1200, "p50": 1200, "p95": 1200 }
        },
        "comparison": {
            "baseline": "old/results.json",
            "shared_cases": 2, "baseline_pass_rate": 1.0, "pass_rate": 0.5,
            "change": -0.5, "change_stderr": 0.5, "change_interval_95": [-1.48, 0.48],
            "regressed": [{ "id": "cancel", "baseline": 1.0, "now": 0.0 }],
            "improved": [], "only_in_baseline": [], "only_in_this_run": [],
            "dataset_changed": true
        },
        "verdict": { "passed": false, "reasons": ["it fell"] },
        "cases": [
            { "id": "refund", "passed": 2, "pass_rate": 1.0, "trials": [
                { "trial": 1, "passed": true, "answer": "an answer", "duration_ms": 1200,
                  "input_tokens": 100, "output_tokens": 20, "cost_microusd": 1500 },
                { "trial": 2, "passed": true, "answer": "an answer", "duration_ms": 1200,
                  "input_tokens": 100, "output_tokens": 20, "cost_microusd": 1500 }
            ] },
            { "id": "cancel", "passed": 0, "pass_rate": 0.0, "trials": [
                { "trial": 1, "passed": false, "answer": "an answer",
                  "failures": ["the answer does not contain \"cancelled\""],
                  "duration_ms": 1200, "input_tokens": 100, "output_tokens": 20,
                  "cost_microusd": 1500 },
                { "trial": 2, "passed": false,
                  "error": { "kind": "provider", "message": "the request failed" },
                  "duration_ms": 1200, "input_tokens": 100, "output_tokens": 20,
                  "cost_microusd": 1500 }
            ] }
        ]
    }"#;

    fn results() -> EvalResults {
        serde_json::from_str(TWO_CASES).expect("the results read")
    }

    fn summed(cases: usize, passed: usize, trials: usize, not_judged: usize) -> Summary {
        Summary {
            cases,
            passed,
            trials,
            not_judged,
            pass_rate: passed as f64 / trials as f64,
            ..results().summary
        }
    }

    #[test]
    fn a_rate_comes_with_the_interval_it_may_lie_in() {
        let trust = |summary| trust(&summary).expect("words");
        assert_eq!(trust(summed(2, 2, 4, 0)), "95% interval 9% to 91%");
        // At either end there is doubt left too.
        assert_eq!(trust(summed(12, 24, 24, 0)), "95% interval 76% to 100%");
        assert_eq!(
            trust(summed(1, 0, 5, 0)),
            "95% interval for this one case 0% to 43%"
        );
        // Some cases have no answer that could be judged.
        let mut some = summed(6, 3, 6, 3);
        (some.judged_rate, some.judged_cases) = (Some(1.0), 3);
        assert_eq!(trust(some), "over 3 cases, 95% interval 44% to 100%");
    }

    #[test]
    fn a_rate_above_the_bar_says_why_the_bar_is_not_met() {
        let mut results = results();
        results.summary.judged_rate = Some(1.0);
        let text = render(&results, None, true);
        assert!(
            text.contains("judged answers passed, pass rate 100.0% ("),
            "{text}"
        );
        assert!(text.contains("The bar counts"), "{text}");
        assert!(text.contains("a pass rate of 40.0%\n"), "{text}");
    }

    #[test]
    fn trials_that_were_not_sent_their_whole_history_are_counted() {
        let mut results = results();
        results.summary.history_shortened = 1;
        let text = render(&results, None, true);
        let said = "1 trial was not sent all of the case's history";
        assert!(text.contains(said), "{text}");
    }

    #[test]
    fn trials_that_reached_their_token_limit_are_counted() {
        let mut results = results();
        results.summary.cut_off = 2;
        let text = render(&results, None, true);
        assert!(
            text.contains("2 trials' answers are not complete"),
            "{text}"
        );
    }

    #[test]
    fn a_model_that_gave_no_answer_is_judged_and_did_not_finish() {
        let mut results = results();
        let error = results.cases[1].trials[1].error.as_mut();
        error.expect("it failed").kind = "no_answer".to_string();
        results.summary.not_judged = 0;

        let text = render(&results, None, true);

        assert!(
            text.contains("\n1 trial did not finish and is counted as failed"),
            "{text}"
        );
        assert!(!text.contains("judged"), "{text}");
    }

    #[test]
    fn the_report_reads_from_cases_to_totals_to_the_baseline() {
        let text = render(&results(), Some("out/results.json"), true);

        assert_eq!(
            text,
            "eval support: 2 cases x 2 trials on local (scripted)\n\
             \n\
             \x20 PASS  refund  2/2\n\
             \x20 FAIL  cancel  0/2  the answer does not contain \"cancelled\" (+1 more)\n\
             \n\
             2 of 3 judged answers passed, pass rate 50.0% (95% interval 9% to 91%)\n\
             1 trial could not be judged: the request failed. The bar counts it as failed, which makes a pass \
             rate of 40.0%\n\
             tokens 400 in, 80 out, cost $0.0060, trial time 1.2s median, 1.2s p95\n\
             baseline old/results.json: 100.0% then, 50.0% now over 2 shared cases, change \
             -50.0 points (95% interval -148.0 points to +48.0 points)\n\
             \x20 regressed: cancel 100.0% then, 0.0% now\n\
             \x20 the dataset file has changed since the baseline\n\
             results: out/results.json\n"
        );
    }

    #[test]
    fn a_change_is_called_more_than_chance_only_when_the_test_shows_it() {
        let changed = |interval, chance: Option<f64>| {
            let mut comparison = results().comparison.expect("there is one");
            comparison.change_interval_95 = Some(interval);
            comparison.change_by_chance = chance;
            comparison
        };
        let may_be = by_chance(&changed([-1.48, 0.48], Some(0.5)));
        assert_eq!(
            may_be.expect("words"),
            "this may be chance: two equally good runs differ this much 50.0% of the time"
        );
        let too_few = by_chance(&changed([-0.9, -0.1], Some(0.125)));
        assert_eq!(
            too_few.expect("words"),
            "too few cases to rule out chance: two equally good runs differ this much 12.5% of \
             the time. The interval leaves out zero because it is too narrow for so few"
        );
        let shown = by_chance(&changed([-0.9, -0.1], Some(0.0003)));
        assert_eq!(
            shown.expect("words"),
            "this is more than chance: two equally good runs differ this much less than 0.1% \
             of the time"
        );

        // The runs had different numbers of trials.
        let goes_by = |trials| {
            let mut comparison = changed([-1.48, 0.48], Some(1.0));
            comparison.trials_compared = Some(trials);
            by_chance(&comparison).expect("words")
        };
        assert_eq!(
            goes_by(3),
            "going by the first 3 trials of each case, this may be chance: two equally good \
             runs differ this much 100.0% of the time"
        );
        assert!(goes_by(1).starts_with("going by the first trial of each case, this may"));

        // A file from before 0.45 does not say, and no change is none.
        assert_eq!(by_chance(&changed([-0.9, -0.1], None)), None);
        let mut same = changed([0.0, 0.0], Some(1.0));
        same.regressed.clear();
        assert_eq!(by_chance(&same), None);
    }

    #[test]
    fn one_outage_is_one_reason_whether_or_not_a_trial_was_sent() {
        let mut results = results();
        results.provider = json!({ "name": "m", "model": "m" });
        let error = |waits: usize| {
            let error = json!({ "kind": "provider", "message": "it is gone", "waits": waits });
            serde_json::from_value(error).expect("it reads")
        };
        for (at, case) in results.cases.iter_mut().enumerate() {
            for trial in &mut case.trials {
                trial.passed = false;
                trial.failures.clear();
                trial.error = Some(error(3 * at));
            }
        }

        let why = WhyNotJudged::of(results.cases.iter(), "m");

        let said = "it is gone (after 3 waits it still did not answer)";
        assert_eq!(why.the_one().as_deref(), Some(said));
    }

    #[test]
    fn a_change_goes_by_judged_answers_and_the_bar_is_said_apart() {
        let mut results = results();
        let comparison = results.comparison.as_mut().expect("there is one");
        comparison.judged_cases = Some(1);
        (comparison.pass_rate, comparison.change) = (1.0, 0.0);
        comparison.change_interval_95 = None;
        comparison.regressed.clear();
        let counted = json!({ "baseline_pass_rate": 1.0, "pass_rate": 0.5, "change": -0.5 });
        comparison.counted_as_failed = Some(serde_json::from_value(counted).expect("it reads"));

        let text = render(&results, None, true);

        let said = "baseline old/results.json: 100.0% then, 100.0% now over 1 of 2 shared cases, \
                    change +0.0 points\n  the bar counts answers that could not be judged as \
                    failed: 100.0% then, 50.0% now, change -50.0 points\n";
        assert!(text.contains(said), "{text}");
        let fell = Missed::Fell {
            from: 1.0,
            to: 0.5,
            allowed: 0.1,
        };
        let why = of_the_bar(&fell, &results);
        let said = "the pass rate fell 50.0 points from the baseline (100.0% to 50.0%, with \
                    answers that could not be judged counted as failed), more than the 10.0";
        assert!(why.starts_with(said), "{why}");

        let comparison = results.comparison.as_mut().expect("there is one");
        comparison.judged_cases = Some(0);
        let text = render(&results, None, true);
        let said = "baseline old/results.json: nothing to compare, since no case has a judged \
                    answer in both runs\n  the bar counts";
        assert!(text.contains(said), "{text}");
    }

    #[test]
    fn cached_input_is_counted_beside_uncached_input() {
        let mut summary = results().summary;
        summary.cache_read_tokens = 1_200;
        summary.cache_creation_tokens = 300;

        assert_eq!(
            tokens(&summary),
            "tokens 400 in, 1200 cache read, 300 cache write, 80 out"
        );
    }

    #[test]
    fn only_the_cache_traffic_there_was_is_named() {
        let mut summary = results().summary;
        summary.cache_read_tokens = 1_200;

        assert_eq!(tokens(&summary), "tokens 400 in, 1200 cache read, 80 out");
    }

    /// A spending cap counts such requests, so the report can't say nothing.
    #[test]
    fn tokens_nobody_counted_are_never_a_plain_zero() {
        let mut results = results();
        let summary = &mut results.summary;
        summary.unreported = 3;
        (summary.cost_usd, summary.at_least_usd) = (None, Some(0.006));
        let some = render(&results, None, true);
        let said = "tokens at least 400 in, 80 out (3 requests ended before saying all that was \
                    used), cost at least $0.0060, ";
        assert!(some.contains(said), "{some}");

        let summary = &mut results.summary;
        summary.unreported = 1;
        (summary.input_tokens, summary.output_tokens) = (0, 0);
        assert_eq!(
            tokens(summary),
            "tokens not known: 1 request ended before saying what was used"
        );
    }

    #[test]
    fn a_cost_under_a_ten_thousandth_of_a_dollar_is_not_shown_as_free() {
        let mut results = results();
        results.summary.cost_usd = Some(0.000_012);

        let text = render(&results, None, true);

        assert!(text.contains(", cost $0.000012, "), "{text}");
    }

    #[test]
    fn equal_reasons_are_said_once_with_their_number() {
        let mut results = results();
        let error = |why: &str| {
            let error = json!({ "kind": "provider", "message": why });
            Some(serde_json::from_value(error).expect("an error"))
        };
        let trials = results.cases.iter_mut().flat_map(|case| &mut case.trials);
        let mut trials: Vec<TrialResult> = trials.map(|trial| trial.clone()).collect();
        trials.extend(trials.clone());
        let whys = ["down", "down", "not sent", "down", "not sent", "odd"];
        for (trial, why) in trials.iter_mut().zip(whys) {
            (trial.error, trial.passed, trial.answer) = (error(why), false, None);
            trial.failures.clear();
        }
        // The last has a reason that no other case has.
        let odd = trials[5].clone();
        results.cases[0].trials = trials[..3].to_vec();
        results.cases[0].passed = 0;
        results.cases[1].trials = vec![trials[3].clone(), trials[4].clone(), odd];
        results.summary.not_judged = 6;

        let text = render(&results, None, false);

        let cases = "\n  ----  refund  not judged\n  ----  cancel  not judged  odd\n\n";
        assert!(text.contains(cases), "{text}");
        let why = "\n6 trials could not be judged\n  3 trials: down\n  2 trials: not sent\n";
        assert!(text.contains(why), "{text}");
    }

    #[test]
    fn a_reason_is_said_once_and_without_what_the_report_has_said() {
        let mut results = results();
        let trials = results.cases.iter_mut().flat_map(|case| &mut case.trials);
        for trial in trials.skip(1) {
            let why = "provider 'local': the connection to the provider failed; check the network";
            let error = ActonAIError::provider_error(why).to_string();
            let error = json!({ "kind": "provider", "message": error });
            trial.error = Some(serde_json::from_value(error).expect("an error"));
            (trial.passed, trial.answer) = (false, None);
            trial.failures.clear();
        }
        results.cases[0].passed = 1;
        results.summary.not_judged = 3;

        let text = render(&results, None, false);

        let cases = "\n  ----  refund  1 of 2 not judged\n  ----  cancel  not judged\n\n";
        assert!(text.contains(cases), "{text}");
        let why = "\n3 trials could not be judged: the connection to the provider failed; check \
                   the network\n";
        assert!(text.contains(why), "{text}");
        assert!(!text.contains("The bar"), "there is none: {text}");
    }

    #[test]
    fn reasons_that_differ_stand_beside_their_cases() {
        let mut results = results();
        for (case, message) in results.cases.iter_mut().zip(["it is down", "it is busy"]) {
            for trial in &mut case.trials {
                let error = json!({ "kind": "provider", "message": message });
                trial.error = Some(serde_json::from_value(error).expect("an error"));
                trial.passed = false;
                trial.failures.clear();
            }
            case.passed = 0;
        }
        results.summary.not_judged = 4;
        let text = render(&results, None, false);
        assert!(
            text.contains("refund  not judged  it is down (+1 more)\n"),
            "{text}"
        );
        assert!(
            text.contains("cancel  not judged  it is busy (+1 more)\n"),
            "{text}"
        );
        assert!(text.contains("\n4 trials could not be judged\n"), "{text}");
    }

    #[test]
    fn a_long_reason_is_cut_after_a_word() {
        assert_eq!(cut("short"), "short");
        let long = "word ".repeat(30);
        assert_eq!(cut(&long), format!("{}...", "word ".repeat(20).trim_end()));
        let long = format!("aa{long}");
        assert_eq!(
            cut(&long),
            format!("aa{}...", "word ".repeat(19).trim_end())
        );
    }

    #[test]
    fn a_long_reason_is_cut() {
        let mut results = results();
        results.cases[1].trials[0].failures = vec!["x".repeat(300).into()];

        let text = render(&results, None, true);

        let line = text
            .lines()
            .find(|line| line.contains("cancel"))
            .expect("the case has a line");
        assert!(line.contains(&format!("{}...", "x".repeat(100))), "{line}");
        assert!(!line.contains(&"x".repeat(101)), "{line}");
    }
}
