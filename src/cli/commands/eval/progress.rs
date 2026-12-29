//! What a person sees while an evaluation runs.

use std::fmt::Write as _;
use std::io::{IsTerminal as _, Write as _};

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use tokio::sync::mpsc;

use crate::accounting::pricing::Usd;
use crate::accounting::{BudgetEvent, BudgetScope};
use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::eval::{
    Evaluation, EvaluationOver, EvaluationStarted, EvaluationWaits, StartEvaluation,
    StopEvaluation, TrialFinished, TrialUnanswered,
};

/// Prints a line as each trial comes in, and hands on the end.
#[acton_actor]
struct Progress {
    /// Where the lines go, unless the command is quiet.
    lines: Option<OutputWriter>,
    over: Option<mpsc::UnboundedSender<EvaluationOver>>,
}

/// Runs `evaluation` to its end. Cancelling `ended` stops it, and what had
/// finished comes back all the same.
pub(super) async fn until_over(
    evaluation: &Evaluation,
    lines: Option<OutputWriter>,
    ended: &CancellationToken,
) -> Result<EvaluationOver, CliError> {
    let unfinished = |why: &dyn std::fmt::Display| {
        CliError::request(format!("the evaluation did not finish: {why}"))
    };
    let (over, mut is_over) = mpsc::unbounded_channel();
    let mut runtime = evaluation.runtime();
    let mut progress = runtime.new_actor_with_name::<Progress>("eval_progress".to_string());
    progress.model.lines = lines;
    progress.model.over = Some(over);
    progress.mutate_on_sync::<TrialFinished>(|actor, ctx| {
        if let Some(lines) = &actor.model.lines {
            let _ = lines.status(&line(ctx.message()));
        }
    });
    progress.act_on_sync::<TrialUnanswered>(|actor, ctx| {
        if let Some(lines) = &actor.model.lines {
            let _ = lines.status(&unanswered(ctx.message()));
        }
    });
    progress.act_on_sync::<EvaluationWaits>(|actor, ctx| {
        if let Some(lines) = &actor.model.lines {
            let _ = lines.status(&waits(ctx.message()));
        }
    });
    progress.act_on_sync::<BudgetEvent>(|actor, ctx| {
        if let (Some(lines), Some(said)) = (&actor.model.lines, of_a_cap(ctx.message())) {
            let _ = lines.status(&said);
        }
    });
    progress.mutate_on_sync::<EvaluationOver>(|actor, ctx| {
        if let Some(over) = actor.model.over.take() {
            let _ = over.send(ctx.message().clone());
        }
    });
    progress.handle().subscribe::<BudgetEvent>().await;
    let progress = progress.start().await;

    let EvaluationStarted { result, .. } = evaluation
        .handle()
        .ask(StartEvaluation::new(&progress))
        .await
        .map_err(|error| unfinished(&error))?;
    result.map_err(|error| unfinished(&error))?;
    let over = tokio::select! {
        over = is_over.recv() => over,
        () = ended.cancelled() => {
            end_the_line();
            evaluation.handle().send(StopEvaluation).await;
            is_over.recv().await
        }
    };
    over.ok_or_else(|| unfinished(&"its job stopped"))
}

/// Begins a new line on a terminal, which has put `^C` where the next one
/// would begin.
pub(super) fn end_the_line() {
    if std::io::stderr().is_terminal() {
        let _ = writeln!(std::io::stderr());
    }
}

/// One finished trial: `[2/6] refund #1: pass (1.2s)`.
pub(super) fn line(finished: &TrialFinished) -> String {
    let result = &finished.result;
    let verdict = match (&result.error, result.passed) {
        (Some(_), _) if result.not_sent => "not sent".to_string(),
        (Some(error), _) => format!("error ({})", error.kind),
        (None, true) => "pass".to_string(),
        (None, false) => "fail".to_string(),
    };
    let mut line = format!(
        "[{}/{}] {} #{}: {verdict}",
        finished.done, finished.of, finished.case, result.trial
    );
    // What was not sent took no time.
    if !result.not_sent {
        let _ = write!(line, " ({})", seconds(result.duration_ms));
    }
    line
}

/// That a trial has no answer yet:
/// `refund #1: still no answer after 60s, given up after 300s`.
pub(super) fn unanswered(told: &TrialUnanswered) -> String {
    format!(
        "{} #{}: still no answer after {}s, given up after {}s",
        told.case,
        told.trial,
        told.after.as_secs(),
        told.limit.as_secs()
    )
}

/// That the evaluation waits for its provider:
/// `'gemma' failed several times in a row, trying again in 30s (1 of 3)`.
pub(super) fn waits(told: &EvaluationWaits) -> String {
    // The breaker's time is a fraction short of the whole seconds it was
    // set to.
    let seconds = told.time.as_millis().div_ceil(1000).max(1);
    let how = if told.wait > 1 {
        "still does not answer"
    } else {
        "failed several times in a row"
    };
    format!(
        "'{}' {how}, trying again in {seconds}s ({} of {})",
        told.provider, told.wait, told.of
    )
}

/// What a person is told of a spending cap. `None` when there is nothing to
/// add: a cap that is passed at once is said to be reached and nothing else.
pub(super) fn of_a_cap(event: &BudgetEvent) -> Option<String> {
    let cap = match event.scope() {
        BudgetScope::Total => "the total cap".to_string(),
        BudgetScope::Provider(name) => format!("the cap on '{name}'"),
        shared => format!("the cap on the {shared}"),
    };
    let dollars = |spent: u64, limit: u64| {
        let of = Usd::from_microusd(limit);
        format!("{} of {of}", Usd::from_microusd(spent))
    };
    let tokens = |spent: u64, limit: u64| format!("{spent} of {limit} tokens");
    let (percent, spent) = match event {
        BudgetEvent::ThresholdCrossed {
            percent_used,
            limit_microusd,
            spent_microusd,
            ..
        } => (
            Some(*percent_used),
            dollars(*spent_microusd, *limit_microusd),
        ),
        BudgetEvent::TokenThresholdCrossed {
            percent_used,
            limit_tokens,
            spent_tokens,
            ..
        } => (Some(*percent_used), tokens(*spent_tokens, *limit_tokens)),
        BudgetEvent::Exceeded {
            limit_microusd,
            spent_microusd,
            ..
        } => (None, dollars(*spent_microusd, *limit_microusd)),
        BudgetEvent::TokensExceeded {
            limit_tokens,
            spent_tokens,
            ..
        } => (None, tokens(*spent_tokens, *limit_tokens)),
        _ => return Some(event.to_string()),
    };
    match percent {
        Some(100..) => None,
        Some(percent) => Some(format!("{percent}% of {cap} is used: {spent}")),
        None => Some(format!("{cap} is reached: {spent}")),
    }
}

/// `1234` as `1.2s`, and less than a tenth of a second as `43ms`.
pub(super) fn seconds(duration_ms: u64) -> String {
    if (1..100).contains(&duration_ms) {
        return format!("{duration_ms}ms");
    }
    format!("{}.{}s", duration_ms / 1000, (duration_ms % 1000) / 100)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::EvalId;

    #[test]
    fn durations_read_in_seconds() {
        assert_eq!(seconds(0), "0.0s");
        assert_eq!(seconds(43), "43ms");
        assert_eq!(seconds(100), "0.1s");
        assert_eq!(seconds(1234), "1.2s");
        assert_eq!(seconds(61_950), "61.9s");
    }

    fn waited(wait: usize) -> EvaluationWaits {
        EvaluationWaits {
            id: EvalId::new(),
            provider: "gemma".to_string(),
            time: std::time::Duration::from_millis(29_950),
            wait,
            of: 3,
        }
    }

    #[test]
    fn only_the_first_wait_says_what_went_before_it() {
        assert_eq!(
            waits(&waited(1)),
            "'gemma' failed several times in a row, trying again in 30s (1 of 3)"
        );
        assert_eq!(
            waits(&waited(2)),
            "'gemma' still does not answer, trying again in 30s (2 of 3)"
        );
    }

    #[test]
    fn a_trial_that_was_not_sent_has_no_time() {
        let result = serde_json::json!({
            "trial": 1, "passed": false, "duration_ms": 10, "not_sent": true,
            "input_tokens": 0, "output_tokens": 0, "cost_microusd": 0,
            "error": { "kind": "provider", "message": "not sent" }
        });
        let mut finished = TrialFinished {
            id: EvalId::new(),
            case: "refund".to_string(),
            result: serde_json::from_value(result).expect("it reads"),
            done: 2,
            of: 6,
        };
        assert_eq!(line(&finished), "[2/6] refund #1: not sent");
        finished.result.not_sent = false;
        assert_eq!(line(&finished), "[2/6] refund #1: error (provider) (10ms)");
    }

    #[test]
    fn a_trial_without_an_answer_says_when_it_is_given_up() {
        let told = TrialUnanswered {
            id: EvalId::new(),
            case: "refund".to_string(),
            trial: 1,
            run: crate::types::TurnId::new(),
            after: std::time::Duration::from_secs(60),
            limit: std::time::Duration::from_secs(300),
        };
        assert_eq!(
            unanswered(&told),
            "refund #1: still no answer after 60s, given up after 300s"
        );
    }

    #[test]
    fn a_cap_is_said_to_be_near_or_reached_and_never_both() {
        let near = |percent_used, spent_tokens| BudgetEvent::TokenThresholdCrossed {
            scope: BudgetScope::Provider("local".to_string()),
            percent_used,
            limit_tokens: 1_000,
            spent_tokens,
        };
        assert_eq!(
            of_a_cap(&near(81, 810)).as_deref(),
            Some("81% of the cap on 'local' is used: 810 of 1000 tokens")
        );
        assert_eq!(of_a_cap(&near(112, 1_120)), None);
        let reached = BudgetEvent::Exceeded {
            scope: BudgetScope::Total,
            limit_microusd: 5_000_000,
            spent_microusd: 5_400_000,
        };
        let said = of_a_cap(&reached).expect("words");
        assert!(
            said.starts_with("the total cap is reached: $5.40"),
            "{said}"
        );
    }
}
