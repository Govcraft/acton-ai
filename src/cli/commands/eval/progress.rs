//! What a person sees while an evaluation runs.

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::*;
use tokio::sync::mpsc;

use crate::cli::error::CliError;
use crate::cli::output::OutputWriter;
use crate::eval::{
    Evaluation, EvaluationOver, EvaluationStarted, StartEvaluation, StopEvaluation, TrialFinished,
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
    progress.mutate_on_sync::<EvaluationOver>(|actor, ctx| {
        if let Some(over) = actor.model.over.take() {
            let _ = over.send(ctx.message().clone());
        }
    });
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
            evaluation.handle().send(StopEvaluation).await;
            is_over.recv().await
        }
    };
    over.ok_or_else(|| unfinished(&"its job stopped"))
}

/// One finished trial: `[2/6] refund #1: pass (1.2s)`.
fn line(finished: &TrialFinished) -> String {
    let result = &finished.result;
    let verdict = match (&result.error, result.passed) {
        (Some(error), _) => format!("error ({})", error.kind),
        (None, true) => "pass".to_string(),
        (None, false) => "fail".to_string(),
    };
    format!(
        "[{}/{}] {} #{}: {verdict} ({})",
        finished.done,
        finished.of,
        finished.case,
        result.trial,
        seconds(result.duration_ms)
    )
}

/// `1234` as `1.2s`.
pub(super) fn seconds(duration_ms: u64) -> String {
    format!("{}.{}s", duration_ms / 1000, (duration_ms % 1000) / 100)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_read_in_seconds() {
        assert_eq!(seconds(0), "0.0s");
        assert_eq!(seconds(1234), "1.2s");
        assert_eq!(seconds(61_950), "61.9s");
    }
}
