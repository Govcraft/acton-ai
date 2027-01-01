//! One trial: one case given to the job once, and its answer checked.
//!
//! A trial is the run `run-job` would have made for the same input. It
//! keeps the same record, so a trial that fails can be read the way any
//! other run is.

use std::fmt;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use acton_reactive::prelude::runtime::sync::CancellationToken;
use acton_reactive::prelude::ActorHandle;
use futures::FutureExt as _;
use tokio::time::timeout;

use super::compare::Baseline;
use super::copies::{judging_in, Snapshot};
use super::failure::{held_against, TrialFailure};
use super::grader::{Graded, Grader};
use super::place::Place;
use super::results::{DatasetInfo, Scored, TrialError, TrialResult};
use super::verdict::Bar;
use crate::again::bench::Trial;
use crate::again::files::FilesCopy;
use crate::case::{Case, Observed, Said};
use crate::config::scrub::scrub_extra_body;
use crate::error::{ActonAIError, FailureClass};
use crate::job::{Job, JobAnswer, JobEnding, JobInput};
use crate::llm::SamplingParams;
use crate::prompt::Watched;
use crate::record::{AnsweredBy, RunRecord, TurnReceipt};
use crate::secrets::Secrets;
use crate::stream::CollectedResponse;
use crate::types::{EvalId, TurnId};

/// The folder beside `results.json` that holds one record per trial.
pub(super) const RECORDS_DIR: &str = "records";

/// How long after a grader's failure the word that ends the evaluation may
/// still be on its way. Both can come from one stop.
const LONGEST_NEWS: Duration = Duration::from_millis(50);

/// How long a request has no answer before the evaluation says so.
const LONG_SILENCE: Duration = Duration::from_secs(60);

/// How long the job of one trial has to stop once that trial is over.
const LONGEST_GOODBYE: Duration = Duration::from_secs(5);

/// Everything the trials of one evaluation share. It is settled before the
/// first of them and never changes.
pub(super) struct Plan {
    pub(super) id: EvalId,
    /// The job, set up once. With a [snapshot](Self::snapshot) it runs no
    /// trial itself: each has a job of its own that goes by the same.
    pub(super) job: Job,
    /// The files every trial starts from, when each works in a copy.
    pub(super) snapshot: Option<Arc<Snapshot>>,
    pub(super) cases: Vec<Case>,
    pub(super) dataset: DatasetInfo,
    pub(super) trials: usize,
    pub(super) at_once: usize,
    /// How often in a row it waits for a provider that is left alone.
    pub(super) waits: usize,
    /// Where the files go, when they are kept.
    pub(super) place: Option<Place>,
    pub(super) grader: Option<Grader>,
    pub(super) baseline: Option<Baseline>,
    pub(super) bar: Bar,
    /// The keys as they were at the start. A long evaluation renews its
    /// sign-in on the way.
    pub(super) keys_at_start: Secrets,
}

/// What runs a trial, what judges it and who hears of it.
#[derive(Clone, Copy)]
struct By<'a> {
    job: &'a Job,
    grader: Option<&'a Grader>,
    evaluation: &'a ActorHandle,
}

// Not derived: the cases may hold what a person said.
impl fmt::Debug for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plan")
            .field("id", &self.id)
            .field("job", &self.job)
            .field("trials", &self.planned())
            .finish_non_exhaustive()
    }
}

/// How a trial came home.
#[derive(Debug, Clone)]
pub(super) enum Home {
    /// Its run is over, whether or not that went well.
    Scored(Box<Scored>),
    /// Its first request was refused, because the provider is left alone for
    /// this long. Nothing ran, so it can be made again as if it had not been.
    NotSent {
        after: Duration,
        /// What it comes to when it is not made again.
        scored: Box<Scored>,
    },
    /// No connection to the provider could be made for its first request.
    /// Nothing ran here either.
    NotConnected {
        /// What it comes to when it is not made again.
        scored: Box<Scored>,
    },
    /// The provider works and refused what the trial asked of it.
    Refused(Box<Scored>),
    /// The end of the evaluation kept it from finishing.
    Stopped,
    /// A spending cap ended it, which says nothing about the answers and
    /// would end the trials after it too.
    Capped(ActonAIError),
}

/// What a run of `case` is given.
pub(super) fn input_of(case: &Case) -> JobInput {
    let mut input = case
        .input
        .as_ref()
        .map_or_else(JobInput::new, JobInput::text);
    for (name, value) in &case.params {
        input = input.param(name, value);
    }
    // A case made from a turn of a chat goes on from what was said before
    // it. The system prompt is still the job's.
    input
        .said_before(case.history.iter().map(Said::to_message))
        .knowing(case.known_files.clone())
}

/// `sampling` as results hold it: with any credentials in the provider's own
/// request fields taken out.
pub(super) fn sampling_asked_for(sampling: &SamplingParams) -> serde_json::Value {
    if sampling.is_empty() {
        return serde_json::Value::Null;
    }
    let sampling = SamplingParams {
        extra_body: scrub_extra_body(&sampling.extra_body),
        ..sampling.clone()
    };
    serde_json::to_value(sampling).unwrap_or_default()
}

impl Plan {
    /// How many trials there are to run.
    pub(super) const fn planned(&self) -> usize {
        self.cases.len().saturating_mul(self.trials)
    }

    /// How many failures in a row have the provider left alone. 0 when it
    /// never is.
    ///
    /// A trial for which no connection could be made is made again at once as
    /// often, and as many trials that were refused end an evaluation without
    /// an answer.
    pub(super) fn failures_borne(&self) -> usize {
        let engine = self.job.engine();
        let provider = engine.inner.roster.get(&self.job.facts().provider);
        let breaker = provider.map(|it| it.facts.breaker);
        breaker.filter(|it| it.enabled).map_or(0, |it| {
            usize::try_from(it.failure_threshold).unwrap_or(usize::MAX)
        })
    }

    /// Whether the provider answered an evaluation that counts its failures
    /// together with this one, such as that of an earlier model.
    pub(super) fn is_known_to_answer(&self) -> bool {
        let outages = self.job.engine().inner.outages.as_ref();
        outages.is_some_and(|it| it.has_answered(&self.job.facts().provider))
    }

    /// Forgets what the models before this one failed with, unless the
    /// provider answered one of them. Their names or settings may have been
    /// wrong, which says nothing of this model.
    pub(super) async fn begins_afresh(&self) {
        if let Some(outages) = &self.job.engine().inner.outages {
            outages.begin_afresh(&self.job.facts().provider).await;
        }
    }

    /// The cases' IDs, in the dataset's order.
    pub(super) fn ids(&self) -> Vec<String> {
        self.cases.iter().map(|case| case.id.clone()).collect()
    }

    /// The sampling settings the job was started with, as results hold them.
    pub(super) fn sampling_asked_for(&self) -> serde_json::Value {
        sampling_asked_for(&self.job.facts().sampling)
    }

    /// Where a trial's record goes, relative to the results. Numbered by the
    /// case's place in the dataset, so a listing reads in dataset order and
    /// two ids that differ only in punctuation cannot collide.
    fn record_name(&self, trial: Trial) -> Option<String> {
        self.place.as_ref()?;
        let id: String = self.cases[trial.case]
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(64)
            .collect();
        Some(format!(
            "{RECORDS_DIR}/{:04}-{id}-t{}.json",
            trial.case + 1,
            trial.number
        ))
    }

    /// The file a trial's record is written to, as the trial goes.
    pub(super) fn record_file(&self, trial: Trial) -> Option<PathBuf> {
        let name = self.record_name(trial)?;
        Some(self.place.as_ref()?.record_file(&name))
    }

    /// The keys that nothing that leaves the evaluation may hold.
    pub(super) async fn keys(&self) -> Secrets {
        let now = self.job.engine().secrets().await;
        self.keys_at_start.and(now.to_vec())
    }

    /// Makes one trial under the turn ID `run`, and takes the keys out of
    /// what it came to.
    ///
    /// `evaluation` is told when a request of it has no answer for long.
    pub(super) async fn run(
        &self,
        trial: Trial,
        run: TurnId,
        evaluation: &ActorHandle,
        stop: &CancellationToken,
    ) -> Home {
        let mut home = match &self.snapshot {
            Some(snapshot) => {
                self.score_in_a_copy(snapshot, trial, run, evaluation, stop)
                    .await
            }
            None => {
                let by = By {
                    job: &self.job,
                    grader: self.grader.as_ref(),
                    evaluation,
                };
                self.score(by, trial, run, stop).await
            }
        };
        if let Home::Scored(scored)
        | Home::Refused(scored)
        | Home::NotSent { scored, .. }
        | Home::NotConnected { scored } = &mut home
        {
            without_keys(&mut scored.result, &self.keys().await);
        }
        home
    }

    /// Runs one trial in a copy of `snapshot`, which is removed after it.
    async fn score_in_a_copy(
        &self,
        snapshot: &Snapshot,
        trial: Trial,
        run: TurnId,
        evaluation: &ActorHandle,
        stop: &CancellationToken,
    ) -> Home {
        let copy = match snapshot.for_a_trial().await {
            Ok(copy) => copy,
            Err(why) => {
                let why = format!("the files could not be copied: {why}");
                return errored(trial, FailureClass::Configuration, why, 0);
            }
        };
        let home = self.score_there(&copy, trial, run, evaluation, stop).await;
        // What is left of it goes with the snapshot, and is named then if it
        // can't.
        let _left = copy.remove().await;
        home
    }

    /// Runs one trial with a job of its own in `copy`.
    async fn score_there(
        &self,
        copy: &FilesCopy,
        trial: Trial,
        run: TurnId,
        evaluation: &ActorHandle,
        stop: &CancellationToken,
    ) -> Home {
        if stop.is_cancelled() {
            return Home::Stopped;
        }
        let job = match self.job.once_more_in(copy.workspace()).await {
            Ok(job) => job,
            Err(_) if stop.is_cancelled() => return Home::Stopped,
            Err(error) => return errored(trial, error.class(), error.to_string(), 0),
        };
        let grader = match &self.grader {
            Some(grader) => Some(judging_in(grader, copy).await),
            None => None,
        };
        let by = By {
            job: &job,
            grader: grader.as_ref(),
            evaluation,
        };
        let scoring = self.score(by, trial, run, stop);
        // One that panics leaves a job to stop and a copy to remove too.
        let home = AssertUnwindSafe(scoring).catch_unwind().await;
        let _on_the_books_of_all = job.shutdown(LONGEST_GOODBYE).await;
        home.unwrap_or_else(|_| lost(trial))
    }

    /// Runs one trial and checks its answer.
    async fn score(&self, by: By<'_>, trial: Trial, run: TurnId, stop: &CancellationToken) -> Home {
        let case = &self.cases[trial.case];
        let started = Instant::now();
        let record_file = self.record_file(trial);

        let collector = &by.job.engine().inner.stream_collector;
        let to = by.evaluation.clone();
        let watched = Watched::begins(collector, run.clone(), to, LONG_SILENCE).await;
        let mut input = input_of(case).trial(&case.id, trial.number).named(run);
        if let Some(file) = &record_file {
            // Written as the trial goes, as a `run-job` record is: an
            // evaluation that is stopped leaves the trials it was in.
            input = input.record_to(file);
        }
        let ran = by.job.run_until(input, stop).await;
        drop(watched);
        let ran = match ran {
            Ok(ran) => ran,
            Err(_) if stop.is_cancelled() => return Home::Stopped,
            Err(error) => {
                return errored(trial, error.class(), error.to_string(), millis(started));
            }
        };

        let mut result = TrialResult::began(trial.number);
        result.duration_ms = millis(started);
        if let Some(record) = &ran.record {
            result.record = ran.files.record.and(self.record_name(trial));
            result.input_tokens = record.usage.input_tokens;
            result.cache_read_tokens = record.usage.cache_read_tokens;
            result.cache_creation_tokens = record.usage.cache_creation_tokens;
            result.output_tokens = record.usage.output_tokens;
            result.cost_microusd = ran.cost_microusd;
            let receipt = TurnReceipt::of(&ran.run, record);
            result.unreported = receipt.unreported;
            result.at_least_microusd = receipt
                .at_least_microusd
                .filter(|_| ran.cost_microusd.is_none() && receipt.unreported > 0);
            result.tool_calls = ran.tool_calls;
            result.answered_by = AnsweredBy::all_in(record);
            result.history_shortened = ran.history_shortened;
        }
        let response = ran.response.as_ref();
        result.cut_off = response.is_some_and(CollectedResponse::is_truncated);

        match (ran.ending, ran.record, ran.record_error) {
            (JobEnding::Failed(error), ..) if error.cap_setting().is_some() => {
                return Home::Capped(error);
            }
            (JobEnding::Failed(error), ..) if error.left_alone_for().is_some() => {
                result.error = Some(TrialError::of(error.class(), error.to_string()));
                let scored = Box::new(Scored {
                    case: trial.case,
                    result: result.never_sent(),
                });
                let after = error.left_alone_for().unwrap_or_default();
                return Home::NotSent { after, scored };
            }
            (JobEnding::Failed(error), ..) if error.had_no_connection() => {
                result.error = Some(TrialError::of(error.class(), error.to_string()));
                let case = trial.case;
                let scored = Box::new(Scored { case, result });
                return Home::NotConnected { scored };
            }
            (JobEnding::Failed(error), ..) => {
                result.error = Some(TrialError::of(error.class(), error.to_string()));
                if error.was_refused() {
                    let case = trial.case;
                    return Home::Refused(Box::new(Scored { case, result }));
                }
            }
            (JobEnding::Stopped, ..) if stop.is_cancelled() => return Home::Stopped,
            (JobEnding::Stopped, ..) => {
                let error = ActonAIError::turn_cancelled();
                result.error = Some(TrialError::of(error.class(), error.to_string()));
            }
            (JobEnding::Answered(answer), Some(record), None) => {
                let judging = self.judge(by, trial, &answer, record, record_file, stop);
                let judged = tokio::select! {
                    biased;
                    () = stop.cancelled() => return Home::Stopped,
                    judged = judging => judged,
                };
                match judged {
                    Ok(failures) => {
                        result.passed = failures.is_empty();
                        result.failures = failures;
                    }
                    Err(error) => result.error = Some(error),
                }
                result.answer = Some(answer.text().into_owned());
            }
            // Without its record a run cannot be checked for the tools it
            // called, and a trial nobody can read back is not a pass.
            (JobEnding::Answered(_), _, unread) => {
                let why = unread.unwrap_or_else(|| "the run left no record".to_string());
                result.error = Some(TrialError::of(FailureClass::Configuration, why));
            }
        }
        Home::Scored(Box::new(Scored {
            case: trial.case,
            result,
        }))
    }

    /// Every way a finished run's answer falls short of its case. `Err`
    /// says why it could not be judged.
    async fn judge(
        &self,
        by: By<'_>,
        trial: Trial,
        answer: &JobAnswer,
        record: RunRecord,
        record_file: Option<PathBuf>,
        stop: &CancellationToken,
    ) -> Result<Vec<TrialFailure>, TrialError> {
        let text = answer.text();
        let record = Arc::new(record);
        let seen = Observed::new(&text)
            .with_value(answer.value())
            .with_tool_calls(&record.tool_calls);
        let graded = Graded::new(self.cases[trial.case].clone(), trial.number, &*text)
            .with_record(Arc::clone(&record))
            .kept_at(record_file)
            .worked_in(by.job.facts().workspace);
        let judged = held_against(graded, &seen, by.grader).await;
        let met = judged.as_ref().is_ok_and(Vec::is_empty);
        if by.grader.is_some() && !met {
            // What stops a program can stop its grader as well, and what
            // that says then is no verdict. Its end can be seen before the
            // word to stop is.
            let _ = timeout(LONGEST_NEWS, stop.cancelled()).await;
        }
        judged
    }
}

/// A trial that broke instead of finishing.
pub(super) fn lost(trial: Trial) -> Home {
    let why = "the trial stopped unexpectedly; see the log";
    errored(trial, FailureClass::Runtime, why.to_string(), 0)
}

/// A trial that has no answer.
fn errored(trial: Trial, class: FailureClass, why: String, duration_ms: u64) -> Home {
    let mut result = TrialResult::began(trial.number);
    result.error = Some(TrialError::of(class, why));
    result.duration_ms = duration_ms;
    Home::Scored(Box::new(Scored {
        case: trial.case,
        result,
    }))
}

/// Takes `keys` out of every text of `result` that a model, a grader or a
/// provider wrote.
fn without_keys(result: &mut TrialResult, keys: &Secrets) {
    let clean = |text: &mut String| {
        if let Some(cleaned) = keys.taken_out_of(text) {
            *text = cleaned;
        }
    };
    if let Some(answer) = &mut result.answer {
        clean(answer);
    }
    if let Some(error) = &mut result.error {
        clean(&mut error.message);
    }
    for failure in &mut result.failures {
        if let Some(cleaned) = keys.taken_out_of(&failure.to_string()) {
            *failure = TrialFailure::Said(cleaned);
        }
    }
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::CheckFailure;

    #[test]
    fn a_key_is_in_nothing_that_leaves_a_trial() {
        let key = "sk-made-up-0123456789";
        let mut result = TrialResult::began(1);
        result.answer = Some(format!("the key is {key}"));
        result.error = Some(TrialError::of(FailureClass::Runtime, format!("no {key}")));
        let missing = CheckFailure::Missing("5 days".to_string());
        result.failures = vec![
            TrialFailure::Said(format!("it says {key}")),
            TrialFailure::Check(missing.clone()),
        ];

        without_keys(&mut result, &Secrets::new([key]));

        assert!(!format!("{result:?}").contains(key), "{result:?}");
        // What holds none is left as it was.
        assert_eq!(result.failures[1], TrialFailure::Check(missing));
        assert!(result.answer.expect("one").starts_with("the key is ["));
    }
}
