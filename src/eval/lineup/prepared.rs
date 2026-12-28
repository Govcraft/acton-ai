//! A line-up that is ready to run.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use runtime::sync::CancellationToken;
use tokio::time::{timeout, Instant};

use super::actor::{self, EndLineup, LineupOver, RanLineup, RunLineup, Running, Seat, Table};
use super::folder::{Folder, TAKEN};
use super::lanes::{lanes, shares, Lane, WhyInTurn};
use super::setup::{folder_names, LineupNotice, LineupSetup};
use super::{LineupError, LineupErrorKind, LineupResults};
use crate::accounting::BudgetStatus;
use crate::eval::copies::{self, Copies, NotCopied};
use crate::eval::evaluation::{bytes, make_room, Evaluation};
use crate::eval::place::Place;
use crate::eval::room::Working;
use crate::eval::setup::{EvalSetup, EvaluationError, EvaluationErrorKind};
use crate::facade::{ActonAI, FinalUsage};
use crate::job::{JobFacts, JobSetup, Out};
use crate::llm::SamplingParams;
use crate::types::{EvalId, LineupId};

/// How long a caller waits for the end: as long as the trials take. A year
/// stands in for "no limit".
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// How long the actor has to stop once nothing of it runs.
const LONGEST_GOODBYE: Duration = Duration::from_secs(1);

/// Several models set up to answer the same cases. No model has been asked
/// anything yet.
///
/// [`run`](Self::run) waits for the end. An actor sends
/// [`StartLineup`](super::StartLineup) to the [`handle`](Self::handle)
/// instead, and hears each candidate and each trial as it goes. One line-up
/// runs once. [Shut it down](Self::shutdown) when it is done with: that
/// stops the jobs and removes the copies of the files.
///
/// - Every candidate runs the same job over the same cases, held to the same
///   bar. No other model stands in for one that fails, whatever `failover`
///   or `fallback_model` say.
/// - Models that would slow each other down, or spend under one cap, run one
///   after another. The others run side by side. [`notices`](Self::notices)
///   says which and why.
/// - Each trial of a job that can change files works in a copy of the
///   repository, so that none finds the work of another.
/// - All of them count on one set of books.
///
/// ```no_run
/// use acton_ai::eval::{Candidate, DatasetFile, EvalSetup, Lineup, LineupError, LineupSetup};
/// use acton_ai::job::JobSetup;
/// use std::time::Duration;
///
/// async fn compare(job: JobSetup, cases: DatasetFile) -> Result<(), LineupError> {
///     let setup = LineupSetup::new(EvalSetup::new(cases).trials(3).out("eval/dec"))
///         .candidate(Candidate::new("gemma").provider("gemma"))
///         .candidate(Candidate::new("luna").provider("luna"));
///     let lineup = Lineup::prepare(job, setup).await?;
///     let over = lineup.run().await?;
///     lineup.shutdown(Duration::from_secs(10)).await;
///
///     if let Some(best) = over.results.best() {
///         println!("{} is shown to be better than the others", best.name);
///     }
///     Ok(())
/// }
/// ```
pub struct Lineup {
    table: Arc<Table>,
    actor: ActorHandle,
    /// In the order they were started: the first holds the books when no
    /// engine does.
    evaluations: Vec<Evaluation>,
    copies: Option<Copies>,
    notices: Vec<LineupNotice>,
    /// Keeps its folder from being tidied away while it works there.
    working: Option<Working>,
    /// The folder the person named.
    out: Option<PathBuf>,
    /// How many bytes the evaluations beside it may take with it, when there
    /// is a limit.
    limit: Option<u64>,
}

impl fmt::Debug for Lineup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lineup")
            .field("id", &self.table.id)
            .field("evaluations", &self.evaluations)
            .finish_non_exhaustive()
    }
}

/// What was settled for one candidate, for whoever shows it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CandidateFacts {
    /// What it is called.
    pub name: String,
    /// Its evaluation, as the messages about its trials name it.
    pub evaluation: EvalId,
    /// What was settled as its job started.
    pub job: JobFacts,
    /// How many of its trials go at once.
    pub at_once: usize,
    /// How many trials it has to run.
    pub trials: usize,
    /// The folder it works in, with its `results.json` and records, when
    /// files are kept. Beside an earlier line-up that is one in the folder
    /// `unfinished`, and the files move out of there once every candidate
    /// has its results.
    pub out: Option<PathBuf>,
}

/// What a line-up used, and what it left behind.
#[derive(Debug)]
#[non_exhaustive]
pub struct LineupUsage {
    /// What all of its candidates used together. For a line-up
    /// [beside](Lineup::prepare_beside) an engine it is the engine's.
    pub usage: FinalUsage,
    /// The folder with copies of the files, when it could not be removed.
    pub copies_left: Option<PathBuf>,
    /// The folders of the older evaluations and line-ups that made room for
    /// this one, when its evaluations were given a
    /// [limit](EvalSetup::with_limit_mb). A folder is still there when
    /// something else was in it.
    pub removed: Vec<PathBuf>,
}

/// What is started so far, to be taken down again when a start fails.
#[derive(Default)]
struct Begun {
    evaluations: Vec<Evaluation>,
    copies: Option<Copies>,
}

impl Begun {
    /// Takes all of it down, and returns the folder with copies when that is
    /// left.
    async fn end(self) -> Option<PathBuf> {
        for evaluation in self.evaluations.into_iter().rev() {
            let _usage = evaluation.shutdown(LONGEST_GOODBYE).await;
        }
        removed(self.copies).await
    }
}

/// Removes `copies`, and returns their folder when it is still there.
async fn removed(copies: Option<Copies>) -> Option<PathBuf> {
    copies?.remove().await
}

impl Lineup {
    /// Starts the job once for each candidate and looks for whatever would
    /// be wrong with every trial, before any of them is paid for.
    ///
    /// The job is the line-up's alone. What `job` says holds for every
    /// candidate, and what a candidate says itself comes first. An MCP
    /// server of the job's is started once for each.
    ///
    /// # Errors
    ///
    /// [`LineupErrorKind`] says what is in the way, and with which
    /// candidate. Nothing is left running then.
    pub async fn prepare(job: JobSetup, setup: LineupSetup) -> Result<Self, LineupError> {
        Self::preparing(job, setup, None).await
    }

    /// The same beside an engine the program has already, on that engine's
    /// books and under its spending caps. See
    /// [`Job::start_beside`](crate::job::Job::start_beside).
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub async fn prepare_beside(
        job: JobSetup,
        setup: LineupSetup,
        engine: &ActonAI,
    ) -> Result<Self, LineupError> {
        Self::preparing(job, setup, Some(engine)).await
    }

    async fn preparing(
        job: JobSetup,
        setup: LineupSetup,
        engine: Option<&ActonAI>,
    ) -> Result<Self, LineupError> {
        let mut begun = Begun::default();
        let limit = bytes(setup.eval.limit_mb);
        let out = setup.eval.out.clone();
        let working = Working::at(out.clone()).await;
        // On the heap: starting a job is a large future, and a caller's
        // stack may be small.
        let starting = Box::pin(Self::starting(&mut begun, job, setup, engine));
        match starting.await {
            Ok((table, actor, notices)) => Ok(Self {
                table,
                actor,
                evaluations: begun.evaluations,
                copies: begun.copies,
                notices,
                working,
                out,
                limit,
            }),
            Err(kind) => Err(LineupError {
                kind,
                copies_left: begun.end().await,
            }),
        }
    }

    async fn starting(
        begun: &mut Begun,
        job: JobSetup,
        setup: LineupSetup,
        engine: Option<&ActonAI>,
    ) -> Result<(Arc<Table>, ActorHandle, Vec<LineupNotice>), LineupErrorKind> {
        let LineupSetup { eval, candidates } = setup;
        if candidates.is_empty() {
            return Err(LineupErrorKind::Empty);
        }
        for (at, candidate) in candidates.iter().enumerate() {
            if candidates[..at].iter().any(|it| it.name == candidate.name) {
                let name = candidate.name.clone();
                return Err(LineupErrorKind::SameName { name });
            }
        }
        let for_all = |why: EvaluationError| LineupErrorKind::Setup(Box::new(why));
        eval.check().map_err(|kind| for_all(kind.into()))?;
        let workspace = copies::to_copy(&job).await.map_err(|why| match why {
            NotCopied::Job(error) => for_all(error.into()),
            NotCopied::NotInGit(workspace) => LineupErrorKind::NotInGit { workspace },
            NotCopied::LeftOutByGit(workspace) => LineupErrorKind::LeftOutByGit { workspace },
        })?;
        if let Some(workspace) = workspace {
            let copies = Copies::of(&workspace).await;
            begun.copies = Some(copies.map_err(|why| LineupErrorKind::NoCopy { why })?);
        }
        let snapshot = begun.copies.as_ref().map(Copies::snapshot);
        // A model on this machine or this network has one trial at a time.
        let eval = EvalSetup {
            alone_on_a_machine: true,
            ..eval
        };

        let folders = folder_names(&candidates, &TAKEN);
        let (place, left_over) = match eval.out.clone() {
            None => (None, None),
            Some(out) => {
                let looking = tokio::task::spawn_blocking(move || {
                    let folder = Folder::look(out);
                    let left_over = folder.left_over();
                    (Some(folder), left_over)
                });
                looking.await.map_err(|error| {
                    let path = eval.out.clone().unwrap_or_default();
                    let why = error.to_string();
                    for_all(EvaluationErrorKind::NoFolder { path, why }.into())
                })?
            }
        };
        let mut seats: Vec<Seat> = Vec::with_capacity(candidates.len());
        let mut asks: Vec<Asked> = Vec::with_capacity(candidates.len());
        for (candidate, folder) in candidates.into_iter().zip(folders) {
            // The room is made once, for the line-up as a whole.
            let mut eval = eval.clone().with_limit_mb(0);
            if let Some(place) = &place {
                eval = eval.out(place.of_model(&folder));
            }
            let job = job
                .clone()
                .further_overriding(candidate.over)
                .no_stand_ins();
            // The first holds the books for the others, and counts how often
            // a provider failed for all of them. It stops last.
            let first = begun.evaluations.first();
            let first = first.map(|first| first.plan().job.engine());
            let job = job.sharing_outages(first);
            let books = engine.or(first);
            let books = books.cloned();
            let evaluation = Box::pin(Evaluation::starting(job, eval, books.as_ref(), snapshot))
                .await
                .map_err(|why| LineupErrorKind::Candidate {
                    name: candidate.name.clone(),
                    why: Box::new(why),
                })?;
            let (facts, plan) = (evaluation.facts(), Arc::clone(evaluation.plan()));
            seats.push(Seat {
                name: candidate.name.clone(),
                folder,
                evaluation: evaluation.handle().clone(),
                plan: Arc::clone(&plan),
            });
            begun.evaluations.push(evaluation);
            let asked = Asked {
                provider: facts.provider,
                sampling: facts.sampling,
                most_tokens: plan.job.answer_limit(),
            };
            if let Some(before) = asks.iter().position(|before| *before == asked) {
                return Err(LineupErrorKind::SameCandidate {
                    one: seats[before].name.clone(),
                    other: candidate.name,
                });
            }
            asks.push(asked);
        }

        let caps = match begun.evaluations.first() {
            Some(first) => caps_on(engine.unwrap_or(first.plan().job.engine())).await,
            None => None,
        };
        let lanes = lanes(&shared_by(&begun.evaluations, caps.as_ref()));
        let copies = begun.copies.as_ref();
        let mut notices = notices(&begun.evaluations, &seats, &lanes, &eval, copies, &job);
        notices.extend(left_over.map(|folder| LineupNotice::LeftOver { folder }));
        let table = Arc::new(Table {
            id: LineupId::new(),
            seats,
            lanes: lanes.into_iter().map(|lane| lane.candidates).collect(),
            folder: place,
        });
        let mut runtime = match begun.evaluations.first() {
            Some(first) => first.runtime(),
            None => return Err(LineupErrorKind::Empty),
        };
        let mut actor = runtime.new_actor_with_name::<Running>("lineup".to_string());
        actor::configure(&mut actor, &table);
        Ok((table, actor.start().await, notices))
    }

    /// Its ID, as its messages and its results name it.
    #[must_use]
    pub fn id(&self) -> &LineupId {
        &self.table.id
    }

    /// What was settled for each candidate, in the order they were given.
    #[must_use]
    pub fn candidates(&self) -> Vec<CandidateFacts> {
        let seats = self.table.seats.iter();
        seats
            .map(|seat| CandidateFacts {
                name: seat.name.clone(),
                evaluation: seat.plan.id.clone(),
                job: seat.plan.job.facts(),
                at_once: seat.plan.at_once,
                trials: seat.plan.planned(),
                out: seat.plan.place.as_ref().map(Place::folder),
            })
            .collect()
    }

    /// What a person should know before the trials are paid for.
    #[must_use]
    pub fn notices(&self) -> &[LineupNotice] {
        &self.notices
    }

    /// How many trials there are to run, over all candidates.
    #[must_use]
    pub fn trials(&self) -> usize {
        self.table.planned()
    }

    /// The runtime of its first job, for an actor of the command that
    /// listens.
    pub(crate) fn runtime(&self) -> ActorRuntime {
        self.evaluations[0].runtime()
    }

    /// The actor that takes [`StartLineup`](super::StartLineup),
    /// [`StopLineup`](super::StopLineup) and
    /// [`ReadLineup`](super::ReadLineup).
    #[must_use]
    pub const fn handle(&self) -> &ActorHandle {
        &self.actor
    }

    /// Runs every candidate and returns what they came to. A candidate
    /// without a result is in the [results](LineupOver::results) and is no
    /// error.
    ///
    /// Dropping the future stops the trials.
    ///
    /// # Errors
    ///
    /// When it was [started before](LineupErrorKind::StartedAlready) or has
    /// [stopped](LineupErrorKind::Stopped).
    pub async fn run(&self) -> Result<LineupOver, LineupError> {
        let stop = CancellationToken::new();
        let _stops_when_dropped = Out(stop.clone());
        let asked = self.actor.ask_with_timeout(RunLineup { stop }, PATIENCE);
        match asked.await {
            Ok(RanLineup { result }) => result.map(|over| *over),
            Err(error) => {
                tracing::debug!(%error, "the line-up did not answer");
                Err(LineupErrorKind::Stopped.into())
            }
        }
    }

    /// Stops the trials that run, waits for whoever listens to be told,
    /// stops the jobs, removes the copies of the files and makes room for the
    /// next one, when there is a [limit](EvalSetup::with_limit_mb).
    ///
    /// It takes about `limit` at the most, and then the time it takes to
    /// remove files. `usage.settled` says whether everything was over
    /// by then.
    pub async fn shutdown(self, limit: Duration) -> LineupUsage {
        let until = Instant::now() + limit;
        let left = || until.saturating_duration_since(Instant::now());
        let ended = self.actor.ask_with_timeout(EndLineup, limit).await;
        if let Err(error) = &ended {
            tracing::warn!(%error, id = %self.table.id, "not every candidate was over");
        }
        match timeout(left().min(LONGEST_GOODBYE), self.actor.stop()).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::debug!(%error, "the actor of a line-up"),
            Err(_) => tracing::debug!("a line-up was left to its runtime to stop"),
        }
        // The first last: it can hold the books of the others.
        let mut settled = ended.is_ok();
        let mut evaluations = self.evaluations.into_iter();
        let first = evaluations.next();
        for evaluation in evaluations.rev() {
            settled &= evaluation.shutdown(left()).await.usage.settled;
        }
        let mut usage = match first {
            Some(first) => first.shutdown(left()).await.usage,
            // There is always one: a line-up of none is refused.
            None => FinalUsage {
                usage: None,
                settled: true,
                stopped: Ok(()),
            },
        };
        usage.settled &= settled;
        let copies_left = removed(self.copies).await;
        // Nothing writes there any more.
        drop(self.working);
        LineupUsage {
            usage,
            copies_left,
            removed: make_room(self.out, self.limit).await,
        }
    }
}

/// Whom a candidate asks, and with what.
#[derive(PartialEq)]
struct Asked {
    provider: String,
    sampling: SamplingParams,
    most_tokens: Option<u32>,
}

/// The spending caps that `books` holds, when it holds any.
async fn caps_on(books: &ActonAI) -> Option<BudgetStatus> {
    books.usage().await.ok()?.budget
}

/// What each of `evaluations` could have in common with another.
fn shared_by(evaluations: &[Evaluation], caps: Option<&BudgetStatus>) -> Vec<Vec<WhyInTurn>> {
    let each = evaluations.iter().map(|evaluation| {
        let ai = evaluation.plan().job.engine();
        let name = evaluation.facts().provider;
        let has_price = ai.limits().pricing.get(&name).is_some();
        let info = ai.provider_info(&name);
        info.map(|info| shares(&info, has_price, caps))
            .unwrap_or_default()
    });
    each.collect()
}

/// What a person should know of a line-up before its trials are paid for.
fn notices(
    evaluations: &[Evaluation],
    seats: &[Seat],
    lanes: &[Lane],
    eval: &EvalSetup,
    copies: Option<&Copies>,
    job: &JobSetup,
) -> Vec<LineupNotice> {
    let of_the_cases = evaluations.first().map(Evaluation::notices);
    let mut notices: Vec<LineupNotice> = of_the_cases
        .into_iter()
        .flatten()
        .map(LineupNotice::Cases)
        .collect();
    let cases = eval.dataset.dataset.cases.len();
    let needed = LineupResults::cases_needed(evaluations.len());
    if evaluations.len() > 1 && cases < needed {
        notices.push(LineupNotice::TooFewCases { cases, needed });
    }
    let named = |places: &[usize]| places.iter().map(|at| seats[*at].name.clone()).collect();
    for lane in lanes.iter().filter(|lane| lane.candidates.len() > 1) {
        notices.push(LineupNotice::InTurn {
            candidates: named(&lane.candidates),
            why: lane.why.clone(),
        });
    }
    let slowed: Vec<usize> = (0..seats.len())
        .filter(|at| seats[*at].plan.at_once < eval.at_once)
        .collect();
    if !slowed.is_empty() {
        notices.push(LineupNotice::OneTrialAtATime {
            candidates: named(&slowed),
        });
    }
    if let Some(copies) = copies {
        let room = copies.room();
        notices.push(LineupNotice::WorkInCopies {
            each: room.files,
            shared: room.history,
        });
        let (servers, folders) = job.reaches_besides();
        if !(servers.is_empty() && folders.is_empty()) {
            notices.push(LineupNotice::NotCopied { servers, folders });
        }
    }
    notices
}
