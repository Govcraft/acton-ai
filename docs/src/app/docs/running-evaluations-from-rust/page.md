---
title: Running Evaluations from Rust
---

A program can run a job over a dataset and hold the answers to a bar, as `acton-ai eval` does. `acton_ai::eval` runs the trials, grades them, compares them with an earlier run and writes the same `results.json`. It needs Acton AI 0.45.0 or later.

See [Running Jobs from Rust](/docs/running-jobs-from-rust) for how a program sets up a job, and the [CLI guide](https://github.com/Govcraft/acton-ai/blob/main/docs/reference/cli.md#evaluate-a-job) for what a dataset holds.

## Run a dataset

```rust
use std::path::Path;
use std::time::Duration;

use acton_ai::eval::{DatasetFile, EvalSetup, Evaluation};
use acton_ai::job::JobSetup;

async fn evaluate() -> Result<bool, Box<dyn std::error::Error>> {
    let file = Path::new("/work/acton-ai.toml");
    let config = acton_ai::config::from_path(file)?;
    let job = JobSetup::new(config, "support", "/work/project").settings_file(file);

    let dataset = DatasetFile::read(Path::new("cases.jsonl"))?;
    let setup = EvalSetup::new(dataset)
        .trials(3)
        .at_once(4)
        .out("eval/main");

    let evaluation = Evaluation::prepare(job, setup).await?;
    let over = evaluation.run().await?;
    evaluation.shutdown(Duration::from_secs(10)).await.usage.stopped?;

    for reason in &over.results.verdict.reasons {
        println!("{reason}");
    }
    Ok(over.results.verdict.passed)
}
```

The program has to call `run_if_sandbox_child()` first in `main`, as for any job.

`prepare` starts the job and looks for what would be wrong with every trial. It asks no model anything. You get an error for a case that checks nothing when there is no grader, a case without an input, a baseline that shares no case, and a job that can't run as it was written.

`run` returns when every trial is over. A missed bar is no error: it is in `results.verdict`. One `Evaluation` runs once.

## Say what counts as good enough

| Setting | What it does |
| --- | --- |
| `trials(3)` | Runs each case three times |
| `at_once(4)` | Lets four trials go at once. They share a folder, unless each has a copy. Near a spending cap they wait for each other |
| `grader(…)` | Judges each answer after its case's own checks |
| `baseline(…)` | Compares with an earlier run, case by case |
| `bar(…)` | The lowest pass rate, and how far it may fall from the baseline |
| `out("eval/main")` | Writes `results.json` and one record per trial into this folder |
| `in_a_copy()` | Gives each trial of a job that can change files a fresh copy of its git repository. See below |
| `waits(3)` | How often in a row it waits for a provider that is down. 3 unless you set it, and 0 waits for none. See below |
| `with_limit_mb(500)` | Keeps the folder that holds `out` within 500 MB. Off unless you set it. See below |

A provider that failed several times in a row is left alone for a while, usually 30 seconds. A trial that meets this with its first request sent nothing, so it goes back in line and no other begins. After that while one trial goes out, and the others follow once the provider has answered it. The count of waits then starts again. After the last wait the trials that are left are not made: their results have `not_sent`, and `summary.not_sent` counts them. Their `error` is the failure that the outage began with, and its `waits` says how often the evaluation had waited in vain. A provider that has not answered a trial yet, nor one of an earlier model of the line-up, is not waited for: its address or the name of the model is as likely to be wrong. The trials that are left are then given up at once, without an `EvaluationWaits`. The same happens when a model answered none and as many trials in a row were refused, for a wrong name or key, whatever an earlier model got. The next model of a line-up begins without the failures of those before it, as long as none was answered. A trial whose request went out and failed is not made again. When requests fail in that way with no more trials left than it takes failures, usually five, nothing is waited out: each of those trials goes out and fails. A trial for which no connection could be made is different: it sent nothing, so once the provider has answered a trial of this evaluation it goes back in line as well. It goes out again at once, as often as it takes failures, and then after the wait. Trials that work in copies, and the models of a line-up that ask the same provider, count its failures together, though each has a runtime of its own.

`with_limit_mb` is for a program that gives each evaluation a new folder inside one folder for all of them. When they take more than the limit together, `shutdown` deletes the oldest evaluations and line-ups there, and `removed` names their folders. Results with only a part of their trials go first. The newest complete results of each job, and those they were compared with, go last. The evaluation that just ended stays whatever its size, and so does one that still runs, in this program or another. A line-up goes as a whole or not at all. Files that no evaluation wrote stay.

With `in_a_copy()` all trials start from the files as they were when the evaluation was prepared, and none sees what another did. They share only the files that hold git's history, which git never changes once they are written, and nothing with the original. Each has a runtime and MCP servers of its own, on one set of books and under one `requests_per_minute`. The copy goes once its answer was judged. `shutdown` removes everything, and `copy_left` names the folder if it could not. Outside a git repository a job that can change files is refused.

Without a bar every trial has to pass. With a baseline and no bar, the pass rate may not fall.

A grader is a shell command or a function of yours:

```rust
use acton_ai::eval::{Bar, Baseline, Grader, Judgement};

let polite = Grader::function("polite", |graded| async move {
    if graded.answer.contains("sorry") {
        Judgement::Passed
    } else {
        Judgement::failed("it does not apologise")
    }
});
let setup = EvalSetup::new(dataset)
    .grader(polite)
    .baseline(Baseline::read(Path::new("eval/main/results.json"))?)
    .bar(Bar::default().max_drop(0.05));
```

A function that asks a model should return `Judgement::could_not_judge(why)` when that model is down. The trial then isn't taken for a wrong answer.

## Compare several models

`Lineup` runs the same cases for several models and sets the results side by side.

```rust
use acton_ai::eval::{Candidate, DatasetFile, EvalSetup, Lineup, LineupSetup};
use acton_ai::job::JobSetup;
use std::path::Path;
use std::time::Duration;

let file = Path::new("/work/acton-ai.toml");
let config = acton_ai::config::from_path(file)?;
let job = JobSetup::new(config, "support", "/work/project").settings_file(file);
let cases = DatasetFile::read(Path::new("cases.jsonl"))?;

let setup = LineupSetup::new(EvalSetup::new(cases).trials(3).out("eval/december"))
    .candidate(Candidate::new("gemma").provider("gemma"))
    .candidate(Candidate::new("luna").provider("luna"));
let lineup = Lineup::prepare(job, setup).await?;
for notice in lineup.notices() {
    println!("{notice:?}");
}
let over = lineup.run().await?;
lineup.shutdown(Duration::from_secs(10)).await;
```

A candidate is a name and what it changes in the job: its provider, sampling settings or token limit. Every other setting is the job's own. No fallback model stands in for a candidate that fails.

- Models that share a machine, a provider entry or a spending cap run one after another. The others run side by side. `lineup.notices()` says which wait and why. While one of them waits for a provider that is down, those after it wait too.
- A model on your machine or your network gets one trial at a time.
- Each trial of a job that can change files works in a fresh copy of the repository, so that none finds the work of another. Outside a git repository such a job is refused. What an MCP server does, and folders outside the workspace, are not copied, and a notice says so.
- A grader command sees the files of the trial it judges. It runs at the same place in that trial's copy, and `ACTON_EVAL_WORKSPACE` names the copied workspace. A grader function finds it in `graded.workspace`. A path to the original folder would judge the same untouched files for every trial.
- `prepare` starts the job once for each candidate, before any trial is paid for. An error names the candidate.

`out` gives each candidate a folder of its own, with the `results.json` and records of a single evaluation, beside one `lineup.json`. Always call `shutdown`: it removes the copies, and `copies_left` names their folder if it could not.

An actor sends `StartLineup` to `lineup.handle()`. It hears `CandidateStarted` and `CandidateOver` for each model, what each evaluation says of its trials and waits between them, and one `LineupOver` at the end. `StopLineup` and `ReadLineup` work as they do for one evaluation.

### From results you have already

`LineupResults::of` sets finished evaluations side by side, one for each model. They have to be of the same job, cases, grader and number of trials, and may have run on different days.

```rust
use acton_ai::eval::{EvalResults, LineupEntry, LineupResults};
use std::path::Path;

let mut entries = Vec::new();
for name in ["gemma", "luna"] {
    let file = format!("eval/{name}/results.json");
    let results = EvalResults::read(Path::new(&file))?;
    entries.push(LineupEntry::new(name, results).saved_as(file));
}
let lineup = LineupResults::of(entries)?;

for pair in lineup.pairs.iter().filter(|pair| pair.is_shown()) {
    println!("{} passes more often than {}", pair.better(), pair.worse());
}
```

### What the results say

`over.results` and `LineupResults::of` give the same type. `finished` keeps the order you gave, so it is not a ranking. Ask a `Pair` whether two models differ: it holds an exact test over the cases, corrected for the number of pairs. `lineup.best()` is the model that is shown to be better than every other one, and is often `None`. That a difference is not shown does not mean that two models are equally good. `pair.may_be_shown_once_judged()` says that trials which could not be judged may be all that is missing, so it is worth running again. A pair is compared on its `shared_cases`, those that both models have a judged answer for.

- Two models need at least 6 cases before any difference can be shown, three need 7. `LineupResults::cases_needed` says how many.
- Trials that failed at the provider, or that the grader could not judge, never show that a model is worse.
- A model that was stopped, that a spending cap ended or that had no trial judged is under `not_finished`, with the reason and without a pass rate.

The type serializes as `lineup.json`, which `LineupResults::read` opens. It holds no answers. With some thousand cases a pair can take about a second to compute, so an actor calls `of` through `spawn_blocking`.

## Find the earlier results

`EvalFolder` looks through a folder in which each evaluation and each line-up has a folder of its own, whatever those are called. It finds the newest results that the next evaluation can be compared with.

```rust
use acton_ai::eval::EvalFolder;

let ids: Vec<&str> = dataset.dataset.cases.iter().map(|case| case.id.as_str()).collect();
let folder = EvalFolder::at("evaluations");

if let Some(last) = folder.last("triage", ids.iter().copied()) {
    setup = setup.baseline(last.baseline().clone());
}
```

- `last(job, cases)` finds the newest results of the job, whichever model it asked. Those of a line-up are left out.
- `last_of(&evaluation.facts(), cases)` finds the newest of the same provider, model and sampling settings, from an evaluation or a line-up. They say what this model scored and cost last time.

Both skip results with only a part of their trials, results that ended at a spending cap, results that share no case with yours and files that no evaluation wrote. Newest means begun last. Both read files, so an actor calls them through `spawn_blocking`.

## Show an evaluation as it goes

An actor sends `StartEvaluation` to `evaluation.handle()` and is told at once whether it began. It then hears each trial, and one `EvaluationOver` at the end.

```rust
use acton_ai::eval::{
    EvaluationOver, EvaluationStarted, StartEvaluation, StopEvaluation, TrialFinished,
};
use acton_ai::prelude::*;

#[acton_actor]
struct Screen;

let mut screen = app.new_actor::<Screen>();
screen.act_on_sync::<TrialFinished>(|_, ctx| {
    let trial = ctx.message();
    println!("[{}/{}] {}: {}", trial.done, trial.of, trial.case, trial.result.passed);
});
screen.act_on_sync::<EvaluationOver>(|_, ctx| println!("{:?}", ctx.message().ending));
let screen = screen.start().await;

let start = StartEvaluation::new(&screen);
let EvaluationStarted { result, .. } = evaluation.handle().ask(start).await?;
result?;

// Later, if the person has seen enough:
evaluation.handle().send(StopEvaluation).await;
```

`TrialStarted` names the file a trial's record is written to while it runs, so a screen can open it. `EvaluationWaits` says that no trial begins for a while and why, and `TrialPutBack` that one which had begun is made later: take it off the list of those that run. `TrialUnanswered` says once for a trial that a request of it has no answer after a minute, and when it is given up. A window that opens late asks `ReadEvaluation` for what there is so far. If the actor stops, so do the trials. Dropping the future of `evaluation.run()` stops them as well.

## How it can end

| `ending` | The results | `results.json` |
| --- | --- | --- |
| `Finished` | Every trial, held to the bar | Written |
| `Stopped` | The trials that had finished, undecided | Written and marked `interrupted`, if any trial had finished |
| `Capped` | The trials that had finished when a spending cap was reached | Not written |

After a cap the verdict is undecided. It is a missed bar only when the bar would be missed even with every other trial counted as passed. That reason then comes first in `verdict.reasons`.

`cut_short` lists the trials that began and are in no result, with the records they had begun. `earlier_file` is the `results.json` of an earlier run that is still there, because this one wrote none or did not finish. `records` is the folder with this run's records.

A part of the trials never takes the place of complete results. When `out` holds such results already, the evaluation works in the folder `unfinished` beside them. Once every trial is done, its results and records move into their place. If it ends early they stay where they are, and `file` names them. A path you kept from `TrialStarted` is out of date after a finished evaluation: use `TrialResult::record_beside`.

`summary.pass_rate` counts every trial, so a provider that was down lowers it. To tell how good a model is, use `summary.rate_of_judged()`, which leaves such trials out, and `summary.interval()`, the range the true rate is most likely in. `TrialResult::outcome` tells `Wrong` from `NotJudged`. A model that said nothing, used up its rounds or went in circles is wrong. After any other error nothing is known of the answer. `answers()` on a case, on the results and on their summary counts the answers that were right, those that were judged, and the trials that were not judged. The bar still goes by `pass_rate`.

In a failover chain another provider can answer than the one the job is addressed to. `TrialResult::answered_by` names the provider and model behind each trial, all of them when there were several. `EvalResults::stand_ins()` lists those that the results don't name, each with the number of trials it answered: say so beside the rate, which is not of the named model alone then. `Comparison::baseline_stand_ins` has those of the earlier run. Results from before version 0.45 don't say who answered. In a line-up no other provider stands in for a candidate, only a fallback model can.

`ToolCallRecord::had_nobody_to_ask` finds the calls in a trial's record that were refused because the job did not approve them in writing and nobody was there to ask.

If the file can't be written, `not_written` says why and the results still arrive. When complete results can't take the place of earlier ones, such as when a record can't be moved, they are written to `unfinished`, `file` names them, and the earlier ones stay as they were.

The API keys of the job's configuration are taken out of answers, failures and errors before anything leaves the evaluation. A grader gets the answer as the model wrote it.

## Before the trials are paid for

`evaluation.facts()` says what was settled for the job: its model, tools and approval mode. `evaluation.notices()` lists what makes a case run differently from how it was recorded, such as a web search the job doesn't have. `evaluation.trials()` is how many runs there will be.

## Beside an engine you have already

`Evaluation::prepare_beside(job, setup, &ai)` counts the trials on the books of your `ActonAI` and under its spending cap. Shut the evaluation down before the engine.
