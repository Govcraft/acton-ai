//! `acton-ai eval` with several `--model`s, through the real binary: the
//! table a person reads, the files it leaves, and the exit code a script
//! goes by.
mod mock_llm;

use mock_llm::{MockServer, Round};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use tempfile::TempDir;

/// A project with the providers `good` and `bad`, and `cases` cases that
/// each want a "yes". `toml` is the rest of the configuration.
fn project(good: &MockServer, bad: &MockServer, cases: usize, toml: &str) -> TempDir {
    let dir = tempfile::tempdir().expect("a temp dir");
    let provider = |name: &str, server: &MockServer| {
        format!(
            "[providers.{name}]\ntype = \"openai-compatible\"\nmodel = \"{name}-model\"\n\
             base_url = \"{}\"\napi_key = \"sk-test\"\n",
            server.base_url()
        )
    };
    let config = format!(
        "default_provider = \"good\"\n{}{}[jobs.support]\nsystem_prompt = \"Answer.\"\n{toml}",
        provider("good", good),
        provider("bad", bad)
    );
    std::fs::write(dir.path().join("acton-ai.toml"), config).expect("config is written");
    let lines: Vec<String> = (1..=cases)
        .map(|at| {
            let case = json!({
                "id": format!("case-{at}"),
                "input": "Well?",
                "expect": { "contains": "yes" },
            });
            case.to_string()
        })
        .collect();
    std::fs::write(dir.path().join("cases.jsonl"), lines.join("\n")).expect("cases are written");
    dir
}

struct Ended {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

async fn eval(dir: &Path, flags: &[&str]) -> Ended {
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_acton-ai"))
        .current_dir(dir)
        .args(["eval", "support", "--dataset", "cases.jsonl"])
        .args(flags)
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join(".config"))
        .env("XDG_DATA_HOME", dir.join(".data"))
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .expect("the binary runs");
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    Ended {
        code: output.status.code(),
        stdout: text(&output.stdout),
        stderr: text(&output.stderr),
    }
}

async fn answering(text: &str) -> MockServer {
    MockServer::start_looping(vec![Round::text(text).with_usage(10, 1)]).await
}

fn json_file(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).expect("the file is there");
    serde_json::from_str(&text).expect("it is JSON")
}

/// A model may cost something though its provider never said how much.
#[tokio::test]
async fn the_cost_of_a_model_whose_provider_counts_no_tokens_is_not_known() {
    let good = answering("yes").await;
    let silent = MockServer::start_looping(vec![Round::text("yes")]).await;
    let dir = project(&good, &silent, 1, "");
    let ran = eval(dir.path(), &["--model", "bad", "--model", "good-model"]).await;
    let row = |name: &str| ran.stdout.lines().find(|line| line.starts_with(name));
    let (silent, good) = (row("bad  "), row("good-model  "));
    assert!(
        silent.is_some_and(|it| it.contains("not known")),
        "{}",
        ran.stdout
    );
    assert!(
        good.is_some_and(|it| it.contains("no price")),
        "{}",
        ran.stdout
    );
}

#[tokio::test]
async fn the_table_keeps_the_order_and_a_sentence_says_which_is_better() {
    let (good, bad) = (answering("yes").await, answering("no").await);
    let dir = project(&good, &bad, 6, "");

    let flags = ["--model", "bad", "--model", "good-model", "--out", "out"];
    let ran = eval(dir.path(), &flags).await;

    // A question and not a gate: a model that is wrong fails nothing.
    assert_eq!(ran.code, Some(0), "{}{}", ran.stdout, ran.stderr);
    let said: Vec<&str> = ran.stdout.lines().collect();
    assert_eq!(said[0], "support over cases.jsonl: 6 cases, 1 trial each");
    assert!(said[2].contains("passed") && said[2].contains("per trial"));
    assert!(said[3].starts_with("bad         0.0%"), "{}", ran.stdout);
    assert!(said[4].starts_with("good-model  100.0%"), "{}", ran.stdout);
    assert!(said[3].contains("no price"));
    let sentence = "'good-model' passes more often than 'bad'.";
    assert!(said.contains(&sentence), "{}", ran.stdout);
    // Five of the six, and where the others are.
    let failed = "'bad' failed 6 of 6 cases:\n  case-1  0/1  ";
    assert!(ran.stdout.contains(failed), "{}", ran.stdout);
    let results = Path::new("out").join("bad").join("results.json");
    let more = format!("  and 1 more, in {}", results.display());
    assert!(ran.stdout.contains(&more), "{}", ran.stdout);
    for line in [
        "'bad' and 'good-model' run one after another, because they are on this machine",
        "bad: 6 trials to run",
        "bad [1/6] case-1 #1: fail",
        "good-model [6/6] case-6 #1: pass",
    ] {
        assert!(ran.stderr.contains(line), "{line}\n{}", ran.stderr);
    }

    let lineup = json_file(&dir.path().join("out/lineup.json"));
    assert_eq!(lineup["finished"][0]["name"], "bad");
    assert_eq!(lineup["finished"][1]["file"], "good-model/results.json");
    // Any of them serves as a baseline as it is.
    let flags = ["--baseline", "out/good-model/results.json"];
    let flags = [&flags[..], &["--model", "good", "--model", "bad"]].concat();
    let ran = eval(dir.path(), &flags).await;
    assert_eq!(ran.code, Some(8), "{}{}", ran.stdout, ran.stderr);
    let against = "  bad  -100.0 points over 6 shared cases, more than chance";
    assert!(ran.stdout.contains(against), "{}", ran.stdout);
    let fell = "did not pass: 'bad': the pass rate fell 100.0 points from the baseline (100.0% to \
                0.0%). Without --max-drop any fall fails.";
    assert!(ran.stderr.contains(fell), "{}", ran.stderr);
    let same = "  good  +0.0 points over 6 shared cases\n";
    assert!(ran.stdout.contains(same), "{}", ran.stdout);

    let flags = ["--baseline", "out/lineup.json"];
    let ran = eval(dir.path(), &flags).await;
    assert_eq!(ran.code, Some(4), "{}", ran.stderr);
    let [one, other] = ["bad", "good-model"].map(|it| Path::new("out").join(it));
    let says = format!(
        "it is a comparison of several models. Give the results of one of them: '{}' or '{}'",
        one.join("results.json").display(),
        other.join("results.json").display()
    );
    assert!(ran.stderr.contains(&says), "{}", ran.stderr);
}

#[tokio::test]
async fn a_case_without_a_judged_answer_is_not_called_failed() {
    let good = answering("yes").await;
    let rounds = vec![Round::text("no"), Round::refused(400, "not today")];
    let bad = MockServer::start_looping(rounds).await;
    let dir = project(&good, &bad, 2, "");
    let ran = eval(dir.path(), &["--model", "good", "--model", "bad"]).await;
    let failed = "'bad' failed 1 of 2 cases:\n  case-1  0/1  ";
    assert!(ran.stdout.contains(failed), "{}{}", ran.stdout, ran.stderr);
    let open = "1 case of 'bad' could not be judged: the provider refused the request (HTTP \
                400)\n  case-2  not judged\n";
    assert!(ran.stdout.contains(open), "{}", ran.stdout);
    assert!(!ran.stdout.contains("The bar"), "{}", ran.stdout);
}

#[tokio::test]
async fn a_model_that_was_down_all_along_is_told_of_once() {
    let good = answering("yes").await;
    let down = MockServer::start_looping(vec![Round::refused(400, "not today")]).await;
    let dir = project(&good, &down, 2, "");
    let ran = eval(dir.path(), &["--model", "good", "--model", "bad"]).await;
    assert_eq!(ran.code, Some(5), "{}{}", ran.stdout, ran.stderr);
    let apart = "Not judged, and not compared:\n  bad  none of 2 trials could be judged: the \
                 provider refused the request (HTTP 400)\n";
    assert!(ran.stdout.contains(apart), "{}", ran.stdout);
    assert!(!ran.stdout.contains("Not finished"), "{}", ran.stdout);
    let last = "'bad' has no result: none of 2 trials could be judged";
    assert!(ran.stderr.contains(last), "{}", ran.stderr);
    assert!(
        !ran.stderr.contains("refused the request"),
        "{}",
        ran.stderr
    );
}

#[tokio::test]
async fn a_bar_makes_it_a_gate() {
    let (good, bad) = (answering("yes").await, answering("no").await);
    let dir = project(&good, &bad, 2, "");
    let models = ["--model", "good", "--model", "bad", "--fail-under", "0.5"];

    let ran = eval(dir.path(), &models).await;

    assert_eq!(ran.code, Some(8), "{}", ran.stderr);
    let few = "2 cases can't show a difference here, whatever the answers are. It takes at \
               least 6";
    assert!(ran.stderr.contains(few), "{}", ran.stderr);
    assert!(ran.stdout.contains(few), "{}", ran.stdout);
    let missed = "'bad': the pass rate is 0.0%, under the 50.0% asked for";
    assert!(ran.stderr.contains(missed), "{}", ran.stderr);
    assert!(!ran.stderr.contains("'good': "), "{}", ran.stderr);
}

#[tokio::test]
async fn a_bar_names_the_models_it_can_say_nothing_about_too() {
    let bad = answering("no").await;
    let rounds = vec![Round::text("yes"), Round::refused(400, "not today")];
    let good = MockServer::start_looping(rounds).await;
    let dir = project(&good, &bad, 2, "");
    let models = ["--model", "good", "--model", "bad", "--fail-under", "0.7"];

    let ran = eval(dir.path(), &models).await;

    assert_eq!(ran.code, Some(8), "{}", ran.stderr);
    let missed = "'bad': the pass rate is 0.0%, under the 70.0% asked for";
    assert!(ran.stderr.contains(missed), "{}", ran.stderr);
    let open = "'good' is undecided: 1 trial failed at the provider";
    assert!(ran.stderr.contains(open), "{}", ran.stderr);
    // The report says what went wrong, so the log has no line of its own.
    assert!(!ran.stderr.contains("llm::provider"), "{}", ran.stderr);
}

#[tokio::test]
async fn a_model_without_a_result_stands_apart_and_exits_5() {
    let round = Round::text("yes").with_usage(1_200, 0);
    let good = MockServer::start_looping(vec![round]).await;
    let bad = answering("no").await;
    let cap = "[budget.provider_tokens]\ngood = 1000\n";
    let dir = project(&good, &bad, 3, cap);

    let ran = eval(
        dir.path(),
        &["--model", "good", "--model", "bad", "--out", "out"],
    )
    .await;

    assert_eq!(ran.code, Some(5), "{}{}", ran.stdout, ran.stderr);
    let apart = "Not finished, and not compared:\n  good  1 of 3 trials, then token cap reached";
    assert!(ran.stdout.contains(apart), "{}", ran.stdout);
    let records = Path::new("out").join("good").join("records");
    let records = format!(
        "'{}' holds a record of the trial that finished, and of the one that the cap ended",
        records.display()
    );
    assert!(ran.stderr.contains(&records), "{}", ran.stderr);
    let why = "could not be judged: 'good' has no result: 1 of 3 trials";
    assert!(ran.stderr.contains(why), "{}", ran.stderr);
    assert!(!dir.path().join("out/good/results.json").exists());
    assert!(dir.path().join("out/bad/results.json").exists());
}

#[tokio::test]
async fn settings_of_one_model_reach_its_requests_alone() {
    let (good, bad) = (answering("yes").await, answering("yes").await);
    let dir = project(&good, &bad, 1, "");
    let models = ["--model", "good", "--model", "good,temperature=0.25"];

    let ran = eval(dir.path(), &[&["--json"][..], &models].concat()).await;

    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    let lineup: Value = serde_json::from_str(ran.stdout.trim()).expect("one JSON object");
    assert_eq!(lineup["finished"][1]["name"], "good, temperature=0.25");
    let requests = good.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].get("temperature"), None);
    assert_eq!(requests[1]["temperature"], 0.25);
}

#[tokio::test]
async fn what_cannot_be_compared_is_refused_before_a_model_is_asked() {
    let (good, bad) = (answering("yes").await, answering("yes").await);
    let dir = project(&good, &bad, 1, "");
    for (flags, says) in [
        (&["--model", "good"][..], "give it at least twice"),
        (
            &["--provider", "bad", "--model", "good", "--model", "bad"],
            "--provider and --model can't be given together",
        ),
        (
            &["--model", "good", "--model", "god"],
            "Did you mean 'good'?",
        ),
        (
            &["--model", "good", "--model", "good-model"],
            "ask the same model with the same settings",
        ),
    ] {
        let ran = eval(dir.path(), flags).await;
        assert_eq!(ran.code, Some(4), "{flags:?} {}", ran.stderr);
        assert!(ran.stderr.contains(says), "{}", ran.stderr);
        assert_eq!(ran.stdout, "");
    }
    assert_eq!(good.request_count() + bad.request_count(), 0);
}
