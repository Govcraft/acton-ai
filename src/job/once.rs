//! One run of a prompt, from its first request to its finished record.
//!
//! Jobs, the repeated runs of a turn and the heartbeat's entries make their
//! runs here, so that a run is stopped, recorded and described the same way
//! whoever made it.
//! What is sent is the caller's, and so is what the record says of the
//! setup.

use std::panic::AssertUnwindSafe;
use std::pin::pin;
use std::time::Duration;

use acton_reactive::prelude::runtime::sync::CancellationToken;
use futures::FutureExt as _;
use serde::Serialize;

use crate::error::ActonAIError;
use crate::extract::AnswerSpec;
use crate::facade::ActonAI;
use crate::job::JobAnswer;
use crate::messages::StopReason;
use crate::prompt::{note_what_is_written, panic_message, PromptBuilder};
use crate::record::meta::RunStatus;
use crate::record::writer::{RecordError, Recording, Written, LONGEST_FINAL_WRITE};
use crate::record::RunRecord;
use crate::stream::CollectedResponse;
use crate::types::TurnId;

/// How long a stopped run waits for its tools to let go before its record
/// is finished without them.
const LONGEST_STOP: Duration = Duration::from_secs(5);

/// How long a stopped run waits to hear what the model had written.
const LONGEST_NOTE: Duration = Duration::from_secs(1);

/// One run, ready to go.
pub(crate) struct Once<'a> {
    /// The runtime the prompt was made on.
    pub(crate) ai: &'a ActonAI,
    /// What is sent. The run gives it its ID and its recorder.
    pub(crate) prompt: PromptBuilder,
    /// The shape the answer has to have, when it has to have one.
    pub(crate) answer: Option<AnswerSpec>,
    /// The run's record, when one is kept.
    pub(crate) recording: Option<Recording>,
    /// Ends the run early.
    pub(crate) stop: CancellationToken,
}

/// A checked answer, when the run asked for one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Structured {
    /// A value that satisfies the schema.
    Value(serde_json::Value),
    /// A tool call the model proposed. Nothing ran it.
    ToolCall(serde_json::Value),
}

/// An answer as a record and `--json` hold it, under the name of its kind.
#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Answer<'a> {
    Text(&'a str),
    Value(&'a serde_json::Value),
    ToolCall(&'a serde_json::Value),
}

impl<'a> Answer<'a> {
    pub(crate) fn of(response: &'a CollectedResponse, structured: Option<&'a Structured>) -> Self {
        match structured {
            Some(Structured::Value(value)) => Self::Value(value),
            Some(Structured::ToolCall(value)) => Self::ToolCall(value),
            None => Self::Text(&response.text),
        }
    }
}

impl<'a> From<&'a JobAnswer> for Answer<'a> {
    fn from(answer: &'a JobAnswer) -> Self {
        match answer {
            JobAnswer::Text(text) => Self::Text(text),
            JobAnswer::Value(value) => Self::Value(value),
            JobAnswer::ToolCall(value) => Self::ToolCall(value),
        }
    }
}

/// How a run ended.
#[derive(Debug)]
pub(crate) enum Ending {
    /// It answered. A checked answer is also the response's text.
    Answered(Box<CollectedResponse>, Option<Structured>),
    /// It did not get to an answer.
    Failed(ActonAIError),
    /// It was stopped.
    Stopped,
}

/// A run that is over.
pub(crate) struct Ended {
    pub(crate) ending: Ending,
    /// What was kept of it. `None` when no record was.
    pub(crate) kept: Option<Kept>,
}

/// What is left of a run that kept a record.
#[derive(Debug)]
pub(crate) struct Kept {
    /// The record. `None` when it could not be read.
    pub(crate) record: Option<RunRecord>,
    /// The files it left, or why they could not be written.
    pub(crate) written: Result<Written, RecordError>,
}

/// A run at the moment its record is written, for whoever says the rest.
pub(crate) struct Moment<'a> {
    pub(crate) id: &'a TurnId,
    /// The tool round limit the run is held to.
    pub(crate) max_tool_rounds: usize,
    pub(crate) standing: Standing,
}

/// How a run stands, as its record says it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Standing {
    pub(crate) status: RunStatus,
    pub(crate) error: Option<String>,
    pub(crate) stop_reason: Option<StopReason>,
    pub(crate) answer: Option<serde_json::Value>,
}

impl Standing {
    const fn plain(status: RunStatus) -> Self {
        Self {
            status,
            error: None,
            stop_reason: None,
            answer: None,
        }
    }

    /// A run that is still going.
    pub(crate) const fn running() -> Self {
        Self::plain(RunStatus::Running)
    }

    /// A run that failed with `error`.
    pub(crate) fn failed(error: &impl ToString) -> Self {
        Self {
            error: Some(error.to_string()),
            ..Self::plain(RunStatus::Failed)
        }
    }

    /// A run that answered.
    pub(crate) fn answered(response: &CollectedResponse, structured: Option<&Structured>) -> Self {
        Self {
            stop_reason: Some(response.stop_reason),
            answer: serde_json::to_value(Answer::of(response, structured)).ok(),
            ..Self::plain(RunStatus::Completed)
        }
    }
}

impl From<&Ending> for Standing {
    fn from(ending: &Ending) -> Self {
        match ending {
            Ending::Answered(response, structured) => Self::answered(response, structured.as_ref()),
            Ending::Failed(error) => Self::failed(error),
            Ending::Stopped => Self::plain(RunStatus::Stopped),
        }
    }
}

/// Makes the run and finishes its record. `describe` says what the record
/// holds about the run besides what happened in it.
///
/// The record is written as the run goes, so a run that is killed leaves
/// it as it stood. A run that is stopped is over once its tools have let
/// go, so what they did last is in the record. Dropping this future lets
/// go of the turn as well, but then nobody finishes the record.
pub(crate) async fn run<M: Serialize>(once: Once<'_>, describe: impl Fn(Moment<'_>) -> M) -> Ended {
    let Once {
        ai,
        mut prompt,
        answer,
        recording,
        stop,
    } = once;
    // The record, the audit trail and the lifecycle events all name the run
    // by its turn's ID.
    let id = recording
        .as_ref()
        .map_or_else(TurnId::new, |recording| recording.id.clone());
    prompt = prompt.turn_id(id.clone());
    if let Some(recording) = &recording {
        prompt = prompt.record(&recording.recorder);
    }
    let max_tool_rounds = prompt.current_max_tool_rounds();
    let moment = |standing| {
        describe(Moment {
            id: &id,
            max_tool_rounds,
            standing,
        })
    };
    if let Some(recording) = &recording {
        recording
            .keep_as_it_goes(&moment(Standing::running()))
            .await;
    }

    let ending = {
        // A panic in a tool comes out here. The run still has a record to
        // finish, and somebody who waits for its end.
        let running = pin!(AssertUnwindSafe(answered(prompt, answer)).catch_unwind());
        tokio::select! {
            // A run that was stopped before it began sends nothing.
            biased;
            () = stop.cancelled() => {
                // Before the turn is let go of, which is when this block ends.
                if let Some(recording) = &recording {
                    let collector = &ai.inner.stream_collector;
                    note_what_is_written(collector, &recording.recorder, LONGEST_NOTE).await;
                }
                Ending::Stopped
            }
            answered = running => match answered {
                Ok(Ok((response, structured))) => Ending::Answered(Box::new(response), structured),
                Ok(Err(error)) => Ending::Failed(error),
                Err(payload) => Ending::Failed(ActonAIError::prompt_failed(format!(
                    "the turn panicked: {}",
                    panic_message(&payload)
                ))),
            },
        }
    };
    if matches!(ending, Ending::Stopped) {
        let turns = &ai.inner.turns;
        if !crate::prompt::settled(turns, &ai.inner.turns_stopped, &id, LONGEST_STOP).await {
            tracing::warn!(run = %id, "a tool of the stopped run has not stopped");
        }
    }

    let kept = match recording {
        None => None,
        Some(recording) => {
            let taken = recording.take(&moment((&ending).into())).await;
            Some(match taken {
                Ok(taken) => Kept {
                    record: Some(taken.record.clone()),
                    written: taken.keep(LONGEST_FINAL_WRITE).await,
                },
                Err(error) => Kept {
                    record: None,
                    written: Err(error),
                },
            })
        }
    };
    Ended { ending, kept }
}

/// Runs the prompt's one turn to its answer, checked if `spec` asks for it.
pub(crate) async fn answered(
    prompt: PromptBuilder,
    spec: Option<AnswerSpec>,
) -> Result<(CollectedResponse, Option<Structured>), ActonAIError> {
    let Some(spec) = spec else {
        return Ok((prompt.collect().await?, None));
    };
    let proposal = spec.is_proposal();
    let (mut response, value) = prompt.extract_with_spec(spec).await?;
    // Whoever reads the text gets the checked answer.
    response.text = value.to_string();
    let structured = if proposal {
        Structured::ToolCall(value)
    } else {
        Structured::Value(value)
    };
    Ok((response, Some(structured)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ClientRequest, LLMClient, LLMClientResponse, LLMError, ProviderConfig};
    use crate::messages::{ToolCall, ToolDefinition};
    use crate::record::writer::Files;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    /// How long the test's tool takes to let go of what it holds.
    const LETTING_GO: Duration = Duration::from_millis(300);

    /// Asks for `hang` and counts how often it is asked.
    #[derive(Debug, Default)]
    struct AsksForATool {
        asked: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl LLMClient for AsksForATool {
        async fn send_request(
            &self,
            _request: ClientRequest<'_>,
        ) -> Result<LLMClientResponse, LLMError> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let mut asks = LLMClientResponse::new("", StopReason::ToolUse);
            asks.tool_calls = vec![ToolCall {
                id: "call".to_string(),
                name: "hang".to_string(),
                arguments: serde_json::json!({}),
            }];
            Ok(asks)
        }

        fn provider_name(&self) -> &'static str {
            "scripted"
        }
    }

    /// Takes its time to go, and then says that it has.
    struct Held(Arc<AtomicBool>);

    impl Drop for Held {
        fn drop(&mut self) {
            std::thread::sleep(LETTING_GO);
            self.0.store(true, Ordering::SeqCst);
        }
    }

    async fn runtime(client: &Arc<AsksForATool>) -> ActonAI {
        ActonAI::builder()
            .app_name("one-run")
            .provider_client(
                "mine",
                ProviderConfig::custom("scripted-model"),
                client.clone(),
            )
            .launch()
            .await
            .expect("it launches")
    }

    async fn recorded_in(ai: &ActonAI, file: &Path) -> Recording {
        let files = Files {
            record: Some(file.to_path_buf()),
            ..Files::default()
        };
        Recording::start(ai, TurnId::new(), files).await
    }

    fn status(moment: Moment<'_>) -> serde_json::Value {
        serde_json::json!({ "id": moment.id.to_string(), "status": moment.standing.status })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stopped_run_is_over_when_its_tool_has_let_go() {
        let client = Arc::new(AsksForATool::default());
        let ai = runtime(&client).await;
        let folder = tempfile::tempdir().expect("a folder");
        let file = folder.path().join("run.json");
        let let_go = Arc::new(AtomicBool::new(false));
        let stop = CancellationToken::new();
        let hang = ToolDefinition::new(
            "hang",
            "For this test",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        let (held, stops) = (let_go.clone(), stop.clone());
        let prompt = ai.prompt("Hang.").with_tool(hang, move |_args| {
            let (held, stops) = (Held(held.clone()), stops.clone());
            async move {
                let _held = held;
                // Stopped from in here, so the call is surely under way.
                stops.cancel();
                std::future::pending().await
            }
        });
        let recording = recorded_in(&ai, &file).await;
        let id = recording.id.to_string();
        let once = Once {
            ai: &ai,
            prompt,
            answer: None,
            recording: Some(recording),
            stop,
        };

        let ended = run(once, status).await;

        assert!(let_go.load(Ordering::SeqCst), "the tool still held on");
        assert!(matches!(ended.ending, Ending::Stopped));
        let kept = ended.kept.expect("recorded");
        let (written, record) = (kept.written.expect("written"), kept.record.expect("read"));
        assert_eq!(written.record.as_deref(), Some(&*file));
        assert_eq!(record.meta["id"], *id);
        assert_eq!(record.meta["status"], "stopped");
        let on_disk = std::fs::read_to_string(&file).expect("a file");
        let on_disk: serde_json::Value = serde_json::from_str(&on_disk).expect("JSON");
        assert_eq!(on_disk["meta"], record.meta);
        ai.shutdown().await.expect("it stops");
    }

    #[tokio::test]
    async fn a_run_stopped_before_it_begins_asks_no_model() {
        let client = Arc::new(AsksForATool::default());
        let ai = runtime(&client).await;
        let stop = CancellationToken::new();
        stop.cancel();
        let once = Once {
            ai: &ai,
            prompt: ai.prompt("Hello?"),
            answer: None,
            recording: None,
            stop,
        };

        let ended = run(once, status).await;

        assert!(matches!(ended.ending, Ending::Stopped));
        assert!(ended.kept.is_none());
        assert_eq!(client.asked.load(Ordering::SeqCst), 0);
        ai.shutdown().await.expect("it stops");
    }
}
