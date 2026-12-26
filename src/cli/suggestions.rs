//! The actor that asks the model for suggestions.
//!
//! Where the chat proposes something that takes judgment, such as the check
//! a test case should make, the proposal comes from a model request of its
//! own. That request is no part of the conversation: it carries no tools,
//! joins no history and leaves the turn it is about as it was. It is a turn
//! all the same, so it counts toward spend and the cap like any other.
//!
//! One actor owns those requests. A suggestion is a turn that reports to
//! this actor, so nothing here waits on the model: [`Suggest`] starts the
//! turn and the [`TurnEnded`] it ends with answers whoever asked. [`Skip`]
//! cancels a suggestion the person no longer wants.

use std::collections::HashMap;

use acton_reactive::prelude::*;
use serde_json::Value;

use crate::conversation::TurnEnded;
use crate::facade::ActonAI;
use crate::messages::Usage;
use crate::types::TurnId;

/// The most of one message the model is shown, in characters. A check is
/// written from the gist of a turn, and a long tool-heavy answer would
/// otherwise make the suggestion cost as much as the turn.
const MOST_OF_ONE: usize = 2_000;

/// How many earlier messages the model is shown.
const EARLIER_SHOWN: usize = 6;

/// What the model is told it is doing.
const SYSTEM: &str = "You write checks for regression tests of an AI assistant. \
You are shown one turn of a conversation: what the user asked and what the assistant \
answered. Write the check a correct answer to that message must pass. Reply with one \
JSON object and nothing else.";

/// What a suggestion is asked about.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct About {
    /// What was said before the turn, oldest first, as `(role, text)`.
    pub(crate) earlier: Vec<(String, String)>,
    /// The turn's message.
    pub(crate) input: String,
    /// What the model answered, when it did.
    pub(crate) answer: Option<String>,
    /// The tools the turn called, in order.
    pub(crate) tools: Vec<String>,
    /// How the turn ended when it did not answer.
    pub(crate) failure: Option<String>,
}

/// A check the model proposed for a case, and a name for the case.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Check {
    /// A short name for the case.
    pub(crate) id: String,
    /// The `expect` object of a dataset line. Not yet read as `eval` reads
    /// it: whoever keeps it does that.
    pub(crate) expect: Value,
}

/// Asks for the check a case made from a turn should make. Answered with a
/// [`Suggested`] when the model has answered, failed or been skipped.
#[acton_message]
pub(crate) struct Suggest {
    /// The id the suggestion's own turn takes, so the asker can [`Skip`]
    /// it.
    pub(crate) turn: TurnId,
    /// The turn the case is made from.
    pub(crate) about: About,
    /// The provider to ask: the one that turn ran on, which a chat can
    /// change as it goes. `None` asks the runtime's default.
    pub(crate) provider: Option<String>,
}

impl Request for Suggest {
    type Response = Suggested;
}

/// Stops a suggestion nobody is waiting for any more. Its asker is answered
/// with [`Outcome::Skipped`].
#[acton_message]
pub(crate) struct Skip {
    /// The suggestion's turn.
    pub(crate) turn: TurnId,
}

/// How a suggestion came out.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Outcome {
    /// The model proposed this.
    Check(Check),
    /// It was skipped before the model answered.
    Skipped,
    /// The model did not answer, or answered with nothing usable.
    Failed(String),
}

/// The answer to a [`Suggest`].
#[acton_message]
pub(crate) struct Suggested {
    /// What came of it.
    pub(crate) outcome: Outcome,
    /// What the request used, for the asker to show. Zero when the model
    /// was not reached.
    pub(crate) usage: Usage,
}

/// The actor's state: who is waiting for which suggestion.
#[acton_actor]
struct Suggestions {
    /// The runtime suggestions are asked of. Set before the actor starts.
    ai: Option<ActonAI>,
    waiting: HashMap<TurnId, OutboundEnvelope>,
}

/// Starts the suggestions actor for a chat on `ai`.
pub(crate) async fn suggestions(runtime: &mut ActorRuntime, ai: ActonAI) -> ActorHandle {
    let mut actor = runtime.new_actor::<Suggestions>();
    actor.model.ai = Some(ai);
    handlers(&mut actor);
    actor.start().await
}

/// Gives the actor its handlers.
fn handlers(actor: &mut ManagedActor<Idle, Suggestions>) {
    actor.mutate_on::<Suggest>(|actor, ctx| {
        let asked = ctx.message().clone();
        let who = ctx.reply_envelope();
        let Some(ai) = actor.model.ai.clone() else {
            let unanswered = Suggested {
                outcome: Outcome::Failed("there is no model to ask".to_string()),
                usage: Usage::default(),
            };
            return Reply::pending(async move { who.send(unanswered).await });
        };
        actor.model.waiting.insert(asked.turn.clone(), who);

        let me = actor.handle().clone();
        let provider = asked.provider.clone();
        Reply::pending(async move {
            let mut prompt = ai
                .prompt(question(&asked.about))
                .system(SYSTEM)
                .only_tools(&[])
                .turn_id(asked.turn.clone())
                .report_to(&me);
            if let Some(provider) = &provider {
                prompt = prompt.provider(provider);
            }
            // A turn that did not start sends no `TurnEnded`, and its asker
            // is still waiting.
            if let Err(error) = prompt.start().await {
                me.send(TurnEnded::new(asked.turn, Err(error))).await;
            }
        })
    });

    actor.mutate_on::<TurnEnded>(|actor, ctx| {
        let ended = ctx.message();
        let Some(who) = actor.model.waiting.remove(&ended.turn_id) else {
            return Reply::ready();
        };
        let (outcome, usage) = match &ended.result {
            Ok(response) => (
                match read(&response.text) {
                    Ok(check) => Outcome::Check(check),
                    Err(why) => Outcome::Failed(why),
                },
                response.usage,
            ),
            Err(error) if error.is_turn_cancelled() => (Outcome::Skipped, Usage::default()),
            Err(error) => (Outcome::Failed(error.to_string()), Usage::default()),
        };
        let suggested = Suggested { outcome, usage };
        Reply::pending(async move { who.send(suggested).await })
    });

    actor.act_on::<Skip>(|actor, ctx| {
        let turn = ctx.message().turn.clone();
        let ai = actor
            .model
            .waiting
            .contains_key(&turn)
            .then(|| actor.model.ai.clone())
            .flatten();
        Reply::pending(async move {
            if let Some(ai) = ai {
                ai.cancel_turn(&turn).await;
            }
        })
    });
}

/// What the model is asked, for one turn.
fn question(about: &About) -> String {
    let mut asked = String::new();
    let earlier = about.earlier.len().saturating_sub(EARLIER_SHOWN);
    if !about.earlier.is_empty() {
        asked.push_str("Earlier in the conversation:\n");
        if earlier > 0 {
            asked.push_str(&format!("({earlier} earlier messages are not shown)\n"));
        }
        for (role, said) in &about.earlier[earlier..] {
            asked.push_str(&format!("{role}: {}\n", shortened(said)));
        }
        asked.push('\n');
    }
    asked.push_str(&format!(
        "The user's message:\n{}\n\n",
        shortened(&about.input)
    ));
    match (&about.answer, &about.failure) {
        (Some(answer), _) => {
            asked.push_str(&format!(
                "The assistant's answer:\n{}\n\n",
                shortened(answer)
            ));
        }
        (None, Some(failure)) => asked.push_str(&format!(
            "The assistant did not answer. The turn ended with: {}\n\n",
            shortened(failure)
        )),
        (None, None) => asked.push_str("The assistant did not answer.\n\n"),
    }
    // A tool the turn only looked around with is not shown: a check is
    // not to be written about it.
    let tools: Vec<&str> = about
        .tools
        .iter()
        .map(String::as_str)
        .filter(|tool| !only_looks_around(tool))
        .collect();
    if !tools.is_empty() {
        asked.push_str(&format!(
            "Tools the assistant called: {}\n\n",
            tools.join(", ")
        ));
    }
    asked.push_str(
        "Reply with a JSON object of this shape:\n\
         {\"id\": \"a-short-name\", \"expect\": {...}}\n\
         `id` is two to four lowercase words joined by hyphens that name what is tested.\n\
         `expect` holds one or more of these checks, and every one has to hold:\n\
         - \"contains\": text a right answer contains, or a list of such texts\n\
         - \"not_contains\": text a right answer does not contain, or a list\n\
         - \"regex\": a pattern a right answer matches\n\
         - \"tools_called\": names of tools without which the answer cannot be trusted, \
         such as the command that had to run. Leave it out when the answer shows the fact. \
         Do not name a tool only because this turn called it: another right run may take \
         a shorter way\n\
         - \"tools_not_called\": names of tools a right run does not call\n\
         Check the fact that makes an answer right, in as few characters as show it: a \
         number, a name, a path. Do not check wording that could differ between two right \
         answers. If the answer shown is wrong, write the check a right answer would pass.",
    );
    asked
}

/// `text` cut to what the model is shown of one message, with its start and
/// end kept.
fn shortened(text: &str) -> String {
    let text = text.trim();
    let count = text.chars().count();
    if count <= MOST_OF_ONE {
        return text.to_string();
    }
    let half = MOST_OF_ONE / 2;
    let start: String = text.chars().take(half).collect();
    let end: String = text.chars().skip(count - half).collect();
    format!(
        "{start}\n[… {} characters not shown …]\n{end}",
        count - 2 * half
    )
}

/// Reads the model's reply as a check. Models wrap JSON in prose and code
/// fences, so the object is found wherever it stands.
fn read(reply: &str) -> Result<Check, String> {
    let (Some(start), Some(end)) = (reply.find('{'), reply.rfind('}')) else {
        return Err("the model's reply held no JSON object".to_string());
    };
    if end < start {
        return Err("the model's reply held no JSON object".to_string());
    }
    let object: Value = serde_json::from_str(&reply[start..=end])
        .map_err(|error| format!("the model's reply was not JSON: {error}"))?;
    let expect = match object.get("expect") {
        Some(expect) if expect.as_object().is_some_and(|checks| !checks.is_empty()) => {
            expect.clone()
        }
        _ => return Err("the model's reply named no check".to_string()),
    };
    let expect = without_looking_around(expect)
        .ok_or("the model's reply checked only which tools the turn looked around with")?;
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .map(named)
        .unwrap_or_default();
    Ok(Check { id, expect })
}

/// Tools a turn looks around with on its way to an answer. Which of them
/// a run calls, and whether it calls any, differs between two right runs:
/// one lists the folder first, the next opens the file directly. A check
/// that demands one fails the better run, so no proposal keeps one.
const LOOKS_AROUND: &[&str] = &[
    "list_directory",
    "glob",
    "update_plan",
    "list_skills",
    "activate_skill",
    crate::tools::builtins::GET_CONTEXT_REMAINING_TOOL,
];

fn only_looks_around(tool: &str) -> bool {
    LOOKS_AROUND.contains(&tool)
}

/// The proposed checks without a demand that a look-around tool be called.
/// `None` when that was all the proposal checked.
fn without_looking_around(mut expect: Value) -> Option<Value> {
    let checks = expect.as_object_mut()?;
    let kept: Option<Vec<Value>> = match checks.get("tools_called") {
        Some(Value::String(tool)) => Some(vec![Value::String(tool.clone())]),
        Some(Value::Array(tools)) => Some(tools.clone()),
        _ => None,
    }
    .map(|tools| {
        tools
            .into_iter()
            .filter(|tool| !tool.as_str().is_some_and(only_looks_around))
            .collect()
    });
    match kept {
        Some(kept) if kept.is_empty() => {
            checks.remove("tools_called");
        }
        Some(kept) => {
            checks.insert("tools_called".to_string(), Value::Array(kept));
        }
        None => {}
    }
    (!checks.is_empty()).then_some(expect)
}

/// A case id from what the model called it: lowercase words joined by
/// hyphens, and no longer than a line of a listing has room for.
fn named(said: &str) -> String {
    let mut id = String::new();
    for c in said.trim().chars() {
        if c.is_ascii_alphanumeric() {
            id.push(c.to_ascii_lowercase());
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
        if id.len() >= 48 {
            break;
        }
    }
    id.trim_end_matches('-').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ActonAIError;
    use crate::prelude::ActorHost;
    use crate::stream::CollectedResponse;
    use serde_json::json;
    use std::time::Duration;

    #[test]
    fn a_reply_wrapped_in_prose_and_a_fence_is_read() {
        let reply = "Here is the check:\n```json\n{\"id\": \"Comment Count!\", \
                     \"expect\": {\"contains\": \"3\"}}\n```\nIt checks the number.";

        let check = read(reply).expect("a check");

        assert_eq!(check.id, "comment-count");
        assert_eq!(check.expect, json!({ "contains": "3" }));
    }

    #[test]
    fn a_proposal_does_not_demand_the_tools_a_turn_looked_around_with() {
        // The turn listed the folder before it read the file. A run that
        // opens the file directly is as right.
        let reply = r#"{"id": "rust-edition", "expect": {"contains": ["2024"],
            "tools_called": ["list_directory", "read_file"]}}"#;
        let check = read(reply).expect("a check");
        assert_eq!(
            check.expect,
            json!({ "contains": ["2024"], "tools_called": ["read_file"] })
        );

        // Nothing but looking around: the demand goes, the fact stays.
        let reply = r#"{"id": "x", "expect": {"contains": "2024", "tools_called": "glob"}}"#;
        assert_eq!(
            read(reply).expect("a check").expect,
            json!({ "contains": "2024" })
        );

        // A check of nothing else is no check.
        let reply = r#"{"id": "x", "expect": {"tools_called": ["list_directory", "update_plan"]}}"#;
        assert!(read(reply).is_err());

        // What a run must not call is left as the model wrote it.
        let reply = r#"{"id": "x", "expect": {"tools_not_called": ["glob"]}}"#;
        assert_eq!(
            read(reply).expect("a check").expect,
            json!({ "tools_not_called": ["glob"] })
        );
    }

    #[test]
    fn the_question_does_not_show_the_tools_a_turn_looked_around_with() {
        let about = About {
            tools: vec!["list_directory".to_string(), "read_file".to_string()],
            ..About::default()
        };
        let asked = question(&about);
        assert!(
            asked.contains("Tools the assistant called: read_file\n"),
            "{asked}"
        );
        assert!(asked.contains("Do not name a tool only because this turn called it"));
    }

    #[test]
    fn a_reply_with_no_check_is_not_a_suggestion() {
        assert!(read("I cannot tell.").is_err());
        assert!(read("{\"id\": \"x\"}").is_err());
        assert!(read("{\"id\": \"x\", \"expect\": {}}").is_err());
        assert!(read("} not json {").is_err());
    }

    #[test]
    fn a_name_is_made_of_plain_words_and_stays_short() {
        assert_eq!(named("  Refund: 5 days?  "), "refund-5-days");
        assert_eq!(named("---"), "");
        assert!(named(&"word ".repeat(40)).len() <= 48);
    }

    #[test]
    fn the_question_shows_the_turn_and_leaves_out_most_of_a_long_answer() {
        let about = About {
            earlier: (0..8)
                .map(|n| ("user".to_string(), format!("earlier message {n}")))
                .collect(),
            input: "And how many are comments?".to_string(),
            answer: Some(format!("START{}END", "x".repeat(10_000))),
            tools: vec!["bash".to_string()],
            failure: None,
        };

        let asked = question(&about);

        assert!(
            asked.contains("(2 earlier messages are not shown)"),
            "{asked}"
        );
        assert!(!asked.contains("earlier message 1\n"), "{asked}");
        assert!(asked.contains("earlier message 7"), "{asked}");
        assert!(asked.contains("And how many are comments?"), "{asked}");
        assert!(asked.contains("START") && asked.contains("END"), "{asked}");
        assert!(asked.contains("characters not shown"), "{asked}");
        assert!(
            asked.contains("Tools the assistant called: bash"),
            "{asked}"
        );
        assert!(asked.len() < 6_000, "{}", asked.len());
    }

    #[test]
    fn a_turn_that_failed_is_asked_about_as_one() {
        let about = About {
            input: "Deploy it.".to_string(),
            failure: Some("the tool round limit was reached".to_string()),
            ..About::default()
        };

        let asked = question(&about);

        assert!(asked.contains("did not answer"), "{asked}");
        assert!(
            asked.contains("the tool round limit was reached"),
            "{asked}"
        );
    }

    /// The actor with one asker already waiting on `turn`, as it is once a
    /// suggestion's turn has started.
    async fn waiting_on(
        runtime: &mut ActorRuntime,
        turn: &TurnId,
    ) -> (ActorHandle, tokio::sync::mpsc::Receiver<Suggested>) {
        #[acton_actor]
        struct Asker {
            heard: Option<tokio::sync::mpsc::Sender<Suggested>>,
        }
        let (heard, hears) = tokio::sync::mpsc::channel(1);
        let mut asker = runtime.new_actor::<Asker>();
        asker.model.heard = Some(heard);
        asker.act_on::<Suggested>(|actor, ctx| {
            let heard = actor.model.heard.clone();
            let suggested = ctx.message().clone();
            Reply::pending(async move {
                if let Some(heard) = heard {
                    let _ = heard.send(suggested).await;
                }
            })
        });
        let asker = asker.start().await;

        let mut actor = runtime.new_actor::<Suggestions>();
        actor
            .model
            .waiting
            .insert(turn.clone(), asker.create_envelope(None));
        handlers(&mut actor);
        (actor.start().await, hears)
    }

    #[tokio::test]
    async fn the_end_of_a_suggestions_turn_answers_whoever_asked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a runtime");
        let turn = TurnId::new();
        let (actor, mut hears) = waiting_on(&mut runtime, &turn).await;

        let mut response = CollectedResponse::new(
            "{\"id\": \"comments\", \"expect\": {\"contains\": \"3\"}}".to_string(),
            crate::messages::StopReason::EndTurn,
            0,
        );
        response.usage.input_tokens = 120;
        actor.send(TurnEnded::new(turn.clone(), Ok(response))).await;

        let suggested = tokio::time::timeout(Duration::from_secs(5), hears.recv())
            .await
            .expect("an answer in time")
            .expect("an answer");
        assert_eq!(suggested.usage.input_tokens, 120);
        assert!(
            matches!(&suggested.outcome, Outcome::Check(check) if check.id == "comments"),
            "{suggested:?}"
        );
    }

    #[tokio::test]
    async fn a_cancelled_turn_is_a_skipped_suggestion_and_a_failed_one_says_why() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("a runtime");
        let turn = TurnId::new();
        let (actor, mut hears) = waiting_on(&mut runtime, &turn).await;
        actor
            .send(TurnEnded::new(
                turn.clone(),
                Err(ActonAIError::turn_cancelled()),
            ))
            .await;
        let suggested = tokio::time::timeout(Duration::from_secs(5), hears.recv())
            .await
            .expect("an answer in time")
            .expect("an answer");
        assert_eq!(suggested.outcome, Outcome::Skipped);

        let turn = TurnId::new();
        let (actor, mut hears) = waiting_on(&mut runtime, &turn).await;
        actor
            .send(TurnEnded::new(
                turn,
                Err(ActonAIError::prompt_failed("the provider is down")),
            ))
            .await;
        let suggested = tokio::time::timeout(Duration::from_secs(5), hears.recv())
            .await
            .expect("an answer in time")
            .expect("an answer");
        assert!(
            matches!(&suggested.outcome, Outcome::Failed(why) if why.contains("provider is down")),
            "{suggested:?}"
        );
    }
}
