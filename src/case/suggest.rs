//! The actor that asks the model what a case should check.
//!
//! A check takes judgment: which fact makes an answer right. The proposal
//! comes from a model request of its own. That request is no part of the
//! conversation: it carries no tools, joins no history and leaves the turn
//! it is about as it was. It is a turn all the same, so it counts toward
//! spend and the runtime's cap like any other.
//!
//! One actor serves every conversation of a runtime. A suggestion is a turn
//! that reports to this actor, so nothing here waits on the model, and any
//! number of them can be on their way at once: [`Suggest`] starts the turn
//! and the [`TurnEnded`] it ends with answers whoever asked, with a
//! [`Suggested`]. [`SkipSuggestion`] stops one that nobody waits for any
//! more.
//!
//! ```
//! use acton_ai::case::suggest::{SuggestionOutcome, Suggest, Suggestions};
//! use acton_ai::prelude::*;
//! use acton_ai::record::RunRecord;
//!
//! async fn check_for(
//!     ai: &ActonAI,
//!     conversation: ConversationId,
//!     turn: &RunRecord,
//! ) -> anyhow_free::Result<()> {
//!     let suggestions = Suggestions::start(ai).await;
//!     let suggested = suggestions.ask(Suggest::of(conversation, turn)?).await?;
//!     match suggested.outcome {
//!         SuggestionOutcome::Check(check) => println!("{:?}", check.expect),
//!         SuggestionOutcome::Skipped => println!("skipped"),
//!         SuggestionOutcome::Failed(error) => println!("no check: {error}"),
//!         _ => {}
//!     }
//!     Ok(())
//! }
//! # mod anyhow_free { pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>; }
//! ```

use std::collections::HashMap;
use std::fmt;

use acton_reactive::prelude::*;
use serde_json::Value;

use super::{
    said_before, sent_first, text_of, CaseError, CaseErrorKind, Expect, Observed, Said, Speaker,
};
use crate::conversation::TurnEnded;
use crate::facade::ActonAI;
use crate::messages::Usage;
use crate::record::RunRecord;
use crate::secrets::Secrets;
use crate::types::{ConversationId, TurnId};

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

/// The turn a suggestion is asked about, as the model is shown it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct About {
    /// What was said before the turn, oldest first. What tools were given
    /// and returned is not in it.
    pub earlier: Vec<Said>,
    /// The turn's message.
    pub input: String,
    /// What the model answered, when it did.
    pub answer: Option<String>,
    /// The tools the turn called, in order.
    pub tools: Vec<String>,
    /// How the turn ended when it did not answer.
    pub failure: Option<String>,
}

impl About {
    /// A turn that was asked `input`, with nothing before it and no answer
    /// yet.
    #[must_use]
    pub fn new(input: impl Into<String>) -> Self {
        Self {
            input: input.into(),
            ..Self::default()
        }
    }

    /// The turn `record` is of.
    ///
    /// # Errors
    ///
    /// When the record holds no message of the person, or when the
    /// conversation before the turn holds a message that a case cannot.
    pub fn turn(record: &RunRecord) -> Result<Self, CaseError> {
        let answer = Observed::of(record).answer;
        let recorded = serde_json::to_value(record).map_err(|error| {
            CaseError::new(CaseErrorKind::NotRead {
                why: error.to_string(),
            })
        })?;
        Ok(Self {
            earlier: said_before(&recorded)?
                .into_iter()
                .filter(|said| said.role != Speaker::Tool && !said.content.is_empty())
                .map(|said| Said::new(said.role, said.content))
                .collect(),
            input: match record.meta["input"]["stdin"].as_str() {
                Some(input) => input.to_string(),
                // Kept by an application that says nothing about the run.
                None => text_of(&sent_first(&recorded)?.1["content"]),
            },
            answer: (!answer.is_empty()).then(|| answer.to_string()),
            tools: record
                .tool_calls
                .iter()
                .map(|call| call.name.clone())
                .collect(),
            failure: record.meta["error"].as_str().map(str::to_string),
        })
    }
}

/// A check the model proposed for a case, and a name for the case.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ProposedCheck {
    /// A short name for the case, in lowercase words joined by hyphens.
    /// `None` when the model gave none.
    pub id: Option<String>,
    /// What a right answer has to satisfy. Never empty.
    pub expect: Expect,
}

/// Asks for the check a case made from a turn should make. Answered with a
/// [`Suggested`] when the model has answered, failed or been skipped.
#[acton_message]
#[non_exhaustive]
pub struct Suggest {
    /// The conversation the turn is of. It comes back in the answer, for a
    /// front end that shows several.
    pub conversation: ConversationId,
    /// The ID of the suggestion, which is a turn of its own. New for every
    /// suggestion; [`SkipSuggestion`] names it.
    pub turn: TurnId,
    /// The turn the case is made from.
    pub about: About,
    /// The provider to ask. The runtime's default is asked when this is
    /// `None` or names a provider the runtime does not have.
    pub provider: Option<String>,
}

impl Suggest {
    /// Asks the runtime's default provider about a turn of `conversation`.
    #[must_use]
    pub fn new(conversation: ConversationId, about: About) -> Self {
        Self {
            conversation,
            turn: TurnId::new(),
            about,
            provider: None,
        }
    }

    /// Asks about the turn `record` is of, and asks the provider that
    /// turn's first request went to.
    ///
    /// # Errors
    ///
    /// As [`About::turn`].
    pub fn of(conversation: ConversationId, record: &RunRecord) -> Result<Self, CaseError> {
        let asked = Self::new(conversation, About::turn(record)?);
        Ok(match record.rounds.first() {
            Some(round) if !round.provider.is_empty() => asked.of_provider(&round.provider),
            _ => asked,
        })
    }

    /// Asks this provider.
    #[must_use]
    pub fn of_provider(mut self, name: impl Into<String>) -> Self {
        self.provider = Some(name.into());
        self
    }
}

impl Request for Suggest {
    type Response = Suggested;
}

/// Stops a suggestion nobody waits for any more. Its asker is answered
/// with [`SuggestionOutcome::Skipped`]. One that has already come is left as it is.
#[acton_message]
#[non_exhaustive]
pub struct SkipSuggestion {
    /// The suggestion, by [`Suggest::turn`].
    pub turn: TurnId,
}

impl SkipSuggestion {
    /// Skips the suggestion `turn`.
    #[must_use]
    pub const fn new(turn: TurnId) -> Self {
        Self { turn }
    }
}

/// How a suggestion came out.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SuggestionOutcome {
    /// The model proposed this.
    Check(ProposedCheck),
    /// It was skipped before the model answered, or the actor stopped.
    Skipped,
    /// The model did not answer, or answered with nothing usable.
    Failed(SuggestionError),
}

/// The answer to a [`Suggest`].
#[acton_message]
#[non_exhaustive]
pub struct Suggested {
    /// The conversation the suggestion is for.
    pub conversation: ConversationId,
    /// The suggestion, by [`Suggest::turn`].
    pub turn: TurnId,
    /// What came of it.
    pub outcome: SuggestionOutcome,
    /// What the request used, to show. Zero when the model did not answer.
    pub usage: Usage,
}

/// Why a suggestion holds no check.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SuggestionError {
    /// What went wrong.
    pub kind: SuggestionErrorKind,
}

/// What went wrong with a suggestion.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SuggestionErrorKind {
    /// The model did not answer.
    NoAnswer {
        /// Why, in the words of the turn's error.
        why: String,
    },
    /// A suggestion of this ID is already on its way.
    AlreadyAsked,
    /// The answer holds no JSON object.
    NoJson,
    /// The answer is not JSON.
    NotJson {
        /// Why, in the parser's words.
        why: String,
    },
    /// The answer names no check.
    NoCheck,
    /// The answer checks only that the turn looked around with some tool,
    /// which another right run may not do.
    OnlyLooksAround,
    /// The check or its name holds one of the runtime's keys or sign-in
    /// tokens. The value is not repeated here.
    HoldsASecret,
    /// The answer holds something that is no check of a case.
    NotChecks {
        /// Why, as [`Expect::from_json`] says it.
        why: String,
    },
}

impl From<SuggestionErrorKind> for SuggestionError {
    fn from(kind: SuggestionErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for SuggestionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind.fmt(f)
    }
}

impl fmt::Display for SuggestionErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAnswer { why } => f.write_str(why),
            Self::AlreadyAsked => f.write_str("a suggestion of this ID is already on its way"),
            Self::NoJson => f.write_str("the model's reply held no JSON object"),
            Self::NotJson { why } => write!(f, "the model's reply was not JSON: {why}"),
            Self::NoCheck => f.write_str("the model's reply named no check"),
            Self::OnlyLooksAround => f.write_str(
                "the model's reply checked only which tools the turn looked around with",
            ),
            Self::HoldsASecret => {
                f.write_str("the model's reply held one of your keys or sign-in tokens")
            }
            Self::NotChecks { why } => {
                write!(f, "the model's reply held a check that is not known: {why}")
            }
        }
    }
}

impl std::error::Error for SuggestionError {}

/// Asks models for the checks of cases. See [`Suggestions::start`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Suggestions;

/// Who waits for a suggestion, and for which conversation.
#[derive(Debug, Clone)]
struct Waiting {
    conversation: ConversationId,
    asker: OutboundEnvelope,
}

impl Waiting {
    /// Answers with what came of the suggestion `turn`.
    async fn answer(self, turn: TurnId, outcome: SuggestionOutcome, usage: Usage) {
        let suggested = Suggested {
            conversation: self.conversation,
            turn,
            outcome,
            usage,
        };
        self.asker.send(suggested).await;
    }
}

/// The actor's state: who is waiting for which suggestion.
#[acton_actor]
pub(super) struct Suggesting {
    /// The runtime suggestions are asked of. Set before the actor starts.
    ai: Option<ActonAI>,
    waiting: HashMap<TurnId, Waiting>,
}

impl Suggestions {
    /// Starts the actor that asks the models of `ai` for suggestions. Send
    /// the returned handle [`Suggest`].
    ///
    /// One serves every conversation of the runtime, and it stops with the
    /// runtime. Stopped sooner, it skips what is still on its way.
    pub async fn start(ai: &ActonAI) -> ActorHandle {
        let mut runtime = ai.runtime().clone();
        let mut actor = runtime.new_actor::<Suggesting>();
        Self::set_up(&mut actor, ai);
        actor.start().await
    }

    /// Makes `actor` ask the models of `ai`.
    pub(super) fn set_up(actor: &mut ManagedActor<Idle, Suggesting>, ai: &ActonAI) {
        actor.model.ai = Some(ai.clone());
        handlers(actor);
    }
}

/// Gives the actor its handlers.
fn handlers(actor: &mut ManagedActor<Idle, Suggesting>) {
    actor.mutate_on::<Suggest>(|actor, ctx| {
        let asked = ctx.message().clone();
        let waiting = Waiting {
            conversation: asked.conversation.clone(),
            asker: ctx.reply_envelope(),
        };
        let known = actor.model.waiting.contains_key(&asked.turn);
        let Some(ai) = actor.model.ai.clone().filter(|_| !known) else {
            let failed = SuggestionOutcome::Failed(SuggestionErrorKind::AlreadyAsked.into());
            return Reply::pending(waiting.answer(asked.turn, failed, Usage::default()));
        };
        actor.model.waiting.insert(asked.turn.clone(), waiting);

        let me = actor.handle().clone();
        let provider = asked
            .provider
            .filter(|name| ai.provider_names().any(|known| known == name));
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
        let Some(waiting) = actor.model.waiting.remove(&ended.turn_id) else {
            return Reply::ready();
        };
        let turn = ended.turn_id.clone();
        let (outcome, usage) = match &ended.result {
            Ok(response) => {
                let (reply, usage) = (response.text.clone(), response.usage);
                let secrets = actor.model.ai.as_ref().map(ActonAI::secret_source);
                return Reply::pending(async move {
                    // As they are now: a sign-in token can have been
                    // renewed since the turn was recorded.
                    let secrets = secrets.unwrap_or_default().now().await;
                    let outcome = read(&reply, &secrets).map_or_else(
                        |kind| SuggestionOutcome::Failed(kind.into()),
                        SuggestionOutcome::Check,
                    );
                    waiting.answer(turn, outcome, usage).await;
                });
            }
            Err(error) if error.is_turn_cancelled() => {
                (SuggestionOutcome::Skipped, Usage::default())
            }
            Err(error) => {
                let why = error.to_string();
                let failed = SuggestionErrorKind::NoAnswer { why };
                (SuggestionOutcome::Failed(failed.into()), Usage::default())
            }
        };
        Reply::pending(waiting.answer(turn, outcome, usage))
    });

    actor.act_on::<SkipSuggestion>(|actor, ctx| {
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

    // Nobody is left to hear of the turns still running, so they stop, and
    // whoever waits for one is told.
    actor.before_stop(|actor| {
        let ai = actor.model.ai.clone();
        let waiting: Vec<_> = actor.model.waiting.clone().into_iter().collect();
        Reply::pending(async move {
            for (turn, waiting) in waiting {
                if let Some(ai) = &ai {
                    ai.cancel_turn(&turn).await;
                }
                waiting
                    .answer(turn, SuggestionOutcome::Skipped, Usage::default())
                    .await;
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
        for said in &about.earlier[earlier..] {
            let role = match said.role {
                Speaker::User => "user",
                Speaker::Assistant => "assistant",
                Speaker::Tool => "tool",
            };
            asked.push_str(&format!("{role}: {}\n", shortened(&said.content)));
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
fn read(reply: &str, secrets: &Secrets) -> Result<ProposedCheck, SuggestionErrorKind> {
    let object = reply
        .find('{')
        .zip(reply.rfind('}'))
        .and_then(|(start, end)| reply.get(start..=end))
        .ok_or(SuggestionErrorKind::NoJson)?;
    let object: Value =
        serde_json::from_str(object).map_err(|error| SuggestionErrorKind::NotJson {
            why: error.to_string(),
        })?;
    // Before anything is said of what the reply holds.
    if secrets.are_in(&object) {
        return Err(SuggestionErrorKind::HoldsASecret);
    }
    let expect = match object.get("expect") {
        Some(expect) if expect.as_object().is_some_and(|checks| !checks.is_empty()) => expect,
        _ => return Err(SuggestionErrorKind::NoCheck),
    };
    let mut expect = Expect::from_json(expect).map_err(|error| SuggestionErrorKind::NotChecks {
        why: error.to_string(),
    })?;
    if expect.is_empty() {
        return Err(SuggestionErrorKind::NoCheck);
    }
    // Which tools a turn looks around with is not demanded of another.
    expect.tools_called.retain(|tool| !only_looks_around(tool));
    if expect.is_empty() {
        return Err(SuggestionErrorKind::OnlyLooksAround);
    }
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .map(named)
        .filter(|id| !id.is_empty());
    Ok(ProposedCheck { id, expect })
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
    use serde_json::json;

    fn checks(expect: Value) -> Expect {
        Expect::from_json(&expect).expect("checks")
    }

    /// `reply`, read by a runtime that knows no secrets.
    fn read_reply(reply: &str) -> Result<ProposedCheck, SuggestionErrorKind> {
        read(reply, &Secrets::default())
    }

    #[test]
    fn a_proposal_that_holds_a_key_is_refused_without_repeating_it() {
        let key = "sk-live-0123456789";
        let secrets = Secrets::new([key]);
        for reply in [
            json!({ "id": "x", "expect": { "contains": key } }),
            json!({ "id": format!("uses {key}"), "expect": { "contains": "3" } }),
            // No check either, and its error would name the field.
            json!({ "id": "x", "expect": { key: "3" } }),
        ] {
            let refused = read(&reply.to_string(), &secrets).expect_err("it is refused");
            assert_eq!(refused, SuggestionErrorKind::HoldsASecret);
            assert!(!format!("{refused} {refused:?}").contains(key));
        }
    }

    #[test]
    fn a_reply_wrapped_in_prose_and_a_fence_is_read() {
        let reply = "Here is the check:\n```json\n{\"id\": \"Comment Count!\", \
                     \"expect\": {\"contains\": \"3\"}}\n```\nIt checks the number.";

        let check = read_reply(reply).expect("a check");

        assert_eq!(check.id.as_deref(), Some("comment-count"));
        assert_eq!(check.expect, checks(json!({ "contains": "3" })));
    }

    #[test]
    fn a_proposal_does_not_demand_the_tools_a_turn_looked_around_with() {
        // The turn listed the folder before it read the file. A run that
        // opens the file directly is as right.
        let reply = r#"{"id": "rust-edition", "expect": {"contains": ["2024"],
            "tools_called": ["list_directory", "read_file"]}}"#;
        let check = read_reply(reply).expect("a check");
        assert_eq!(
            check.expect,
            checks(json!({ "contains": ["2024"], "tools_called": ["read_file"] }))
        );

        // Nothing but looking around: the demand goes, the fact stays.
        let reply = r#"{"id": "x", "expect": {"contains": "2024", "tools_called": "glob"}}"#;
        assert_eq!(
            read_reply(reply).expect("a check").expect,
            checks(json!({ "contains": "2024" }))
        );

        // A check of nothing else is no check.
        let reply = r#"{"id": "x", "expect": {"tools_called": ["list_directory", "update_plan"]}}"#;
        assert_eq!(read_reply(reply), Err(SuggestionErrorKind::OnlyLooksAround));

        // What a run must not call is left as the model wrote it.
        let reply = r#"{"id": "x", "expect": {"tools_not_called": ["glob"]}}"#;
        assert_eq!(
            read_reply(reply).expect("a check").expect,
            checks(json!({ "tools_not_called": ["glob"] }))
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
        assert_eq!(
            read_reply("I cannot tell."),
            Err(SuggestionErrorKind::NoJson)
        );
        assert_eq!(read_reply("} not json {"), Err(SuggestionErrorKind::NoJson));
        assert!(matches!(
            read_reply("{not json}"),
            Err(SuggestionErrorKind::NotJson { .. })
        ));
        for nothing in [
            r#"{"id": "x"}"#,
            r#"{"id": "x", "expect": {}}"#,
            r#"{"id": "x", "expect": {"contains": []}}"#,
        ] {
            assert_eq!(read_reply(nothing), Err(SuggestionErrorKind::NoCheck));
        }
        // A misspelled check would never run.
        assert!(matches!(
            read_reply(r#"{"id": "x", "expect": {"contain": "3"}}"#),
            Err(SuggestionErrorKind::NotChecks { why }) if why.contains("contain")
        ));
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
                .map(|n| Said::new(Speaker::User, format!("earlier message {n}")))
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
}
