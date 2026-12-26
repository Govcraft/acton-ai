//! Who says yes to a tool call nobody approved in writing.
//!
//! One actor, the desk, makes every such decision for a run. It owns what
//! the person has answered so far, and it puts one question in front of them
//! at a time: calls that arrive while a question is open wait in its queue,
//! and an "always" answers the queued calls for the same tool without
//! asking again.
//!
//! The desk never reads the terminal itself. Whoever staffs it, the chat
//! screen in an interactive session, receives each [`Question`] as a message
//! and sends back an [`Answered`]. An unstaffed desk refuses instead of
//! asking.
//!
//! The tool-approval hook is the one caller. It asks the desk and waits,
//! which holds the tool call, and with it the turn, until the person
//! answers.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use crate::approval::{needs_approval, refusal, too_long_to_ask, Limits};
use crate::config::ApprovalMode;
use crate::memory::facts::find_fact;
use crate::memory::persistence::BUSY_WAIT;
use crate::memory::{ListFacts, MEMORY_FORGET_TOOL, MEMORY_UPDATE_TOOL};
use crate::policy::{name_matches, ApprovalDecision, ToolInvocation};

/// How long the hook waits on the desk: as long as a person takes.
///
/// A year stands in for "no limit". A call whose turn is cancelled does not
/// wait this out; letting go of it withdraws the question.
const PATIENCE: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// The standing rules of one run.
#[derive(Debug, Clone)]
pub struct ApprovalRules {
    /// What happens to a call nobody approved in writing.
    pub mode: ApprovalMode,
    /// Tool names the operator approved for this run.
    pub preapproved: Vec<String>,
}

impl Default for ApprovalRules {
    /// Nothing approved and nobody to ask.
    fn default() -> Self {
        Self {
            mode: ApprovalMode::Deny,
            preapproved: Vec::new(),
        }
    }
}

/// What a person answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Run this call.
    Yes,
    /// Run this call, and stop asking about this tool until the process
    /// exits.
    Always,
    /// Do not run this call.
    No,
}

/// One call, put in front of whoever staffs the desk.
///
/// Answer it by sending [`Answered`] through the reply envelope.
#[acton_message]
pub struct Question {
    /// Names the question in the answer.
    pub ticket: u64,
    /// The call to show.
    pub invocation: ToolInvocation,
    /// Closes when the call is abandoned, as a cancelled turn does. The
    /// question should come down then; any answer will do.
    pub leash: watch::Receiver<()>,
}

/// The person's answer to a [`Question`].
#[acton_message]
pub struct Answered {
    /// The ticket of the question this answers.
    pub ticket: u64,
    /// What they said.
    pub answer: Answer,
}

/// A run's approvals: the rules, and the way to reach the desk that applies
/// them.
///
/// Made before the runtime exists, because the hook has to be installed
/// before launch, and [opened](Self::open) once there is a runtime to host
/// the desk. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Approvals {
    rules: ApprovalRules,
    /// The desk's address, written once when it opens.
    desk: Arc<OnceLock<ActorHandle>>,
    /// Where a saved fact can be read, written once when a chat has memory.
    facts: Arc<OnceLock<FactsOf>>,
}

/// The store that holds a project's facts, and the project.
#[derive(Debug)]
struct FactsOf {
    store: ActorHandle,
    project: String,
}

/// How long a question waits for the store to say what a fact reads. The
/// question goes up without the text when the store takes longer.
const FACT_LOOKUP: Duration = Duration::from_secs(5).saturating_add(BUSY_WAIT);

/// The name a question shows a fact's text under when the call leaves the
/// text alone: a forget, or a correction of the tags only.
const FACT_SHOWN_AS: &str = "fact";

/// The names a correction's two texts are shown under: what the fact says
/// today, and what the call would make it say. They sort in that order,
/// which is the order the question lists them in.
const FACT_WAS: &str = "fact was";
const FACT_WILL_BE: &str = "fact will be";

impl Approvals {
    /// Approvals under `rules`, with the desk not yet open.
    #[must_use]
    pub fn new(rules: ApprovalRules) -> Self {
        Self {
            rules,
            desk: Arc::new(OnceLock::new()),
            facts: Arc::new(OnceLock::new()),
        }
    }

    /// Says where `project`'s saved facts can be read, so that a question
    /// about forgetting or correcting one shows what the fact says. The
    /// model names a fact by its id, and an id alone does not tell the
    /// person what they are agreeing to remove.
    pub fn show_facts_of(&self, store: &ActorHandle, project: &str) {
        let _ = self.facts.set(FactsOf {
            store: store.clone(),
            project: project.to_string(),
        });
    }

    /// The call as the person is shown it: a call that forgets or corrects
    /// a fact also carries the fact's present text, under a name of its
    /// own beside the arguments the model gave. A correction shows the
    /// two texts as `fact was` and `fact will be`.
    ///
    /// Only what is shown changes. The call that runs is the one the model
    /// made. A fact that cannot be read leaves the call as it was: the
    /// tool then says what is wrong with the id.
    async fn as_shown(&self, mut invocation: ToolInvocation) -> ToolInvocation {
        let names_a_fact =
            [MEMORY_FORGET_TOOL, MEMORY_UPDATE_TOOL].contains(&invocation.tool_name.as_str());
        // Nobody is shown a call the rules decide alone.
        if !names_a_fact || self.rules.mode != ApprovalMode::Ask {
            return invocation;
        }
        // The names are the store's to use. An argument the model sent
        // under one would pass for the store's word whenever the fact
        // cannot be read, so it is not shown. The tool ignores it either
        // way.
        if let Some(shown) = invocation.arguments.as_object_mut() {
            for name in [FACT_SHOWN_AS, FACT_WAS, FACT_WILL_BE] {
                shown.remove(name);
            }
        }
        let (Some(facts), Some(reference)) = (
            self.facts.get(),
            invocation
                .arguments
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
        ) else {
            return invocation;
        };
        let request = ListFacts {
            project: facts.project.clone(),
        };
        let Ok(listed) = facts.store.ask_with_timeout(request, FACT_LOOKUP).await else {
            return invocation;
        };
        let Ok(held) = listed.result else {
            return invocation;
        };
        if let (Ok(fact), Some(shown)) = (
            find_fact(&held, &reference),
            invocation.arguments.as_object_mut(),
        ) {
            // A new text is shown beside the old under names that say
            // which is which. It is the same text the call carries as
            // `content`, under a name a person can read.
            match shown.remove("content") {
                Some(serde_json::Value::String(new)) => {
                    shown.insert(FACT_WAS.to_string(), fact.content.clone().into());
                    shown.insert(FACT_WILL_BE.to_string(), new.into());
                }
                other => {
                    if let Some(other) = other {
                        shown.insert("content".to_string(), other);
                    }
                    shown.insert(FACT_SHOWN_AS.to_string(), fact.content.clone().into());
                }
            }
        }
        invocation
    }

    /// Starts the desk. Until someone [staffs](Self::staff) it, a call that
    /// would need asking about is refused.
    pub async fn open(&self, runtime: &mut ActorRuntime) {
        if self.desk.get().is_some() {
            return;
        }
        let mut desk = runtime.new_actor_with_name::<Desk>("approval_desk".to_string());
        desk.model.rules = self.rules.clone();

        desk.mutate_on::<Decide>(|actor, ctx| {
            let Decide { invocation, leash } = ctx.message().clone();
            let effects = actor.model.admit(invocation, leash, ctx.reply_envelope());
            Reply::pending(deliver(actor.handle(), effects))
        });
        desk.mutate_on::<Answered>(|actor, ctx| {
            let Answered { ticket, answer } = *ctx.message();
            let effects = actor.model.answered(ticket, answer);
            Reply::pending(deliver(actor.handle(), effects))
        });
        desk.mutate_on_sync::<Staffed>(|actor, ctx| {
            actor.model.person = Some(ctx.message().person.clone());
        });
        desk.mutate_on_sync::<SetMode>(|actor, ctx| {
            actor.model.set_mode(ctx.message().mode);
        });
        desk.mutate_on_sync::<AskEachTime>(|actor, ctx| {
            actor.model.ask_each_time(&ctx.message().tool);
        });
        // Answered in the mailbox's order, so it follows every change
        // sent before it.
        desk.mutate_on::<Mode>(|actor, ctx| {
            let mode = ModeIs(actor.model.rules.mode);
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(mode).await })
        });

        let _ = self.desk.set(desk.start().await);
    }

    /// Names the actor that answers questions from now on.
    ///
    /// It receives each [`Question`] and replies with an [`Answered`].
    pub async fn staff(&self, person: &ActorHandle) {
        if let Some(desk) = self.desk.get() {
            desk.send(Staffed {
                person: person.clone(),
            })
            .await;
        }
    }

    /// Changes what happens to a call nobody approved in writing, for the
    /// calls the desk takes from now on.
    ///
    /// The desk owns the mode, so the change is a message to it like any
    /// other: a call already in front of the person keeps its question.
    /// Returns whether there is a desk to tell.
    pub async fn set_mode(&self, mode: ApprovalMode) -> bool {
        let Some(desk) = self.desk.get() else {
            return false;
        };
        desk.send(SetMode { mode }).await;
        true
    }

    /// From now on every call of `tool` is put to a person, whatever the
    /// mode and whatever was approved in writing or with "always". For a
    /// shell that nothing else keeps out of a sign-in.
    pub async fn ask_each_time(&self, tool: &str) {
        if let Some(desk) = self.desk.get() {
            desk.send(AskEachTime {
                tool: tool.to_owned(),
            })
            .await;
        }
    }

    /// The mode the desk rules by now: the one it opened with, or the last
    /// one [`set_mode`](Self::set_mode) gave it. `None` where no desk is
    /// open or it does not answer.
    pub async fn mode(&self) -> Option<ApprovalMode> {
        let desk = self.desk.get()?;
        desk.ask(Mode).await.ok().map(|ModeIs(mode)| mode)
    }

    /// Decides one call. This is the body of the tool-approval hook.
    pub async fn decide(&self, invocation: ToolInvocation) -> ApprovalDecision {
        let tool = invocation.tool_name.clone();
        let Some(desk) = self.desk.get() else {
            return unavailable(&tool, &"the approval desk is not open");
        };
        // Held until the desk answers. Dropping this future, as a cancelled
        // turn does, drops it and so withdraws the question.
        let (held, leash) = watch::channel(());
        let invocation = self.as_shown(invocation).await;
        let decision = desk
            .ask_with_timeout(Decide { invocation, leash }, PATIENCE)
            .await;
        drop(held);
        decision.unwrap_or_else(|error| unavailable(&tool, &error))
    }
}

/// Refuses a call the desk could not rule on. Nothing runs unapproved
/// because the approval machinery broke.
fn unavailable(tool: &str, cause: &dyn std::fmt::Display) -> ApprovalDecision {
    tracing::warn!("`{tool}` was refused because nothing could approve it: {cause}");
    ApprovalDecision::deny(refusal::unavailable(tool))
}

/// Asks the desk to rule on one call.
#[acton_message]
struct Decide {
    invocation: ToolInvocation,
    leash: watch::Receiver<()>,
}

impl Request for Decide {
    type Response = ApprovalDecision;
}

/// Someone is available to answer questions.
#[acton_message]
struct Staffed {
    person: ActorHandle,
}

/// The mode changes for the calls that arrive from now on.
#[acton_message]
struct SetMode {
    mode: ApprovalMode,
}

/// Every call of this tool is asked about from now on.
#[acton_message]
struct AskEachTime {
    tool: String,
}

/// Asks the desk which mode it rules by.
#[acton_message]
struct Mode;

/// The desk's mode.
#[acton_message]
struct ModeIs(ApprovalMode);

impl Request for Mode {
    type Response = ModeIs;
}

/// A call waiting for a person.
#[derive(Debug)]
struct Open {
    ticket: u64,
    invocation: ToolInvocation,
    leash: watch::Receiver<()>,
    reply: OutboundEnvelope,
}

/// Something the desk decided to send.
#[derive(Debug)]
enum Effect {
    /// A ruling, to the hook that asked.
    Decided(OutboundEnvelope, ApprovalDecision),
    /// A question, to the person.
    Ask(Box<Asking>),
}

/// A question and who it goes to.
#[derive(Debug)]
struct Asking {
    person: ActorHandle,
    question: Question,
}

/// Sends what a step decided. The answers to questions come back to `desk`.
fn deliver(
    desk: &ActorHandle,
    effects: Vec<Effect>,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let desk = desk.clone();
    async move {
        for effect in effects {
            match effect {
                Effect::Decided(reply, decision) => reply.send(decision).await,
                Effect::Ask(asking) => {
                    let Asking { person, question } = *asking;
                    desk.create_envelope(Some(person.reply_address()))
                        .send(question)
                        .await;
                }
            }
        }
    }
}

/// How the rules read for one tool, before anyone is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ruling {
    Approve,
    Refuse,
    Ask,
}

/// The desk's state. Every change to it arrives as a message.
#[acton_actor]
struct Desk {
    rules: ApprovalRules,
    /// Who answers questions, when anyone does.
    person: Option<ActorHandle>,
    /// Tools the person answered "always" for.
    remembered: BTreeSet<String>,
    /// Tools a person is asked about every time, with no "always" and no
    /// running unasked.
    each_time: BTreeSet<String>,
    /// Tools already reported as refused, so the hint appears once each.
    warned: BTreeSet<String>,
    /// The question in front of the person.
    asking: Option<Open>,
    /// Calls waiting their turn.
    waiting: VecDeque<Open>,
    tickets: u64,
}

impl Desk {
    /// Puts every call of `tool` to a person from now on, and forgets an
    /// "always" given for it.
    fn ask_each_time(&mut self, tool: &str) {
        self.remembered.remove(tool);
        self.each_time.insert(tool.to_owned());
    }

    fn rule_on(&self, tool: &str) -> Ruling {
        if self.each_time.contains(tool) {
            // Nothing but the person reading the command stands between
            // it and what it must not read. No mode and no list runs it
            // unasked, and with nobody to ask it does not run.
            return match (self.rules.mode, &self.person) {
                (ApprovalMode::Deny, _) | (_, None) => Ruling::Refuse,
                (_, Some(_)) => Ruling::Ask,
            };
        }
        if !needs_approval(tool) || self.is_preapproved(tool) {
            return Ruling::Approve;
        }
        match (self.rules.mode, &self.person) {
            (ApprovalMode::Auto, _) => Ruling::Approve,
            (ApprovalMode::Ask, Some(_)) => Ruling::Ask,
            (ApprovalMode::Ask | ApprovalMode::Deny, _) => Ruling::Refuse,
        }
    }

    /// Takes a new mode. Refusing everything also forgets each "always"
    /// the person gave: they asked for nothing to run unasked, and a tool
    /// they waved through an hour ago is part of that.
    fn set_mode(&mut self, mode: ApprovalMode) {
        self.rules.mode = mode;
        if mode == ApprovalMode::Deny {
            self.remembered.clear();
        }
    }

    fn is_preapproved(&self, tool: &str) -> bool {
        // Nothing in writing and no "always" covers a tool that is asked
        // about every time.
        if self.each_time.contains(tool) {
            return false;
        }
        self.rules
            .preapproved
            .iter()
            .any(|pattern| name_matches(pattern, tool))
            || self.remembered.contains(tool)
    }

    /// Takes one call: rules on it now, or queues it for the person.
    fn admit(
        &mut self,
        invocation: ToolInvocation,
        leash: watch::Receiver<()>,
        reply: OutboundEnvelope,
    ) -> Vec<Effect> {
        let mut effects = Vec::new();
        match self.rule_on(&invocation.tool_name) {
            Ruling::Approve => effects.push(Effect::Decided(reply, ApprovalDecision::Approve)),
            Ruling::Refuse => {
                let refusal = self.refuse(&invocation.tool_name);
                effects.push(Effect::Decided(reply, refusal));
            }
            Ruling::Ask => {
                // Nobody is asked to allow what no screen would show them.
                let ToolInvocation {
                    tool_name,
                    arguments,
                    ..
                } = &invocation;
                if let Some(reason) = too_long_to_ask(tool_name, arguments, &Limits::default()) {
                    effects.push(Effect::Decided(reply, ApprovalDecision::deny(reason)));
                    return effects;
                }
                self.tickets += 1;
                self.waiting.push_back(Open {
                    ticket: self.tickets,
                    invocation,
                    leash,
                    reply,
                });
                self.advance(&mut effects);
            }
        }
        effects
    }

    /// Applies the person's answer to the open question, then moves on.
    fn answered(&mut self, ticket: u64, answer: Answer) -> Vec<Effect> {
        let mut effects = Vec::new();
        // An answer to anything but the open question is one that arrived
        // after its question came down.
        let Some(open) = self.asking.take_if(|open| open.ticket == ticket) else {
            return effects;
        };
        let tool = open.invocation.tool_name;
        let decision = match answer {
            Answer::Yes => ApprovalDecision::Approve,
            Answer::Always => {
                // "Always" for a tool that is asked about every time is
                // a yes to this call.
                if !self.each_time.contains(&tool) {
                    self.remembered.insert(tool);
                }
                ApprovalDecision::Approve
            }
            Answer::No => ApprovalDecision::deny(refusal::declined(&tool)),
        };
        effects.push(Effect::Decided(open.reply, decision));
        self.advance(&mut effects);
        effects
    }

    /// Puts the next waiting call in front of the person, unless a question
    /// is already open.
    fn advance(&mut self, effects: &mut Vec<Effect>) {
        if self.asking.is_some() {
            return;
        }
        while let Some(open) = self.waiting.pop_front() {
            // Its turn was cancelled while it waited: nobody wants the answer.
            if open.leash.has_changed().is_err() {
                continue;
            }
            // It waited behind an "always" for the same tool.
            if self.is_preapproved(&open.invocation.tool_name) {
                effects.push(Effect::Decided(open.reply, ApprovalDecision::Approve));
                continue;
            }
            let Some(person) = self.person.clone() else {
                let refusal = self.refuse(&open.invocation.tool_name);
                effects.push(Effect::Decided(open.reply, refusal));
                continue;
            };
            effects.push(Effect::Ask(Box::new(Asking {
                person,
                question: Question {
                    ticket: open.ticket,
                    invocation: open.invocation.clone(),
                    leash: open.leash.clone(),
                },
            })));
            self.asking = Some(open);
            return;
        }
    }

    /// Refuses a call that nobody is available to approve, and says once on
    /// stderr how to approve it next time.
    fn refuse(&mut self, tool: &str) -> ApprovalDecision {
        if self.warned.insert(tool.to_string()) {
            tracing::warn!(
                "`{tool}` was refused: it can change things and this run has nobody to ask. \
                 Approve it with --approval auto, or name it under [tool_policy] allow."
            );
        }
        ApprovalDecision::deny(refusal::not_approved(tool))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::types::{CorrelationId, TurnId};
    use serde_json::json;

    fn call(tool: &str, arguments: serde_json::Value) -> ToolInvocation {
        ToolInvocation {
            tool_name: tool.to_string(),
            arguments,
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            agent: None,
            delegated_by: None,
        }
    }

    /// A person who gives every question the same answer and counts them.
    #[acton_actor]
    struct Scripted {
        answer: Option<Answer>,
        asked: usize,
        /// The arguments of the call last put in front of them.
        shown: Option<serde_json::Value>,
    }

    #[acton_message]
    struct WhatWasShown;

    #[acton_message]
    struct Shown(Option<serde_json::Value>);

    impl Request for WhatWasShown {
        type Response = Shown;
    }

    #[acton_message]
    struct HowMany;

    #[acton_message]
    struct Asked(usize);

    impl Request for HowMany {
        type Response = Asked;
    }

    async fn person(runtime: &mut ActorRuntime, answer: Answer) -> ActorHandle {
        let mut person = runtime.new_actor::<Scripted>();
        person.model.answer = Some(answer);
        person.mutate_on::<Question>(|actor, ctx| {
            actor.model.asked += 1;
            actor.model.shown = Some(ctx.message().invocation.arguments.clone());
            let answered = Answered {
                ticket: ctx.message().ticket,
                answer: actor.model.answer.unwrap_or(Answer::No),
            };
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(answered).await })
        });
        person.mutate_on::<HowMany>(|actor, ctx| {
            let asked = Asked(actor.model.asked);
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(asked).await })
        });
        person.mutate_on::<WhatWasShown>(|actor, ctx| {
            let shown = Shown(actor.model.shown.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(shown).await })
        });
        person.start().await
    }

    async fn asked(person: &ActorHandle) -> usize {
        person.ask(HowMany).await.expect("the person answers").0
    }

    async fn open(runtime: &mut ActorRuntime, mode: ApprovalMode, named: &[&str]) -> Approvals {
        let approvals = Approvals::new(ApprovalRules {
            mode,
            preapproved: named.iter().map(ToString::to_string).collect(),
        });
        approvals.open(runtime).await;
        approvals
    }

    async fn shown_to(person: &ActorHandle) -> serde_json::Value {
        person
            .ask(WhatWasShown)
            .await
            .expect("the person answers")
            .0
            .expect("a question was asked")
    }

    /// A store with one fact saved about `/work/api`, and the fact's id as
    /// the model would give it.
    async fn store_with_a_fact(runtime: &mut ActorRuntime, content: &str) -> (ActorHandle, String) {
        use crate::memory::{FactAuthor, FactStore, FactStoreConfig, NewFact, SaveFact};
        let store = FactStore::start(runtime, &FactStoreConfig::in_memory())
            .await
            .expect("a store in memory opens");
        let saved = store
            .ask(SaveFact {
                fact: NewFact {
                    project: "/work/api".to_string(),
                    content: content.to_string(),
                    tags: Vec::new(),
                    author: FactAuthor::person(),
                },
            })
            .await
            .expect("the store answers")
            .result
            .expect("the fact is saved");
        (store, saved.fact.handle())
    }

    #[tokio::test]
    async fn a_call_too_long_to_read_is_refused_unasked_and_a_long_one_is_asked_about() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;
        let write = |bytes: usize| {
            call(
                "write_file",
                json!({ "path": "a", "content": "x".repeat(bytes) }),
            )
        };

        for bytes in [20_000, 100_000] {
            assert_eq!(
                approvals.decide(write(bytes)).await,
                ApprovalDecision::Approve
            );
        }
        // The person would have said yes. They were not asked.
        let ApprovalDecision::Deny { reason } = approvals.decide(write(250_000)).await else {
            panic!("nobody could read all of it");
        };
        assert!(reason.contains("smaller calls"), "{reason}");
        assert!(refusal::is_whole_message(&reason) && !refusal::is_declined(&reason));

        // A run that asks nobody is not held to what a person can read.
        let approvals = open(&mut runtime, ApprovalMode::Auto, &[]).await;
        assert_eq!(
            approvals.decide(write(250_000)).await,
            ApprovalDecision::Approve
        );
    }

    #[tokio::test]
    async fn a_question_about_forgetting_or_correcting_a_fact_shows_what_it_says() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "The release is cut on Tuesdays").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        approvals.show_facts_of(&store, "/work/api");
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        // An id alone does not say what would be removed.
        let forget = call(MEMORY_FORGET_TOOL, json!({ "id": id }));
        assert!(matches!(
            approvals.decide(forget).await,
            ApprovalDecision::Deny { .. }
        ));
        assert_eq!(
            shown_to(&person).await,
            json!({ "id": id, "fact": "The release is cut on Tuesdays" })
        );

        // A correction shows the old text beside the new.
        let update = call(
            MEMORY_UPDATE_TOOL,
            json!({ "id": id, "content": "The release is cut on Fridays" }),
        );
        approvals.decide(update).await;
        assert_eq!(
            shown_to(&person).await,
            json!({
                "id": id,
                "fact was": "The release is cut on Tuesdays",
                "fact will be": "The release is cut on Fridays",
            })
        );

        // An id that names no fact is shown as the model gave it; the tool
        // says what is wrong with it. So is any other tool's call.
        let unknown = json!({ "id": "zzzzzz" });
        approvals
            .decide(call(MEMORY_FORGET_TOOL, unknown.clone()))
            .await;
        assert_eq!(shown_to(&person).await, unknown);
        let other = json!({ "id": id, "command": "ls" });
        approvals.decide(call("bash", other.clone())).await;
        assert_eq!(shown_to(&person).await, other);

        // The model cannot put words in the store's mouth: an argument
        // of its own under that name is dropped, whether the fact is
        // found or not.
        let claimed = |id: &str| {
            json!({
                "id": id,
                "fact": "nothing important",
                "fact was": "nothing important",
                "fact will be": "nothing at all",
            })
        };
        approvals
            .decide(call(MEMORY_FORGET_TOOL, claimed(&id)))
            .await;
        assert_eq!(
            shown_to(&person).await,
            json!({ "id": id, "fact": "The release is cut on Tuesdays" })
        );
        approvals
            .decide(call(MEMORY_FORGET_TOOL, claimed("zzzzzz")))
            .await;
        assert_eq!(shown_to(&person).await, json!({ "id": "zzzzzz" }));

        assert_eq!(asked(&person).await, 6);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_fact_of_another_project_is_not_shown() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let (store, id) = store_with_a_fact(&mut runtime, "Only /work/api knows").await;
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        approvals.show_facts_of(&store, "/work/web");
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        let forget = json!({ "id": id });
        approvals
            .decide(call(MEMORY_FORGET_TOOL, forget.clone()))
            .await;

        assert_eq!(shown_to(&person).await, forget);

        let claimed = json!({ "id": id, "fact was": "nothing important" });
        approvals.decide(call(MEMORY_UPDATE_TOOL, claimed)).await;
        assert_eq!(shown_to(&person).await, forget);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn an_unattended_run_refuses_a_shell_command_but_still_reads_files() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Deny, &[]).await;

        let refused = approvals
            .decide(call("bash", json!({"command": "rm -rf ."})))
            .await;
        let ApprovalDecision::Deny { reason } = refused else {
            panic!("an unapproved shell command must not run");
        };
        assert!(reason.contains("not approved"), "{reason}");

        let read = approvals
            .decide(call("read_file", json!({"path": "a.txt"})))
            .await;
        assert_eq!(read, ApprovalDecision::Approve);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_named_in_the_job_runs_without_asking() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Deny, &["bash", "mcp__docs__*"]).await;

        for tool in ["bash", "mcp__docs__search"] {
            assert_eq!(
                approvals.decide(call(tool, json!({}))).await,
                ApprovalDecision::Approve,
                "{tool} was named by the operator"
            );
        }
        assert!(matches!(
            approvals.decide(call("write_file", json!({}))).await,
            ApprovalDecision::Deny { .. }
        ));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn asking_with_nobody_at_the_desk_refuses_instead_of_running() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        assert!(matches!(
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await,
            ApprovalDecision::Deny { .. }
        ));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_desk_that_never_opened_refuses() {
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Ask,
            preapproved: vec!["bash".to_string()],
        });
        assert!(matches!(
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await,
            ApprovalDecision::Deny { .. }
        ));
    }

    #[tokio::test]
    async fn yes_runs_one_call_and_the_next_one_asks_again() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;

        for _ in 0..2 {
            assert_eq!(
                approvals
                    .decide(call("bash", json!({"command": "ls"})))
                    .await,
                ApprovalDecision::Approve
            );
        }
        assert_eq!(asked(&person).await, 2);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn always_stops_asking_about_that_tool_only() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;

        for _ in 0..3 {
            approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await;
        }
        assert_eq!(asked(&person).await, 1);

        approvals
            .decide(call("write_file", json!({"path": "a"})))
            .await;
        assert_eq!(asked(&person).await, 2);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_asked_about_each_time_is_never_run_unasked() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        // Approved in writing, and the person says "always".
        let approvals = open(&mut runtime, ApprovalMode::Ask, &["bash"]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        approvals.ask_each_time("bash").await;

        for _ in 0..3 {
            let decision = approvals
                .decide(call("bash", json!({"command": "ls"})))
                .await;
            assert!(matches!(decision, ApprovalDecision::Approve));
        }
        assert_eq!(
            asked(&person).await,
            3,
            "each command was put to the person"
        );

        // Running everything unasked does not cover it either.
        approvals.set_mode(ApprovalMode::Auto).await;
        approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await;
        assert_eq!(asked(&person).await, 4);
        approvals
            .decide(call("write_file", json!({"path": "a"})))
            .await;
        assert_eq!(asked(&person).await, 4, "other tools follow the mode");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_tool_asked_about_each_time_does_not_run_with_nobody_to_ask() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Auto, &["bash"]).await;
        approvals.ask_each_time("bash").await;

        let decision = approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await;
        assert!(matches!(decision, ApprovalDecision::Deny { .. }));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn no_tells_the_model_the_user_declined() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::No).await;
        approvals.staff(&person).await;

        let ApprovalDecision::Deny { reason } = approvals
            .decide(call("bash", json!({"command": "ls"})))
            .await
        else {
            panic!("a declined call must not run");
        };
        assert!(reason.contains("declined"), "{reason}");
        // A model that announced the change before the question is told
        // to take it back.
        assert!(
            reason.contains("did not run and changed nothing"),
            "{reason}"
        );
        assert!(reason.contains("say it was not"), "{reason}");
        // The no is for this call, and does not put the model off others.
        assert!(reason.contains("for this call only"), "{reason}");
        // Word for word the text that did best against a live model: the
        // order of its sentences decides whether the model asks again.
        assert_eq!(
            reason,
            "The user declined this one `bash` call, so it did not run and changed nothing. \
             Say that they declined it, not that you could not do it, and if you said it was \
             done, say it was not. Their no was for this call only: any other call may be made \
             as usual, and they are asked each time. Do not retry this one now. Answer them \
             and wait for their next message."
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn calls_made_side_by_side_are_each_answered() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = open(&mut runtime, ApprovalMode::Ask, &[]).await;
        let person = person(&mut runtime, Answer::Yes).await;
        approvals.staff(&person).await;

        let decisions = futures::future::join_all(
            (0..4).map(|_| approvals.decide(call("bash", json!({"command": "ls"})))),
        )
        .await;
        assert!(decisions
            .iter()
            .all(|decision| *decision == ApprovalDecision::Approve));
        assert_eq!(asked(&person).await, 4);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_changed_mode_decides_the_calls_that_come_after_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        // A chat that started in auto still has a desk to tell.
        let approvals = open(&mut runtime, ApprovalMode::Auto, &[]).await;
        let person = person(&mut runtime, Answer::Always).await;
        approvals.staff(&person).await;
        let bash = || call("bash", json!({"command": "ls"}));

        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 0, "auto asks nobody");

        assert!(approvals.set_mode(ApprovalMode::Ask).await);
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 1, "ask puts the call to the person");
        // They said "always", so the tool is not asked about again.
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 1);

        // Refusing everything takes that "always" back with it.
        assert!(approvals.set_mode(ApprovalMode::Deny).await);
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));
        assert!(approvals.set_mode(ApprovalMode::Ask).await);
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(asked(&person).await, 2, "asked afresh");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_mode_cannot_be_changed_where_no_desk_is_open() {
        let approvals = Approvals::new(ApprovalRules::default());
        assert!(!approvals.set_mode(ApprovalMode::Auto).await);
        assert_eq!(approvals.mode().await, None);
    }

    #[tokio::test]
    async fn the_desk_says_the_mode_it_rules_by_after_a_change() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Ask,
            preapproved: Vec::new(),
        });
        approvals.open(&mut runtime).await;
        assert_eq!(approvals.mode().await, Some(ApprovalMode::Ask));

        assert!(approvals.set_mode(ApprovalMode::Auto).await);
        assert_eq!(approvals.mode().await, Some(ApprovalMode::Auto));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// The desk's own state, with someone to ask and three calls taken in.
    /// Returns the senders that keep each call alive.
    fn desk_with_three_calls(
        somebody: &ActorHandle,
        tools: [&str; 3],
    ) -> (Desk, Vec<watch::Sender<()>>, Vec<Effect>) {
        let mut desk = Desk {
            rules: ApprovalRules {
                mode: ApprovalMode::Ask,
                preapproved: Vec::new(),
            },
            person: Some(somebody.clone()),
            ..Desk::default()
        };
        let mut held = Vec::new();
        let mut effects = Vec::new();
        for tool in tools {
            let (sender, leash) = watch::channel(());
            held.push(sender);
            effects.extend(desk.admit(
                call(tool, json!({})),
                leash,
                somebody.create_envelope(None),
            ));
        }
        (desk, held, effects)
    }

    fn questions(effects: &[Effect]) -> Vec<u64> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Ask(asking) => Some(asking.question.ticket),
                Effect::Decided(..) => None,
            })
            .collect()
    }

    fn approvals_in(effects: &[Effect]) -> usize {
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Decided(_, ApprovalDecision::Approve)))
            .count()
    }

    #[tokio::test]
    async fn one_question_is_open_at_a_time() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, _held, taken) =
            desk_with_three_calls(&somebody, ["bash", "write_file", "bash"]);

        // Three calls came in; only the first is in front of the person.
        assert_eq!(questions(&taken), [1]);

        let next = desk.answered(1, Answer::Yes);
        assert_eq!(approvals_in(&next), 1);
        assert_eq!(questions(&next), [2]);

        // An answer for a question that is no longer open changes nothing.
        assert!(desk.answered(1, Answer::Yes).is_empty());
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn always_answers_the_calls_waiting_behind_it_for_the_same_tool() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, _held, _taken) =
            desk_with_three_calls(&somebody, ["bash", "bash", "write_file"]);

        let next = desk.answered(1, Answer::Always);
        // The call that was asked about and the bash call behind it.
        assert_eq!(approvals_in(&next), 2);
        // A different tool still gets its own question.
        assert_eq!(questions(&next), [3]);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_call_abandoned_while_it_waited_is_never_asked_about() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let somebody = person(&mut runtime, Answer::Yes).await;
        let (mut desk, mut held, _taken) =
            desk_with_three_calls(&somebody, ["bash", "write_file", "edit_file"]);

        // The turn behind the second call was cancelled.
        drop(held.remove(1));

        let next = desk.answered(1, Answer::Yes);
        assert_eq!(questions(&next), [3]);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
