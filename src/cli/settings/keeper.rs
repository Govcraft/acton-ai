//! The actor a chat's settings belong to.
//!
//! One keeper per chat holds the [`Sheet`]: what every setting is now and
//! where it came from. A change is a message to it. The keeper checks the
//! change, writes the file when the change is to be saved, and then tells
//! the actor that owns what changed: the approval desk for the approval
//! mode, the conversation for how the model is sampled. Nothing else
//! writes the configuration file while the chat runs, and nothing reaches
//! into the desk or the conversation to change them from outside.
//!
//! A change that loosens what holds the model back is not carried out when
//! it is asked for. The keeper keeps it, answers with a [`Pending`] that
//! says what it means and which word confirms it, and carries it out only
//! when [`Confirm`] names that same change. What is confirmed is therefore
//! exactly what was shown, and a confirmation for anything else does
//! nothing.
//!
//! Each change that takes effect is also broadcast as a
//! [`SettingChanged`], for whoever shows or records the setup.

use std::fmt;
use std::path::PathBuf;

use acton_reactive::prelude::*;
use mti::prelude::*;

use super::{Keep, Live, Proposal, Sheet, When};
use crate::cli::approval::Approvals;
use crate::cli::config_file;
use crate::conversation::Conversation;
use crate::llm::SamplingParams;

/// Names one change that is waiting to be confirmed.
///
/// Example: `change_01h455vb4pex5vsknk084sn02q`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ChangeId(MagicTypeId);

impl ChangeId {
    const PREFIX: &'static str = "change";

    fn new() -> Self {
        Self(Self::PREFIX.create_type_id::<V7>())
    }
}

impl fmt::Display for ChangeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Asks for the settings as they stand.
#[acton_message]
pub(crate) struct Look;

impl Request for Look {
    type Response = Sheet;
}

/// Asks for one setting to change.
#[acton_message]
#[derive(PartialEq)]
pub(crate) struct Change {
    /// The setting, as the person named it.
    pub(crate) named: String,
    /// The value, as they typed it.
    pub(crate) value: String,
    pub(crate) keep: Keep,
}

impl Request for Change {
    type Response = Outcome;
}

/// Goes ahead with the change a [`Pending`] described.
#[acton_message]
pub(crate) struct Confirm {
    pub(crate) ticket: ChangeId,
}

impl Request for Confirm {
    type Response = Outcome;
}

/// Drops a change that was waiting to be confirmed.
#[acton_message]
pub(crate) struct Withdraw {
    pub(crate) ticket: ChangeId,
}

/// A setting changed. Broadcast once the change is in effect or saved.
#[acton_message]
pub(crate) struct SettingChanged {
    /// The setting's key in the configuration file, such as `cli.approval`.
    pub(crate) key: String,
    /// The new value as it would be typed, or `None` for its default.
    pub(crate) value: Option<String>,
    /// Whether the running chat is using the new value. `false` for a
    /// value that was saved for the next chat.
    pub(crate) in_effect: bool,
}

/// What became of a change.
#[acton_message]
pub(crate) enum Outcome {
    Changed(Changed),
    /// Not made, and why.
    Refused(String),
    /// Waiting for a typed word.
    Pending(Pending),
}

/// A change that was made.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Changed {
    pub(crate) name: &'static str,
    pub(crate) from: String,
    pub(crate) to: String,
    /// The file it was saved to, when it was saved.
    pub(crate) saved_to: Option<PathBuf>,
    /// Whether the chat it was made in is using it.
    pub(crate) in_effect: bool,
    /// Whether it counts for the turn that is running, as a change to
    /// approvals does, and not only from the next message.
    pub(crate) mid_turn: bool,
    /// Something the person should know about how it was saved.
    pub(crate) note: Option<String>,
}

/// A change that waits for a person to type a word.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pending {
    pub(crate) ticket: ChangeId,
    pub(crate) name: &'static str,
    pub(crate) from: String,
    pub(crate) to: String,
    /// What the change means, a sentence a line.
    pub(crate) means: Vec<String>,
    /// The word that confirms it.
    pub(crate) word: String,
}

/// What the keeper changes a chat through.
#[derive(Debug, Clone, Default)]
pub(crate) struct Reach {
    /// The run's approvals, when calls can be asked about.
    pub(crate) approvals: Option<Approvals>,
    /// The chat's conversation.
    pub(crate) conversation: Option<Conversation>,
    /// How the conversation was told to sample when it started.
    pub(crate) sampling: SamplingParams,
    /// Where a save to the configuration file takes its turn.
    pub(crate) turns: config_file::Turns,
}

/// The keeper's state. Every change to it arrives as a message.
#[acton_actor]
struct Keeper {
    sheet: Option<Sheet>,
    reach: Reach,
    /// The change waiting for its word.
    waiting: Option<(ChangeId, Proposal, Keep)>,
    /// The change being written to the file, and who asked for it. The
    /// write waits its turn off the mailbox, so the keeper goes on
    /// answering, and comes back as a [`Wrote`].
    saving: Option<(Proposal, OutboundEnvelope)>,
}

/// The write of a change to the configuration file is over.
#[acton_message]
struct Wrote {
    /// A note when the change was written without a lock against another
    /// save, or why it was not written.
    result: Result<Option<String>, String>,
}

/// What a step decided to do outside the keeper's own state.
#[derive(Debug, Default)]
struct Step {
    outcome: Option<Outcome>,
    /// What to tell the chat's other actors.
    live: Option<Live>,
    announce: Option<SettingChanged>,
    /// The change to write to the file before it counts as made.
    save: Option<Proposal>,
}

impl Step {
    fn refused(why: impl Into<String>) -> Self {
        Self {
            outcome: Some(Outcome::Refused(why.into())),
            ..Self::default()
        }
    }
}

impl Keeper {
    /// Takes a request for a change: refuses it, holds it for its word, or
    /// carries it out.
    fn change(&mut self, change: &Change) -> Step {
        // A new request replaces one that was waiting: the person moved on.
        self.waiting = None;
        if self.saving.is_some() {
            return Step::refused(STILL_SAVING);
        }
        let Some(sheet) = self.sheet.as_ref() else {
            return Step::refused("The settings are not available.");
        };
        let proposal = match sheet.propose(&change.named, &change.value, change.keep) {
            Ok(proposal) => proposal,
            Err(refusal) => return Step::refused(refusal.said()),
        };
        if let Some(loosening) = proposal.loosens.clone() {
            let ticket = ChangeId::new();
            let pending = Pending {
                ticket: ticket.clone(),
                name: proposal.name,
                from: proposal.from.clone(),
                to: proposal.to.clone(),
                means: loosening.means,
                word: loosening.word,
            };
            self.waiting = Some((ticket, proposal, change.keep));
            return Step {
                outcome: Some(Outcome::Pending(pending)),
                ..Step::default()
            };
        }
        self.go_ahead(proposal, change.keep)
    }

    /// Carries out the waiting change, if `ticket` names it.
    fn confirm(&mut self, ticket: &ChangeId) -> Step {
        if self.saving.is_some() {
            return Step::refused(STILL_SAVING);
        }
        match self.waiting.take() {
            Some((waiting, proposal, keep)) if waiting == *ticket => self.go_ahead(proposal, keep),
            other => {
                self.waiting = other;
                Step::refused("That change is no longer waiting. Nothing was changed.")
            }
        }
    }

    fn withdraw(&mut self, ticket: &ChangeId) {
        if self
            .waiting
            .as_ref()
            .is_some_and(|(waiting, ..)| waiting == ticket)
        {
            self.waiting = None;
        }
    }

    /// Carries a change out, or hands it over to be written first when it
    /// is to be saved: it counts as made only once it is in the file.
    fn go_ahead(&mut self, proposal: Proposal, keep: Keep) -> Step {
        // A mode with no desk to take it would be reported and not happen.
        if let Some(Live::Approval(_)) = proposal.live {
            if self.reach.approvals.is_none() {
                return Step::refused(
                    "approval cannot change in this chat: it started with nothing to ask.",
                );
            }
        }
        match keep {
            Keep::ThisChat => self.carry_out(&proposal, keep, None),
            Keep::Saved => Step {
                save: Some(proposal),
                ..Step::default()
            },
        }
    }

    /// The write of the change being saved is over.
    fn wrote(&mut self, proposal: &Proposal, result: &Result<Option<String>, String>) -> Step {
        match result {
            Ok(note) => self.carry_out(proposal, Keep::Saved, note.clone()),
            Err(why) => Step::refused(format!("{why} Nothing was changed.")),
        }
    }

    /// Counts a change as made. One to be saved is in the file by now.
    fn carry_out(&mut self, proposal: &Proposal, keep: Keep, note: Option<String>) -> Step {
        let Some(sheet) = self.sheet.as_mut() else {
            return Step::refused("The settings are not available.");
        };
        let saved_to = match keep {
            Keep::Saved => Some(sheet.file.clone()),
            Keep::ThisChat => None,
        };
        sheet.accept(proposal, keep);

        let live = proposal.live;
        match live {
            Some(Live::Effort(level)) => self.reach.sampling.reasoning_effort = level,
            Some(Live::Temperature(value)) => self.reach.sampling.temperature = value,
            Some(Live::Approval(_)) | None => {}
        }
        let in_effect = live.is_some() || (!sheet.in_chat && proposal.when == When::AtOnce);
        let key = sheet
            .entry(proposal.id)
            .and_then(super::Entry::key_shown)
            .unwrap_or_default();
        Step {
            outcome: Some(Outcome::Changed(Changed {
                name: proposal.name,
                from: proposal.from.clone(),
                to: proposal.to.clone(),
                saved_to,
                in_effect: live.is_some(),
                mid_turn: matches!(live, Some(Live::Approval(_))),
                note,
            })),
            live,
            announce: Some(SettingChanged {
                key,
                value: proposal.value.clone(),
                in_effect,
            }),
            save: None,
        }
    }
}

/// What a request is told while an earlier change is still being written.
const STILL_SAVING: &str = "An earlier change is still being saved. Try again in a moment.";

/// Writes the change a step handed over, off the mailbox, and sends the
/// keeper what became of it. The write waits its turn behind another
/// process for a few seconds at most, and the keeper answers everything
/// else meanwhile.
fn save(actor: &mut ManagedActor<Started, Keeper>, proposal: Proposal, reply: OutboundEnvelope) {
    let Some(file) = actor.model.sheet.as_ref().map(|sheet| sheet.file.clone()) else {
        return;
    };
    let turns = actor.model.reach.turns.clone();
    let edits = proposal.edits.clone();
    actor.model.saving = Some((proposal, reply));
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let result = config_file::apply(&turns, &file, &edits)
            .await
            .map_err(|error| error.to_string());
        keeper.send(Wrote { result }).await;
    });
}

/// Finishes a step in a handler: a change to be saved goes to be written,
/// and anything else is carried out and answered.
fn settle(
    actor: &mut ManagedActor<Started, Keeper>,
    mut step: Step,
    reply: OutboundEnvelope,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'static>> {
    if let Some(proposal) = step.save.take() {
        save(actor, proposal, reply);
        return Reply::ready();
    }
    Reply::pending(finish(actor, step, reply))
}

/// Carries out what a step decided: tells the owning actor, answers the
/// asker, and announces the change. In that order, so that by the time a
/// person reads "changed", it has been sent to whoever applies it.
fn finish(
    actor: &ManagedActor<Started, Keeper>,
    step: Step,
    reply: OutboundEnvelope,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    let reach = actor.model.reach.clone();
    let broker = actor.broker().clone();
    async move {
        match step.live {
            Some(Live::Approval(mode)) => {
                if let Some(approvals) = &reach.approvals {
                    approvals.set_mode(mode).await;
                }
            }
            Some(Live::Effort(_) | Live::Temperature(_)) => {
                if let Some(conversation) = &reach.conversation {
                    conversation.set_sampling(reach.sampling.clone()).await;
                }
            }
            None => {}
        }
        if let Some(outcome) = step.outcome {
            reply.send(outcome).await;
        }
        if let Some(changed) = step.announce {
            broker.broadcast(changed).await;
        }
    }
}

/// Starts the keeper of `sheet`.
pub(crate) async fn start(runtime: &mut ActorRuntime, sheet: Sheet, reach: Reach) -> ActorHandle {
    let mut keeper = runtime.new_actor_with_name::<Keeper>("settings_keeper".to_string());
    keeper.model.sheet = Some(sheet);
    keeper.model.reach = reach;

    // Looked at through a mutating handler, so the answer includes every
    // change sent before it.
    keeper.mutate_on::<Look>(|actor, ctx| {
        let sheet = actor.model.sheet.clone();
        let reply = ctx.reply_envelope();
        Reply::pending(async move {
            if let Some(sheet) = sheet {
                reply.send(sheet).await;
            }
        })
    });
    keeper.mutate_on::<Change>(|actor, ctx| {
        let step = actor.model.change(ctx.message());
        settle(actor, step, ctx.reply_envelope())
    });
    keeper.mutate_on::<Confirm>(|actor, ctx| {
        let step = actor.model.confirm(&ctx.message().ticket);
        settle(actor, step, ctx.reply_envelope())
    });
    keeper.mutate_on::<Wrote>(|actor, ctx| {
        let Some((proposal, reply)) = actor.model.saving.take() else {
            return Reply::ready();
        };
        let step = actor.model.wrote(&proposal, &ctx.message().result);
        Reply::pending(finish(actor, step, reply))
    });
    keeper.mutate_on_sync::<Withdraw>(|actor, ctx| {
        actor.model.withdraw(&ctx.message().ticket);
    });
    keeper.start().await
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::catalog::tests::{running, sheet_of, FILE};
    use super::*;

    /// The sheet of a chat, for the tests of what shows it.
    pub(crate) fn a_sheet() -> Sheet {
        sheet_of(FILE, Some(&running()))
    }

    /// What the keeper answers when asked to approve every tool call.
    pub(crate) fn a_pending_change() -> Outcome {
        let mut keeper = Keeper {
            sheet: Some(a_sheet()),
            ..Keeper::default()
        };
        keeper
            .change(&change("approval", "auto", Keep::ThisChat))
            .outcome
            .expect("an outcome")
    }

    use crate::actor_host::ActorHost;
    use crate::cli::approval::ApprovalRules;
    use crate::config::ApprovalMode;
    use crate::policy::{ApprovalDecision, ToolInvocation};
    use crate::types::{CorrelationId, TurnId};

    fn bash() -> ToolInvocation {
        ToolInvocation {
            tool_name: "bash".to_string(),
            arguments: serde_json::json!({"command": "ls"}),
            tool_call_id: "call_1".to_string(),
            correlation_id: CorrelationId::new(),
            turn_id: TurnId::new(),
            agent: None,
            delegated_by: None,
        }
    }

    /// A keeper whose sheet saves to a file in `folder`, and the approvals
    /// it changes.
    async fn keeper_in(
        runtime: &mut ActorRuntime,
        folder: &std::path::Path,
    ) -> (ActorHandle, Approvals, PathBuf) {
        let file = folder.join("config.toml");
        std::fs::write(&file, FILE).expect("the person's file");
        // The chat was started with `--approval deny`.
        let mut chat = running();
        chat.approval = ApprovalMode::Deny;
        let mut sheet = sheet_of(FILE, Some(&chat));
        sheet.file.clone_from(&file);
        let approvals = Approvals::new(ApprovalRules {
            mode: ApprovalMode::Deny,
            preapproved: Vec::new(),
        });
        approvals.open(runtime).await;
        let reach = Reach {
            approvals: Some(approvals.clone()),
            conversation: None,
            sampling: SamplingParams::default(),
            turns: config_file::Turns::kept_in(&folder.join("locks")),
        };
        (start(runtime, sheet, reach).await, approvals, file)
    }

    fn change(named: &str, value: &str, keep: Keep) -> Change {
        Change {
            named: named.to_string(),
            value: value.to_string(),
            keep,
        }
    }

    async fn ask(keeper: &ActorHandle, request: Change) -> Outcome {
        keeper.ask(request).await.expect("the keeper answers")
    }

    /// The file gives the provider its temperature, and the provider goes
    /// on sending it. Taking it out of the file is a change for the next
    /// chat, and the keeper says so instead of reporting a reset that
    /// did not happen.
    #[tokio::test]
    async fn a_reset_the_running_chat_cannot_take_is_reported_for_the_next_one() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let here = ask(&keeper, change("temperature", "default", Keep::ThisChat)).await;
        assert!(
            matches!(&here, Outcome::Refused(why) if why.contains("started with temperature 0.7")),
            "{here:?}"
        );
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);

        let Outcome::Changed(saved) =
            ask(&keeper, change("temperature", "default", Keep::Saved)).await
        else {
            panic!("saving it is a change");
        };
        assert!(!saved.in_effect, "this chat goes on with 0.7");
        assert_eq!(saved.saved_to.as_deref(), Some(file.as_path()));
        assert!(!std::fs::read_to_string(&file)
            .expect("there")
            .contains("temperature"));

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let temperature = sheet.find("temperature").expect("listed");
        assert_eq!(temperature.shown, "0.7");
        assert_eq!(temperature.next.as_deref(), Some("the provider's own"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_change_for_this_chat_reaches_the_desk_and_leaves_the_file_alone() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        // Loosening: nothing happens until the word is given.
        let Outcome::Pending(pending) =
            ask(&keeper, change("approval", "auto", Keep::ThisChat)).await
        else {
            panic!("auto approval has to be confirmed");
        };
        assert_eq!(pending.word, "auto");
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        let confirmed = keeper
            .ask(Confirm {
                ticket: pending.ticket,
            })
            .await
            .expect("the keeper answers");
        let Outcome::Changed(changed) = confirmed else {
            panic!("the confirmed change is made: {confirmed:?}");
        };
        assert_eq!(changed.to, "changes without asking");
        assert_eq!(changed.saved_to, None);
        assert!(changed.in_effect);
        // The answer came after the desk was told.
        assert_eq!(approvals.decide(bash()).await, ApprovalDecision::Approve);
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);

        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let approval = sheet.find("approval").expect("listed");
        assert_eq!(approval.source.shown(), "this chat");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_confirmation_only_counts_for_the_change_that_was_shown() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let Outcome::Pending(first) =
            ask(&keeper, change("approval", "auto", Keep::ThisChat)).await
        else {
            panic!("has to be confirmed");
        };
        // Another request takes its place, so the first word is void.
        let Outcome::Pending(second) = ask(&keeper, change("approval", "auto", Keep::Saved)).await
        else {
            panic!("has to be confirmed");
        };
        let stale = keeper
            .ask(Confirm {
                ticket: first.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(stale, Outcome::Refused(why) if why.contains("no longer waiting")));
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));

        // A withdrawn change cannot be confirmed afterwards either.
        keeper
            .send(Withdraw {
                ticket: second.ticket.clone(),
            })
            .await;
        let withdrawn = keeper
            .ask(Confirm {
                ticket: second.ticket,
            })
            .await
            .expect("the keeper answers");
        assert!(matches!(withdrawn, Outcome::Refused(_)));
        assert_eq!(std::fs::read_to_string(&file).expect("there"), FILE);
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_saved_change_is_in_the_file_before_it_is_reported() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;

        let outcome = ask(&keeper, change("context", "65,536", Keep::Saved)).await;
        let Outcome::Changed(changed) = outcome else {
            panic!("a valid change: {outcome:?}");
        };
        assert_eq!(changed.saved_to.as_deref(), Some(file.as_path()));
        assert!(!changed.in_effect, "a window is read when a chat starts");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("context_window_tokens = 65536"), "{text}");

        // The chat is still listed with the window it started with.
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let window = sheet.find("context").expect("listed");
        assert_eq!(window.shown, "131,072 tokens");
        assert_eq!(window.next.as_deref(), Some("65,536 tokens"));
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Another process is changing the file. The save waits for it off
    /// the keeper's mailbox: the keeper goes on answering, turns away a
    /// second change, and reports the first once it is written.
    #[tokio::test]
    async fn the_keeper_goes_on_answering_while_a_save_waits_its_turn() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        let turns = config_file::Turns::kept_in(&folder.path().join("locks"));
        let elsewhere = turns.held_elsewhere(&file);

        let saving = ask(&keeper, change("context", "65,536", Keep::Saved));
        let meanwhile = async {
            let sheet = keeper.ask(Look).await.expect("the keeper answers");
            let second = ask(&keeper, change("summaries", "off", Keep::Saved)).await;
            let text = std::fs::read_to_string(&file).expect("there");
            drop(elsewhere);
            (sheet, second, text)
        };
        let (first, (sheet, second, text)) = tokio::join!(saving, meanwhile);

        assert_eq!(sheet.find("context").expect("listed").next, None);
        assert!(
            matches!(&second, Outcome::Refused(why) if why.contains("still being saved")),
            "{second:?}"
        );
        assert_eq!(text, FILE, "nothing was written while the file was held");
        assert!(matches!(first, Outcome::Changed(_)), "{first:?}");
        let text = std::fs::read_to_string(&file).expect("there");
        assert!(text.contains("context_window_tokens = 65536"), "{text}");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    #[tokio::test]
    async fn a_change_that_cannot_be_saved_is_not_made_at_all() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, approvals, file) = keeper_in(&mut runtime, folder.path()).await;
        // The person broke the file by hand while the chat was open.
        std::fs::write(&file, "[cli\n").expect("written");

        let outcome = ask(&keeper, change("approval", "ask", Keep::Saved)).await;
        assert!(
            matches!(&outcome, Outcome::Refused(why) if why.contains("not valid TOML")),
            "{outcome:?}"
        );
        // Neither the chat nor the sheet took the value.
        assert!(matches!(
            approvals.decide(bash()).await,
            ApprovalDecision::Deny { .. }
        ));
        let sheet = keeper.ask(Look).await.expect("the keeper answers");
        let approval = sheet.find("approval").expect("listed");
        assert_eq!(approval.value.as_deref(), Some("deny"));
        assert_eq!(approval.source.shown(), "config file");
        assert_eq!(std::fs::read_to_string(&file).expect("there"), "[cli\n");
        runtime.shutdown_all().await.expect("a clean shutdown");
    }

    /// Hears what the keeper announces.
    #[acton_actor]
    struct Listener {
        heard: Vec<SettingChanged>,
    }

    #[acton_message]
    struct Heard;

    #[acton_message]
    struct All(Vec<SettingChanged>);

    impl Request for Heard {
        type Response = All;
    }

    #[tokio::test]
    async fn every_change_is_announced_with_whether_the_chat_is_using_it() {
        let (_host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let folder = tempfile::tempdir().expect("a folder");
        let (keeper, _approvals, _file) = keeper_in(&mut runtime, folder.path()).await;
        let mut listener = runtime.new_actor::<Listener>();
        listener.mutate_on_sync::<SettingChanged>(|actor, ctx| {
            actor.model.heard.push(ctx.message().clone());
        });
        listener.mutate_on::<Heard>(|actor, ctx| {
            let all = All(actor.model.heard.clone());
            let reply = ctx.reply_envelope();
            Reply::pending(async move { reply.send(all).await })
        });
        listener.handle().subscribe::<SettingChanged>().await;
        let listener = listener.start().await;

        ask(&keeper, change("temperature", "0.2", Keep::ThisChat)).await;
        ask(&keeper, change("summaries", "off", Keep::Saved)).await;
        // A refused change is not a change.
        ask(&keeper, change("temperature", "hot", Keep::ThisChat)).await;
        runtime
            .broker()
            .ask(FlushBroadcasts)
            .await
            .expect("the broker answers");

        let All(heard) = listener.ask(Heard).await.expect("the listener answers");
        let heard: Vec<(&str, Option<&str>, bool)> = heard
            .iter()
            .map(|change| {
                (
                    change.key.as_str(),
                    change.value.as_deref(),
                    change.in_effect,
                )
            })
            .collect();
        assert_eq!(
            heard,
            [
                ("providers.local.temperature", Some("0.2"), true),
                ("context.auto_compact", Some("off"), false),
            ]
        );
        runtime.shutdown_all().await.expect("a clean shutdown");
    }
}
