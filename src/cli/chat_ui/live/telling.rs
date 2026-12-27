//! Tells the screen how the open chat stands, each time it changes.
//!
//! The session shows the chat. What the terminal says besides it has to be
//! asked for: what was spent, what the turn's record says, and which
//! instruction file waits for the person. That is asked here, between the
//! two, so that the screen never waits for it and gets it together with
//! what it belongs to.

use std::sync::Arc;

use acton_reactive::prelude::*;
use futures::future::BoxFuture;
use futures::FutureExt as _;
use tokio::sync::{mpsc, watch, Mutex};

use super::super::agents_md::{AgentsDesk, FileQuestion, Said};
use super::super::receipt::{Plans, Receipt, Spends};
use super::super::screen::{Latest, Over};
use super::super::text::Line;
use super::super::{pictures, sources};
use super::{failure_lines, AskAboutFile, Say, Seen};
use crate::agreements::FileShown;
use crate::cli::chat_records::ChatRecords;
use crate::cli::settings::keeper::PersonSpoke;
use crate::cli::setup;
use crate::facade::ActonAI;
use crate::memory::{claims_a_change_it_did_not_make, MEMORY_UNCHANGED_NOTE};
use crate::record::TurnReceipt;
use crate::session::row::{RowId, What};
use crate::session::sessions::Session;
use crate::session::view::{EndedTurn, Step, View, Without};
use crate::types::TurnId;

/// Whom to ask. The loop answers the chat's commands from the same.
pub(super) struct Sources {
    pub(super) ai: ActonAI,
    pub(super) chat: Session,
    pub(super) screen: ActorHandle,
    /// What keeps a record of each turn, when turns are recorded.
    pub(super) records: Option<ChatRecords>,
    /// Whether the model can change the project's memory.
    pub(super) memory: bool,
    /// The project's instruction files, when the chat uses them.
    pub(super) agents: Option<AgentsDesk>,
    /// Who keeps this chat's settings, and the person's no to what the model
    /// proposed.
    pub(super) keeper: Option<ActorHandle>,
    /// Held while the person is asked about files, so that they are asked
    /// about each once.
    pub(super) asking: Mutex<()>,
}

/// What of the chat was passed on.
struct Passed {
    /// How much the person has said that the model has.
    spoken: usize,
    errand: Option<RowId>,
    /// The turn whose left out files were spoken of.
    begun: Option<RowId>,
    ended: Option<TurnId>,
}

/// A turn that ended, and the chat as it was then.
type JustEnded = (Arc<EndedTurn>, View);

/// Runs until `closed` says that the chat is, and passes on how it was left.
pub(super) async fn tell(told: Arc<Sources>, mut closed: watch::Receiver<()>) {
    let mut views = told.chat.watch();
    let mut passed = Passed {
        spoken: spoken(&told.chat.view()),
        errand: None,
        begun: None,
        ended: None,
    };
    // Asked before anything is written, so that the first message goes out
    // with what the person decided.
    let mut asking: Option<BoxFuture<'_, ()>> = Some(told.settle_files().boxed());
    let mut waited = false;
    // How the chat is opened is passed on too.
    let mut opening = true;
    let mut recording: Option<BoxFuture<'_, ()>> = None;
    loop {
        let leaving = !std::mem::take(&mut opening)
            && tokio::select! {
                changed = views.changed() => changed.is_err(),
                _ = closed.changed() => true,
                () = done(&mut asking) => {
                    asking = None;
                    continue;
                }
                () = done(&mut recording) => {
                    recording = None;
                    continue;
                }
            };
        let view = views.borrow_and_update().clone();
        let waits = !view.asked_files.is_empty();
        if waits && asking.is_none() {
            asking = Some(told.settle_files().boxed());
        } else if waited && !waits {
            // The turn waits no longer. The question goes with it.
            asking = None;
        }
        waited = waits;
        if let Some(ended) = told.pass_on(view, &mut passed).await {
            // What is left to say of the turn before comes first.
            if let Some(before) = recording.take() {
                before.await;
            }
            recording = Some(told.say_the_rest(ended).boxed());
        }
        if leaving {
            break;
        }
    }
    drop(asking);
    if let Some(recording) = recording {
        recording.await;
    }
}

/// Ends when `work` does, and never while there is none.
async fn done(work: &mut Option<BoxFuture<'_, ()>>) {
    match work {
        Some(work) => work.await,
        None => std::future::pending().await,
    }
}

/// How much the person has said that the model has.
fn spoken(view: &View) -> usize {
    let rows = view.rows.iter().map(|row| match &row.what {
        What::Question(_) | What::Command(_) => 1,
        What::Answer(answer) => answer.added.len(),
        _ => 0,
    });
    let added = view.turn.as_ref().map_or(0, |turn| turn.added.len());
    rows.sum::<usize>() + added + usize::from(view.command.is_some())
}

impl Sources {
    /// Passes one view on, with what belongs to it. Returns the turn that
    /// ended with it.
    async fn pass_on(&self, view: View, passed: &mut Passed) -> Option<JustEnded> {
        let errand = view.errand.as_ref().map(|errand| errand.row.clone());
        let spoken = spoken(&view);
        let spoke = spoken > passed.spoken || errand.is_some() && errand != passed.errand;
        passed.spoken = spoken;
        passed.errand = errand;
        if spoke {
            // What the person said no to may be proposed again once they
            // have spoken: "all right, do it" has to work.
            if let Some(keeper) = &self.keeper {
                keeper.send(PersonSpoke).await;
            }
        }

        let last = view.last_turn.clone();
        let ended = last.filter(|last| passed.ended.as_ref() != Some(&last.turn));
        let running = view.turn.as_ref();
        let running = running.filter(|turn| turn.step != Step::Sending);
        // The last turn that began, which is the one that runs.
        let begun = running.map(|turn| &turn.row);
        let begun = begun.or_else(|| ended.as_ref().map(|ended| &ended.row));
        let begun = begun.filter(|row| passed.begun.as_ref() != Some(row));
        let mut said = Vec::new();
        if let Some(row) = begun {
            passed.begun = Some(row.clone());
            if let Some(agents) = &self.agents {
                let left_out = agents.left_out().await.into_iter();
                said.extend(left_out.map(|line| Line::dim(format!("  {line}"))));
            }
        }
        let over = match &ended {
            Some(ended) => {
                passed.ended = Some(ended.turn.clone());
                Some(self.over(ended).await)
            }
            None => None,
        };
        let latest = Latest {
            view: view.clone(),
            said,
            over,
        };
        self.screen.send(Seen(latest)).await;
        ended.map(|ended| (ended, view))
    }

    /// What goes under a turn that ended.
    async fn over(&self, last: &EndedTurn) -> Over {
        let recorded = last.record.as_ref().and_then(|record| record.as_ref().ok());
        let receipt = recorded.map(|recorded| receipt_of(&recorded.receipt, &recorded.file));
        let answered = last.result.as_ref().ok();
        // What the turn was made with, held against the turn before it.
        let (earlier, setups) = recorded.map_or((None, &[][..]), |recorded| {
            let earlier = recorded.earlier_setup.as_ref();
            (earlier, &recorded.receipt.setups[..])
        });
        let mut notes: Vec<Line> = setup::said_of_turn(earlier, setups)
            .into_iter()
            .map(|said| Line::dim(format!("  {said}")))
            .collect();
        // What the turn did is known from its calls, whatever its answer
        // says of them.
        if self.memory && answered.is_some_and(claims_a_change_it_did_not_make) {
            notes.push(Line::dim(format!("  {MEMORY_UNCHANGED_NOTE}")));
        }
        let went_without = answered.and_then(|response| response.images_left_out.as_ref());
        notes.extend(went_without.and_then(pictures::answered_without));
        // The pages the turn drew on, from its calls: the record's when
        // there is one, since a turn that failed or was stopped has no
        // answer to read them from.
        let drew_on = match (&receipt, answered) {
            (Some(receipt), _) => receipt.sources().to_vec(),
            (None, Some(response)) => crate::tools::sources(&response.tool_calls),
            (None, None) => Vec::new(),
        };
        Over {
            row: last.row.clone(),
            failure: match &last.result {
                Err(failure) if !failure.is_turn_cancelled() => failure_lines(failure),
                _ => Vec::new(),
            },
            used: answered.map(|response| {
                let used = &response.usage;
                let sent = used.input_tokens + used.cache_read_tokens + used.cache_creation_tokens;
                (sent, used.output_tokens)
            }),
            brief: receipt.as_ref().map(Receipt::brief),
            spend: self.spend().await,
            plans: self.plans().await,
            setup: setups.first().map(|setup| setup.id().short()),
            notes,
            sources: sources::lines(&drew_on),
        }
    }

    /// What is said once a turn is over and drawn. Its record has been
    /// written as the turn went, and this waits for the last write.
    async fn say_the_rest(&self, (last, view): JustEnded) {
        if let Some(records) = &self.records {
            let without = view.went_without.iter().find_map(|without| match without {
                Without::Record(why) => Some(why.to_string()),
                _ => None,
            });
            let kept = match (&last.record, without) {
                (_, Some(why)) => Err(why),
                (Some(Err(why)), None) => Err(why.to_string()),
                _ => records.kept(&last.turn).await,
            };
            let said =
                kept.unwrap_or_else(|why| Some(format!("This turn's record was not kept: {why}")));
            if let Some(said) = said {
                self.say(vec![Line::dim(format!("  {said}"))]).await;
            }
        }
        // The model can say goodbye; only the person ends the chat.
        if last.said_goodbye {
            self.say(vec![Line::dim("  The chat stays open. Ctrl+D leaves.")])
                .await;
        }
    }

    pub(super) async fn say(&self, lines: Vec<Line>) {
        self.screen.send(Say { lines }).await;
    }

    /// Asks about each instruction file that waits for the person's word.
    async fn settle_files(&self) {
        let Some(desk) = &self.agents else { return };
        let _one = self.asking.lock().await;
        while let Some((shown, question)) = desk.next().await {
            self.ask_about(desk, shown, question).await;
        }
    }

    /// Puts files to the person again, those they answered about included.
    pub(super) async fn ask_again(&self, desk: &AgentsDesk, files: Vec<(FileShown, FileQuestion)>) {
        let _one = self.asking.lock().await;
        for (shown, question) in files {
            self.ask_about(desk, shown, question).await;
        }
    }

    /// Puts one file to the person and passes their word on. The question
    /// leaves the screen when this is given up.
    async fn ask_about(&self, desk: &AgentsDesk, shown: FileShown, question: FileQuestion) {
        let (over, mut said) = mpsc::channel(1);
        let (_held, leash) = watch::channel(());
        let ask = AskAboutFile {
            question,
            over,
            leash,
        };
        self.screen.send(ask).await;
        // Closed without a word: the terminal is gone.
        let said = said.recv().await.unwrap_or(Said::Later);
        if let Some(note) = desk.answered(shown, said).await {
            self.say(vec![Line::dim(format!("  {note}"))]).await;
        }
    }

    /// What has been spent, for the status row.
    ///
    /// Against a cap, it is what the cap counts. Without one, it is what
    /// this chat's requests cost, once there are any. Nothing when that is
    /// not known: a provider that answered has no price.
    pub(super) async fn spend(&self) -> Spends {
        let usage = self.ai.usage().await;
        usage.map_or_else(
            |_| Spends::default(),
            |usage| Spends::of(&usage, self.ai.provider_names()),
        )
    }

    /// What each provider that is a ChatGPT plan has used, for the status
    /// row and the receipt. Empty when no provider is one, and when the
    /// books cannot be read.
    pub(super) async fn plans(&self) -> Plans {
        let plans: Vec<String> = self
            .ai
            .provider_names()
            .filter(|name| self.ai.uses_chatgpt_plan(name))
            .collect();
        if plans.is_empty() {
            return Plans::new();
        }
        match self.ai.usage().await {
            Ok(usage) => usage.plan_use(plans.iter().map(String::as_str)),
            Err(_) => Plans::new(),
        }
    }

    /// What the last turn took, for `/receipt`. With no turn in this
    /// sitting it is the last one on record: an earlier sitting's, or a
    /// one-shot message's.
    pub(super) async fn receipt(&self) -> Option<Receipt> {
        let records = self.records.as_ref()?;
        let view = self.chat.view();
        let Some(last) = &view.last_turn else {
            let last = records.last().await?;
            let receipt = TurnReceipt::of(&last.turn, &last.record);
            return Some(Receipt::of(receipt, Ok(last.file)));
        };
        let recorded = match &last.record {
            Some(Ok(recorded)) => recorded,
            Some(Err(why)) => return Some(Receipt::unrecorded(&last.turn, why.to_string())),
            None => {
                let without = view.went_without.iter().find_map(|without| match without {
                    Without::Record(why) => Some(why.to_string()),
                    _ => None,
                });
                let why = without.unwrap_or_else(|| "a tool of it still runs".to_string());
                return Some(Receipt::unrecorded(&last.turn, why));
            }
        };
        let receipt = receipt_of(&recorded.receipt, &recorded.file);
        Some(match records.kept(&last.turn).await {
            Ok(_) => receipt,
            Err(why) => receipt.not_kept(why),
        })
    }
}

fn receipt_of(receipt: &TurnReceipt, file: &std::path::Path) -> Receipt {
    Receipt::of(receipt.clone(), Ok(file.to_path_buf()))
}
