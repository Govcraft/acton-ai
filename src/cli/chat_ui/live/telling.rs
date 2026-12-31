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
use tokio::sync::{watch, Mutex};

use super::super::agents_md::{AgentsDesk, FileQuestion};
use super::super::receipt::{Plans, Receipt, Spends};
use super::super::screen::{Latest, Over};
use super::super::skills::Skills;
use super::super::slash::Place;
use super::super::text::{Line, Tone};
use super::super::{pictures, sources};
use super::{failure_lines, word_about, Say, Seen};
use crate::agreements::FileShown;
use crate::cli::agents::AgentDesk;
use crate::cli::chat_records::ChatRecords;
use crate::cli::output::CUT_OFF_IN_CHAT;
use crate::cli::setup;
use crate::facade::ActonAI;
use crate::memory::{claims_a_change_it_did_not_make, MEMORY_UNCHANGED_NOTE};
use crate::record::{Recorded, SetupNews, TurnReceipt};
use crate::session::row::{RowId, What};
use crate::session::sessions::Session;
use crate::session::view::{EndedTurn, Step, View, Without};
use crate::stream::CollectedResponse;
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
    /// The agents the chat can run as.
    pub(super) runs_as: Option<AgentDesk>,
    /// Whose chat it is.
    pub(super) place: Place,
    /// Who keeps this chat's settings.
    pub(super) keeper: Option<ActorHandle>,
    /// Held while the person is asked about files, so that they are asked
    /// about each once.
    pub(super) asking: Mutex<()>,
}

/// What of the chat was passed on.
struct Passed {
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

impl Sources {
    /// Passes one view on, with what belongs to it. Returns the turn that
    /// ended with it.
    async fn pass_on(&self, view: View, passed: &mut Passed) -> Option<JustEnded> {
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
                Some(self.over(ended, &view).await)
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
    async fn over(&self, last: &EndedTurn, view: &View) -> Over {
        let recorded = last.record.as_ref().and_then(|record| record.as_ref().ok());
        let receipt = recorded.map(receipt_of);
        let answered = last.result.as_ref().ok();
        // What the turn was made with, held against the turn before it.
        let (earlier, setups) = recorded.map_or((None, &[][..]), |recorded| {
            let earlier = recorded.earlier_setup.as_ref();
            (earlier, &recorded.receipt.setups[..])
        });
        // The chat's own provider did not answer this turn or the one before.
        let answers = view.rows.iter().rev().filter_map(|row| match &row.what {
            What::Answer(answer) => Some(answer),
            _ => None,
        });
        let stood_in = answers.take(2).any(|answer| answer.stand_in.is_some());
        let by = answered.map_or(&[][..], |response| &response.answered_by);
        let news = last.news_of_stand_ins.iter();
        let mut notes: Vec<Line> = news
            .map(|news| Line::of(Tone::Busy, format!("  {}", setup::said_of_stand_in(news))))
            .collect();
        let told = &last.news_of_stand_ins[..];
        let of_setup = SetupNews::of_turn(earlier, setups, by, stood_in, told);
        let of_setup = setup::said_of_turn(&of_setup);
        notes.extend(
            of_setup
                .into_iter()
                .map(|said| Line::dim(format!("  {said}"))),
        );
        if answered.is_some_and(CollectedResponse::is_truncated) {
            notes.push(Line::of(Tone::Busy, format!("  {CUT_OFF_IN_CHAT}")));
        }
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
                Err(failure) if !failure.is_turn_cancelled() => failure_lines(failure, self.place),
                _ => Vec::new(),
            },
            used: answered.map(|response| {
                let used = &response.usage;
                let sent = used.input_tokens + used.cache_read_tokens + used.cache_creation_tokens;
                (sent, used.output_tokens)
            }),
            incomplete: view.rows.iter().any(|row| match &row.what {
                What::Answer(answer) if row.id == last.row => {
                    answer.receipt.is_some_and(|took| took.incomplete)
                }
                _ => false,
            }),
            brief: receipt.as_ref().map(Receipt::brief),
            spend: self.spend().await,
            plans: self.plans().await,
            // Of who answered last, which the status row names.
            setup: by
                .last()
                .and_then(|by| setups.iter().find(|setup| setup.provider() == by.provider))
                .or(setups.first())
                .map(|setup| setup.id().short()),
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
    pub(super) async fn settle_files(&self) {
        let Some(desk) = &self.agents else { return };
        self.settle(desk).await;
    }

    /// The same for the files of a task's agent.
    pub(super) async fn settle(&self, desk: &AgentsDesk) {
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

    /// Puts the project's skills to the person again, those they answered
    /// about included.
    pub(super) async fn ask_about_skills(
        &self,
        skills: &Skills,
        theirs: Vec<(FileShown, FileQuestion)>,
    ) {
        let _one = self.asking.lock().await;
        for (shown, question) in theirs {
            let said = word_about(&self.screen, question).await;
            if let Some(note) = skills.answered(shown, said).await {
                self.say(vec![Line::dim(format!("  {note}"))]).await;
            }
        }
    }

    /// Puts one file to the person and passes their word on. The question
    /// leaves the screen when this is given up.
    async fn ask_about(&self, desk: &AgentsDesk, shown: FileShown, question: FileQuestion) {
        let said = word_about(&self.screen, question).await;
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
        let receipt = receipt_of(recorded);
        Some(match records.kept(&last.turn).await {
            Ok(_) => receipt,
            Err(why) => receipt.not_kept(why),
        })
    }
}

fn receipt_of(recorded: &Recorded) -> Receipt {
    let file = recorded.file.clone();
    let file = file.ok_or_else(|| "this chat writes no records".to_string());
    Receipt::of(recorded.receipt.clone(), file)
}
