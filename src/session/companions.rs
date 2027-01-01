//! Whom an open chat asks before a question goes to the model.
//!
//! Each of them is an actor the front end started and gave the session. All
//! are asked at the same moment, beside the session's mailbox, and each has
//! a limit. The question then goes with whatever has come: a turn can do
//! without any of them, and the [`View`](super::view::View) says which it
//! [did without](super::view::View::went_without).

use super::view::Without;
use crate::agents::RanAs;
use crate::agreements::FileShown;
use crate::audit::ContextSource;
use crate::config::tool::Asker;
use crate::instructions::{InForce, InForceNow, OnceOthersWait};
use crate::kept_files::{KeepTurnFiles, TurnFiles};
use crate::memory::{MemoryNews, MemoryTold, NewsForTurn, MEMORY_REPLY};
use crate::projects::work::reports::ReportsForTurn;
use crate::projects::work::TasksReported;
use crate::record::{RunRecorder, TurnBegan};
use crate::skills::{SkillRegistry, Skills};
use crate::types::{ConversationId, TurnId};
use crate::worktrees::Fitted;
use acton_reactive::prelude::*;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

/// How long the keeper of files gets. It makes a folder.
const FILES_REPLY: Duration = Duration::from_secs(5);

/// How long a look at the instruction files may take.
const LOOK_REPLY: Duration = Duration::from_secs(2);

/// How long the one who records turns gets to begin with one. It asks the
/// configuration, and makes a file.
const RECORD_REPLY: Duration = Duration::from_secs(5);

/// How long one wait for the person's answer about a file lasts. Then the
/// session looks at the files again, and waits on.
const PERSON_REPLY: Duration = Duration::from_secs(60 * 60);

/// The actors beside one chat.
#[derive(Clone, Debug, Default)]
pub(super) struct Companions {
    /// The [`KeptFiles`](crate::kept_files::KeptFiles) that keeps the files
    /// the chat's turns change.
    pub(super) files: Option<ActorHandle>,
    /// The [`InstructionFiles`](crate::instructions::InstructionFiles),
    /// which its supervisor may start again.
    pub(super) instructions: Option<Asker>,
    /// The [`ProjectMemory`](crate::memory::ProjectMemory), with what it
    /// told when the chat was opened.
    pub(super) memory: Option<(ActorHandle, Arc<MemoryTold>)>,
    /// The [`TurnRecords`](crate::record::TurnRecords) that records the
    /// chat's turns.
    pub(super) records: Option<ActorHandle>,
    /// The skills of the runtime, when they are read from folders and so
    /// may change.
    pub(super) skills: Option<Skills>,
    /// The [`ProjectWork`](crate::projects::work::ProjectWork) whose
    /// coordinator the chat is with.
    pub(super) reports: Option<ActorHandle>,
    /// Where the change in the agent's copy of the files clashed with the
    /// branch, for a task of a project.
    pub(super) fitted: Option<watch::Receiver<Option<Fitted>>>,
    /// The files the chat's own system prompt was made from.
    pub(super) sources: Vec<ContextSource>,
    /// The chat's own system prompt, with nothing of theirs in it.
    pub(super) prompt: String,
}

/// A question they are asked about.
#[derive(Clone, Debug)]
pub(super) struct About {
    pub(super) conversation: ConversationId,
    pub(super) turn: TurnId,
    pub(super) message: Arc<str>,
    /// The provider it is put to, when that is known.
    pub(super) provider: Option<String>,
    /// Whom it is put to as.
    pub(super) agent: Option<RanAs>,
    /// Whether it stands at the end of the history already.
    pub(super) again: bool,
    /// The bytes that a note holds in the chat, with that provider's model.
    pub(super) note_holds: usize,
    /// The session, which shows what the question waits for.
    pub(super) session: ActorHandle,
    /// Who is there to answer.
    pub(super) people: watch::Sender<()>,
}

/// To the session: the question waits until the person has answered about
/// these instruction files. With none it does not wait any more.
#[acton_message]
pub(super) struct FilesAsked {
    pub(super) turn: TurnId,
    pub(super) files: Vec<FileShown>,
}

/// To the session: what its companions had for a turn.
#[acton_message]
pub(super) struct Prepared {
    pub(super) turn: TurnId,
    pub(super) files: Option<TurnFiles>,
    /// The system prompt from this turn on. `None` leaves it as it is.
    pub(super) prompt: Option<String>,
    /// The instruction files in that prompt.
    pub(super) sources: Vec<ContextSource>,
    /// What the model has to hear of memory before the question.
    pub(super) news: Option<MemoryNews>,
    /// The skills the turn has, when somebody looked.
    pub(super) skills: Option<Arc<SkillRegistry>>,
    /// What became of the project's tasks.
    pub(super) reports: Option<TasksReported>,
    /// What the turn is recorded with.
    pub(super) recorder: Option<RunRecorder>,
    /// What did not come.
    pub(super) without: Vec<Without>,
}

impl Companions {
    /// Whether there is anybody to ask.
    pub(super) const fn are_there(&self) -> bool {
        self.files.is_some()
            || self.instructions.is_some()
            || self.memory.is_some()
            || self.records.is_some()
            || self.skills.is_some()
            || self.reports.is_some()
            || !self.sources.is_empty()
    }

    /// Asks them all about a question. One that is put to the model again
    /// stands at the end of the history already, so no news may follow it:
    /// it stays news until the next one.
    pub(super) async fn prepare(self, about: About) -> Prepared {
        let news = self.memory.as_ref().filter(|_| !about.again);
        let skills = self.skills.as_ref().filter(|_| !about.again);
        let reports = self.reports.as_ref().filter(|_| !about.again);
        let (files, (given, sources, recorder), news, skills, reports) = futures::join!(
            files_of(self.files.as_ref(), &about),
            // A record names the instruction files the turn was given.
            async {
                let given = agreed(self.instructions.as_ref(), &about).await;
                let mut sources = self.sources.clone();
                if let Ok(Some(given)) = &given {
                    sources.extend(given.sources.iter().cloned());
                }
                let recorder = recorder_of(self.records.as_ref(), &about, &sources).await;
                (given, sources, recorder)
            },
            news_of(news.map(|(memory, _)| memory)),
            skills_of(skills),
            reports_of(reports, about.note_holds),
        );
        let mut without = Vec::new();
        let files = came(files, Without::KeptFiles, &mut without);
        let given = came(given, Without::Instructions, &mut without);
        let news = came(news, Without::MemoryNews, &mut without);
        let skills = came(skills, Without::Skills, &mut without);
        let reports = came(reports, Without::Reports, &mut without);
        let recorder = came(recorder, Without::Record, &mut without);
        Prepared {
            turn: about.turn,
            files,
            prompt: self.prompt_with(given.as_ref()),
            sources,
            news,
            skills,
            reports,
            recorder,
            without,
        }
    }

    /// The instruction files in force now, with nobody asked about any.
    pub(super) async fn in_force(&self) -> Result<Option<InForce>, String> {
        in_force(self.instructions.as_ref()).await
    }

    /// The facts of the project's memory, as the prompt has them.
    pub(super) fn facts(&self) -> &str {
        let memory = self.memory.as_ref();
        memory.map_or("", |(_, told)| told.text.as_str())
    }

    /// The chat's own text, then the instructions, then the facts.
    pub(super) fn prompt_with(&self, given: Option<&InForce>) -> Option<String> {
        if self.instructions.is_none() && self.memory.is_none() {
            return None;
        }
        let prompt = given.map_or_else(|| self.prompt.clone(), |given| given.after(&self.prompt));
        Some(match &self.memory {
            Some((_, told)) => told.after(&prompt),
            None => prompt,
        })
    }
}

/// What came, with why it did not put on the list.
fn came<T>(
    asked: Result<Option<T>, String>,
    named: impl FnOnce(Arc<str>) -> Without,
    without: &mut Vec<Without>,
) -> Option<T> {
    asked.unwrap_or_else(|why| {
        let missing = named(Arc::from(why));
        tracing::warn!(?missing, "a turn goes without something");
        without.push(missing);
        None
    })
}

async fn files_of(kept: Option<&ActorHandle>, about: &About) -> Result<Option<TurnFiles>, String> {
    let Some(kept) = kept else { return Ok(None) };
    let begins = KeepTurnFiles::new(about.conversation.clone(), about.turn.clone());
    let ready = kept.ask_with_timeout(begins, FILES_REPLY).await;
    let ready = ready.map_err(|error| error.to_string())?.result;
    ready.map(Some).map_err(|error| error.to_string())
}

async fn recorder_of(
    records: Option<&ActorHandle>,
    about: &About,
    sources: &[ContextSource],
) -> Result<Option<RunRecorder>, String> {
    let Some(records) = records else {
        return Ok(None);
    };
    let (conversation, turn) = (about.conversation.clone(), about.turn.clone());
    let began = TurnBegan::new(conversation, turn, &*about.message)
        .asking(about.provider.clone())
        .running_as(about.agent.clone())
        .context_sources(sources.iter().cloned());
    let ready = records.ask_with_timeout(began, RECORD_REPLY).await;
    let ready = ready.map_err(|error| error.to_string())?.recorder;
    ready.map(Some).map_err(|error| error.to_string())
}

/// What the tasks that this chat handed out have to say, for its next turn.
async fn reports_of(
    work: Option<&ActorHandle>,
    holds: usize,
) -> Result<Option<TasksReported>, String> {
    let Some(work) = work else {
        return Ok(None);
    };
    let found = work
        .ask_with_timeout(ReportsForTurn { holds }, LOOK_REPLY)
        .await;
    let found = found.map_err(|error| error.to_string())?;
    Ok(found.news)
}

/// Looks at the folders. Files that are as they were are not read again.
async fn skills_of(skills: Option<&Skills>) -> Result<Option<Arc<SkillRegistry>>, String> {
    let Some(skills) = skills else {
        return Ok(None);
    };
    let looked = skills.look().await;
    looked.map(Some).map_err(|error| error.to_string())
}

async fn in_force(instructions: Option<&Asker>) -> Result<Option<InForce>, String> {
    let Some(instructions) = instructions else {
        return Ok(None);
    };
    let said = instructions.ask(InForceNow, LOOK_REPLY).await;
    said.map(|said| Some(said.in_force))
        .map_err(|error| error.to_string())
}

/// What is in force once the person has answered about every file they are
/// asked about, or nobody is there to answer.
async fn agreed(instructions: Option<&Asker>, about: &About) -> Result<Option<InForce>, String> {
    let mut given = in_force(instructions).await?;
    let mut shown = false;
    while let (Some(files), Some(now)) = (instructions, &given) {
        if now.waiting.is_empty() || about.people.receiver_count() == 0 {
            break;
        }
        ask_about(about, now.waiting.clone()).await;
        shown = true;
        let than = now.waiting.clone();
        let others = files.ask(OnceOthersWait { than }, PERSON_REPLY);
        let goes_without = tokio::select! {
            others = others => !matches!(others, Ok(_) | Err(AskError::TimedOut { .. })),
            () = about.people.closed() => false,
        };
        // What they agreed to may have changed on disk meanwhile.
        given = in_force(instructions).await?;
        if goes_without {
            break;
        }
    }
    if shown {
        ask_about(about, Vec::new()).await;
    }
    Ok(given)
}

async fn ask_about(about: &About, files: Vec<FileShown>) {
    let turn = about.turn.clone();
    about.session.send(FilesAsked { turn, files }).await;
}

async fn news_of(memory: Option<&ActorHandle>) -> Result<Option<MemoryNews>, String> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    let found = memory.ask_with_timeout(NewsForTurn, MEMORY_REPLY).await;
    let found = found.map_err(|error| error.to_string())?.result;
    found.map_err(|error| error.to_string())
}
