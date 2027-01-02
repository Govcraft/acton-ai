//! The actor that owns the worktrees made from one checkout.
//!
//! It does one git step after the other, each beside its mailbox, and each
//! comes back as one message. Before a step it takes a lock that the
//! operating system gives back when a program is killed, since the app and
//! the command can work on one repository at once. And it first puts in
//! order what a program that was killed left behind.

use std::collections::{HashMap, VecDeque};
use std::fs::TryLockError;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use acton_reactive::prelude::*;

use super::aside::Out;
use super::change::{
    BeganWith, Change, FileDiff, Fitted, LeftOut, MergeAs, Merged, NotFitted, NotKept, NotMade,
    NotMerged, Worktree, WorktreeError,
};
use super::from::Gone;
use super::kept::{bytes_in, About};
use super::merge::Settled;
use super::steps::{Looked, Steps};
use crate::clock::TimeSource;
use crate::tell;
use crate::types::{ChangeId, WorktreeId};

/// How long a step waits for another program's.
const PATIENCE: Duration = Duration::from_secs(60);
const LOOK_AGAIN: Duration = Duration::from_millis(100);

/// How often the actor looks for worktrees that rested long enough.
const EVERY: Duration = Duration::from_secs(60 * 60);

/// Which folder's repository, and what its worktrees may take.
#[derive(Clone, Debug)]
pub struct WorktreesConfig {
    folder: PathBuf,
    all: PathBuf,
    closed: Vec<PathBuf>,
    room: u64,
    rest: Duration,
    time: TimeSource,
}

impl WorktreesConfig {
    /// Worktrees for the checkout `folder` is in. They lie in `all`, which
    /// all repositories can share: [`default_place`](Self::default_place),
    /// unless the application has a place of its own.
    ///
    /// Give all programs that work on a folder the same `all`.
    #[must_use]
    pub fn new(folder: impl Into<PathBuf>, all: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            all: all.into(),
            closed: Vec::new(),
            room: 20_000_000_000,
            rest: Duration::from_secs(24 * 60 * 60),
            time: TimeSource::system(),
        }
    }

    /// Where worktrees lie unless somebody says otherwise: `worktrees` in
    /// acton-ai's data folder. `None` on a system that names no such folder.
    #[must_use]
    pub fn default_place() -> Option<PathBuf> {
        dirs::data_dir().map(|data| data.join("acton-ai").join("worktrees"))
    }

    /// Leaves a file or folder out of every worktree, and has no merge write
    /// there. Name what the tools are kept out of: a home folder that is a
    /// repository can have a sign-in in it.
    #[must_use]
    pub fn closed(mut self, path: impl Into<PathBuf>) -> Self {
        self.closed.push(path.into());
        self
    }

    /// The bytes that the files of this folder's worktrees may take, 20 GB
    /// unless this says otherwise. Files that git ignores count.
    ///
    /// Above it, those that rest longest lose their files. When that doesn't
    /// help, no worktree is made. An agent that works in one isn't stopped.
    #[must_use]
    pub const fn room(mut self, bytes: u64) -> Self {
        self.room = bytes;
        self
    }

    /// How long a worktree that nobody works in keeps its files, a day
    /// unless this says otherwise.
    #[must_use]
    pub const fn rest(mut self, rest: Duration) -> Self {
        self.rest = rest;
        self
    }

    /// Tells the time by `time`.
    #[must_use]
    pub fn time_source(mut self, time: TimeSource) -> Self {
        self.time = time;
        self
    }
}

/// Makes a worktree with the person's files as they are now: the last
/// commit, what isn't committed, and what is new. The folder isn't touched.
///
/// Files that git ignores come along only when a file `.worktreeinclude` at
/// the top of the repository names them, in the way of a `.gitignore`.
#[acton_message]
pub struct MakeWorktree {
    /// Whose it will be, in your words, such as a task's id. It is kept
    /// through a restart.
    pub made_for: String,
}

/// Reply to [`MakeWorktree`].
#[acton_message]
pub struct WorktreeMade {
    /// The worktree, or why there is none.
    pub result: Result<Worktree, NotMade>,
}

impl Request for MakeWorktree {
    type Response = WorktreeMade;
}

/// Makes a worktree that begins with what is in another one now, also where
/// nobody merged that. So one can check or go on with what another did.
///
/// The [`Change`] in it is then what differs from that, and is merged after
/// it. When the other is thrown away or kept as a branch, this one keeps all
/// of its files, and its change is from then on what differs from where the
/// other began: it [`brings`](Change::brings) the work of both.
///
/// Send it while nobody works in the other.
#[acton_message]
pub struct MakeWorktreeFrom {
    /// Whose it will be, as in [`MakeWorktree`].
    pub made_for: String,
    /// The one it begins from.
    pub from: WorktreeId,
    /// Whether nobody will write in it. Then it has no change, whatever
    /// becomes of the other.
    pub only_reads: bool,
}

impl Request for MakeWorktreeFrom {
    type Response = WorktreeMade;
}

/// Says that somebody works in a worktree again. One that lost its files
/// gets them back.
#[acton_message]
pub struct UseWorktree {
    /// Which one.
    pub worktree: WorktreeId,
}

/// Reply to [`UseWorktree`].
#[acton_message]
pub struct WorktreeInUse {
    /// The worktree with its files, or why it has none.
    pub result: Result<Worktree, WorktreeError>,
}

impl Request for UseWorktree {
    type Response = WorktreeInUse;
}

/// Says that nobody works in a worktree for now. Its files go once it has
/// rested for a day, or sooner when room is short. What changed in it stays,
/// without what a build made. One with files that are no part of the
/// [`Change`], because git [ignores](Change::ignored) them or can't have them,
/// keeps its files until the person has decided.
///
/// Send it for each worktree that an earlier run of the program left in use.
#[acton_message]
pub struct RestWorktree {
    /// Which one.
    pub worktree: WorktreeId,
}

/// Reply to [`RestWorktree`].
#[acton_message]
pub struct WorktreeRests {
    /// Why it doesn't, if so.
    pub result: Result<(), WorktreeError>,
}

impl Request for RestWorktree {
    type Response = WorktreeRests;
}

/// Asks what changed in a worktree, and whether it could be merged now.
#[acton_message]
pub struct LookAtChange {
    /// Which one.
    pub worktree: WorktreeId,
}

/// Reply to [`LookAtChange`].
#[acton_message]
pub struct ChangeLooked {
    /// The change, as it was in the moment of the look.
    pub result: Result<Arc<Change>, WorktreeError>,
}

impl Request for LookAtChange {
    type Response = ChangeLooked;
}

/// Asks for the difference in one file of a change.
#[acton_message]
pub struct ReadDiff {
    /// The worktree.
    pub worktree: WorktreeId,
    /// The change, as a look found it.
    pub change: ChangeId,
    /// The file, as the change names it.
    pub path: PathBuf,
}

/// Reply to [`ReadDiff`].
#[acton_message]
pub struct DiffRead {
    /// The difference.
    pub result: Result<FileDiff, WorktreeError>,
}

impl Request for ReadDiff {
    type Response = DiffRead;
}

/// Asks what a worktree began with from [another one](MakeWorktreeFrom). It
/// stays what it was when the other changes or goes.
#[acton_message]
pub struct ReadStart {
    /// The worktree.
    pub worktree: WorktreeId,
    /// Only this file, as the answer for all of them names it.
    pub path: Option<PathBuf>,
}

/// Reply to [`ReadStart`].
#[acton_message]
pub struct StartRead {
    /// What it began with. Nothing for a worktree that began with the
    /// person's files, and for a file that didn't differ.
    pub result: Result<BeganWith, WorktreeError>,
}

impl Request for ReadStart {
    type Response = StartRead;
}

/// Brings a change to the person's folder, for the person. The worktree goes
/// with it.
///
/// What the person hasn't committed stays as it is and uncommitted, also in
/// a file that the change touches. When it doesn't fit, nothing is written.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct MergeChange {
    /// The worktree.
    pub worktree: WorktreeId,
    /// The change the person looked at. One that has changed since isn't
    /// merged.
    pub change: ChangeId,
    /// The branch they were shown. It may have moved on, and it has to be
    /// the one they are on.
    pub onto: String,
    /// As a commit or as edits.
    pub how: MergeAs,
}

/// Reply to [`MergeChange`].
#[acton_message]
pub struct ChangeMerged {
    /// Where it is now, or why it isn't merged.
    pub result: Result<Merged, NotMerged>,
}

impl Request for MergeChange {
    type Response = ChangeMerged;
}

/// Makes a branch out of a change, for the person. Their folder stays as it
/// is, and the worktree goes. What they hadn't committed when it was made is
/// a commit of its own on that branch.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct KeepAsBranch {
    /// The worktree.
    pub worktree: WorktreeId,
    /// The change the person looked at.
    pub change: ChangeId,
    /// The branch, which must be new.
    pub branch: String,
    /// What the commit says.
    pub message: String,
}

/// Reply to [`KeepAsBranch`].
#[acton_message]
pub struct BranchKept {
    /// Why there is no such branch, if so.
    pub result: Result<(), NotKept>,
}

impl Request for KeepAsBranch {
    type Response = BranchKept;
}

/// Throws a worktree away with everything in it, for the person. It is gone
/// for good.
///
/// No tool a model is given sends this.
#[acton_message]
pub struct ThrowAway {
    /// Which one.
    pub worktree: WorktreeId,
    /// The change that the person looked at. When there is another by now,
    /// nothing is deleted, and the answer is
    /// [`WorktreeError::ChangedSince`].
    ///
    /// `None` where [`LookAtChange`] can't tell what there is, so that they
    /// can still be rid of it. Where it can by now, the answer is the same.
    pub change: Option<ChangeId>,
}

/// Reply to [`ThrowAway`].
#[acton_message]
pub struct ThrownAway {
    /// Why it is still there, if it is.
    pub result: Result<(), WorktreeError>,
}

impl Request for ThrowAway {
    type Response = ThrownAway;
}

/// Takes the agent's change out of its worktree for a while, so that the files
/// are those that it began with. It is for running a command once without the
/// change, in the folder that has what git ignores: installed packages, and
/// what was built.
///
/// Send it when nobody works in the worktree, and [`PutChangeBack`] however
/// the command ends, also when the person stops it. Until then every other
/// step with the worktree says [`WorktreeError::ChangeIsOut`], in other
/// programs too.
///
/// Git has the change meanwhile. When this program is killed, the next
/// [`Worktrees`] for the folder puts it back before anything else.
#[acton_message]
pub struct TakeChangeOut {
    /// Which one.
    pub worktree: WorktreeId,
}

/// Reply to [`TakeChangeOut`].
#[acton_message]
pub struct ChangeTakenOut {
    /// Why the change is still in the worktree, if it is. It is then as it
    /// was, unless this is [`WorktreeError::NotPutBack`].
    pub result: Result<(), WorktreeError>,
}

impl Request for TakeChangeOut {
    type Response = ChangeTakenOut;
}

/// Puts the change back that [`TakeChangeOut`] took out, and compares what is
/// there with what git has of it.
///
/// What came meanwhile is taken away. Files that git ignores stay as the
/// command left them. Files that come back have the time of now, so that what
/// was built from others is built again. To a worktree whose change is in it,
/// this does nothing.
#[acton_message]
pub struct PutChangeBack {
    /// Which one.
    pub worktree: WorktreeId,
}

/// Reply to [`PutChangeBack`].
#[acton_message]
pub struct ChangePutBack {
    /// What was new in the worktree, in no commit, and is gone: the command
    /// took it away. Mostly none. An error says why the change is not back.
    pub result: Result<Vec<LeftOut>, WorktreeError>,
}

impl Request for PutChangeBack {
    type Response = ChangePutBack;
}

/// Has the worktree begin at the last commit of the person's branch, with the
/// change on top, where the two [clash](NotMerged::Clashes).
///
/// The files that clash have git's marks then. Tell an agent to put them
/// right, with the names of the [files](super::Fitted). It costs what an agent
/// costs, so ask the person first, and send this when nobody works in the
/// worktree and its files are [there](UseWorktree). A branch or a commit that
/// the agent made itself stays where it is.
#[acton_message]
pub struct FitToBranch {
    /// Which one.
    pub worktree: WorktreeId,
    /// The change that the person looked at.
    pub change: ChangeId,
}

/// Reply to [`FitToBranch`].
#[acton_message]
pub struct ChangeFitted {
    /// Where the two clash, or why the change is as it was.
    pub result: Result<Fitted, NotFitted>,
}

impl Request for FitToBranch {
    type Response = ChangeFitted;
}

/// Puts the change from before [`FitToBranch`] back in the worktree, or the
/// fitted one again. The other one stays in git, with what the agent did to it
/// since.
///
/// The change has the id then that it had before, unless a file shows that the
/// agent told git to ignore in the other one.
#[acton_message]
pub struct SwapVersions {
    /// Which one.
    pub worktree: WorktreeId,
    /// The change that the person looked at, which goes.
    pub change: ChangeId,
}

/// Reply to [`SwapVersions`].
#[acton_message]
pub struct VersionsSwapped {
    /// Where the change that is there now clashed with the branch, if it was
    /// fitted to it. Otherwise why the change is as it was.
    pub result: Result<Option<Fitted>, NotFitted>,
}

impl Request for SwapVersions {
    type Response = VersionsSwapped;
}

/// Says that an agent which was told where its change clashed has answered.
///
/// Files that git could not mark keep a change from being
/// [merged](NotMerged::StillClashes) until then: nothing in them says that
/// they undo what the branch has. Send it after each
/// [fit](FitToBranch), once the agent is done, and not for an answer that
/// it was working on before it knew.
#[acton_message]
pub struct AgentAnswered {
    /// Which one.
    pub worktree: WorktreeId,
    /// Which clash it was told of: [`Fitted::side`].
    pub side: String,
}

/// Reply to [`AgentAnswered`].
#[acton_message]
pub struct AnswerNoted {
    /// Why it is not noted, if it isn't.
    pub result: Result<(), WorktreeError>,
}

impl Request for AgentAnswered {
    type Response = AnswerNoted;
}

/// Asks which worktrees there are.
#[acton_message]
pub struct ListWorktrees {
    /// Whether to say how much room each takes, which reads all of its
    /// folders.
    pub with_room: bool,
}

/// Reply to [`ListWorktrees`].
#[acton_message]
pub struct WorktreesListed {
    /// The worktrees, the oldest first. None for a folder that can have
    /// none.
    pub result: Result<Vec<Worktree>, WorktreeError>,
}

impl Request for ListWorktrees {
    type Response = WorktreesListed;
}

/// There are other worktrees than before, or one rests or doesn't any more.
///
/// Broadcast after a step that made a difference.
#[acton_message]
#[non_exhaustive]
pub struct WorktreesChanged {
    /// The top of the person's checkout.
    pub folder: PathBuf,
    /// The worktrees as they are now.
    pub now: Arc<[Worktree]>,
}

/// A merge that an earlier program was killed in has been put in order.
///
/// Broadcast before the first step after it is done.
#[acton_message]
#[non_exhaustive]
pub struct MergeSettled {
    /// The worktree.
    pub worktree: WorktreeId,
    /// Whether the person has the change. If not, their folder is as it was
    /// before, and the change can be merged again.
    pub is_merged: bool,
    /// Files that somebody else changed since. They stayed as they are.
    pub left: Vec<PathBuf>,
}

/// To the actor: it is time to look for worktrees that rested long enough.
#[acton_message]
struct TidyDue;

/// To the actor: a step is done.
#[acton_message]
struct StepDone {
    answer: Option<(OutboundEnvelope, Said)>,
    settled: Vec<MergeSettled>,
    /// A change that it took out.
    took_out: Option<(WorktreeId, Arc<Out>)>,
    /// The worktrees after it, where the step came so far.
    now: Option<(PathBuf, Vec<Worktree>)>,
}

/// What was asked for.
#[derive(Clone, Debug)]
enum Asked {
    Make(MakeWorktree),
    MakeFrom(MakeWorktreeFrom),
    Use(UseWorktree),
    Rest(RestWorktree),
    Look(LookAtChange),
    Diff(ReadDiff),
    Start(ReadStart),
    Merge(MergeChange),
    Keep(KeepAsBranch),
    Throw(ThrowAway),
    TakeOut(TakeChangeOut),
    /// With the lock, where this program took the change out.
    PutBack(PutChangeBack, Option<Arc<Out>>),
    Fit(FitToBranch),
    Swap(SwapVersions),
    Answered(AgentAnswered),
    List(ListWorktrees),
    Tidy,
}

/// What is said to whoever asked.
#[derive(Clone, Debug)]
enum Said {
    Made(WorktreeMade),
    Used(WorktreeInUse),
    Rests(WorktreeRests),
    Looked(ChangeLooked),
    Diff(DiffRead),
    Start(StartRead),
    Merged(ChangeMerged),
    Kept(BranchKept),
    Thrown(ThrownAway),
    TakenOut(ChangeTakenOut),
    PutBack(ChangePutBack),
    Fitted(ChangeFitted),
    Swapped(VersionsSwapped),
    Noted(AnswerNoted),
    Listed(WorktreesListed),
    Tidied,
}

/// Owns the worktrees made from one checkout.
///
/// ```rust,ignore
/// let place = WorktreesConfig::default_place().expect("a data folder");
/// let worktrees = Worktrees::spawn(&mut runtime, WorktreesConfig::new(&folder, place)).await;
///
/// let make = MakeWorktree { made_for: task.to_string() };
/// let tree = worktrees.ask(make).await?.result?;
/// // An agent works in `tree.folder`. Then the person looks and decides.
/// let look = LookAtChange { worktree: tree.id.clone() };
/// let change = worktrees.ask(look).await?.result?;
/// if let Ok(into) = &change.fits {
///     let merge = MergeChange {
///         worktree: tree.id,
///         change: change.id.clone(),
///         onto: into.branch.clone(),
///         how: MergeAs::Commit("Add percentiles".to_string()),
///     };
///     worktrees.ask(merge).await?.result?;
/// }
/// ```
#[acton_actor]
pub struct Worktrees {
    config: Option<Arc<WorktreesConfig>>,
    now: Vec<Worktree>,
    waiting: VecDeque<(Asked, Option<OutboundEnvelope>)>,
    is_at_work: bool,
    /// The changes that are out of their worktrees. Whoever holds these has
    /// to put them back, and when this actor ends, others may.
    out: HashMap<WorktreeId, Arc<Out>>,
}

impl Worktrees {
    /// Starts the actor. It first puts in order what an earlier program left
    /// behind.
    pub async fn spawn(runtime: &mut ActorRuntime, config: WorktreesConfig) -> ActorHandle {
        let mut worktrees = runtime.new_actor_with_name::<Self>("worktrees".to_string());
        worktrees.model.config = Some(Arc::new(config));
        worktrees
            .mutate_on_sync::<MakeWorktree>(|actor, ctx| {
                let asked = Asked::Make(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<MakeWorktreeFrom>(|actor, ctx| {
                let asked = Asked::MakeFrom(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<UseWorktree>(|actor, ctx| {
                let asked = Asked::Use(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<RestWorktree>(|actor, ctx| {
                let asked = Asked::Rest(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<LookAtChange>(|actor, ctx| {
                let asked = Asked::Look(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<ReadDiff>(|actor, ctx| {
                let asked = Asked::Diff(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<ReadStart>(|actor, ctx| {
                let asked = Asked::Start(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<MergeChange>(|actor, ctx| {
                let asked = Asked::Merge(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<KeepAsBranch>(|actor, ctx| {
                let asked = Asked::Keep(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<ThrowAway>(|actor, ctx| {
                let asked = Asked::Throw(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<TakeChangeOut>(|actor, ctx| {
                let asked = Asked::TakeOut(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<PutChangeBack>(|actor, ctx| {
                let asked = Asked::PutBack(ctx.message().clone(), None);
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<FitToBranch>(|actor, ctx| {
                let asked = Asked::Fit(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<SwapVersions>(|actor, ctx| {
                let asked = Asked::Swap(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<AgentAnswered>(|actor, ctx| {
                let asked = Asked::Answered(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<ListWorktrees>(|actor, ctx| {
                let asked = Asked::List(ctx.message().clone());
                take(actor, asked, Some(ctx.reply_envelope()));
            })
            .mutate_on_sync::<TidyDue>(|actor, _ctx| {
                let _ = actor.handle().send_after(TidyDue, EVERY);
                take(actor, Asked::Tidy, None);
            })
            .mutate_on::<StepDone>(|actor, ctx| {
                let StepDone {
                    answer,
                    settled,
                    took_out,
                    now,
                } = ctx.message().clone();
                actor.model.out.extend(took_out);
                let news = now.filter(|(_, now)| *now != actor.model.now);
                if let Some((_, now)) = &news {
                    actor.model.now.clone_from(now);
                }
                actor.model.is_at_work = false;
                go_on(actor);
                let broker = actor.broker().clone();
                Reply::pending(async move {
                    for settled in settled {
                        broker.broadcast(settled).await;
                    }
                    if let Some((folder, now)) = news {
                        let now = now.into();
                        broker.broadcast(WorktreesChanged { folder, now }).await;
                    }
                    if let Some((asker, said)) = answer {
                        tell_asker(&asker, said).await;
                    }
                })
            });
        let worktrees = worktrees.start().await;
        worktrees.send(TidyDue).await;
        worktrees
    }
}

async fn tell_asker(asker: &OutboundEnvelope, said: Said) {
    match said {
        Said::Made(made) => tell::the_asker(asker, made).await,
        Said::Used(used) => tell::the_asker(asker, used).await,
        Said::Rests(rests) => tell::the_asker(asker, rests).await,
        Said::Looked(looked) => tell::the_asker(asker, looked).await,
        Said::Diff(read) => tell::the_asker(asker, read).await,
        Said::Start(read) => tell::the_asker(asker, read).await,
        Said::Merged(merged) => tell::the_asker(asker, merged).await,
        Said::Kept(kept) => tell::the_asker(asker, kept).await,
        Said::Thrown(thrown) => tell::the_asker(asker, thrown).await,
        Said::TakenOut(taken) => tell::the_asker(asker, taken).await,
        Said::PutBack(back) => tell::the_asker(asker, back).await,
        Said::Fitted(fitted) => tell::the_asker(asker, fitted).await,
        Said::Swapped(swapped) => tell::the_asker(asker, swapped).await,
        Said::Noted(noted) => tell::the_asker(asker, noted).await,
        Said::Listed(listed) => tell::the_asker(asker, listed).await,
        Said::Tidied => {}
    }
}

fn take(
    actor: &mut ManagedActor<Started, Worktrees>,
    asked: Asked,
    asker: Option<OutboundEnvelope>,
) {
    actor.model.waiting.push_back((asked, asker));
    go_on(actor);
}

/// Begins the next step, unless one is under way.
fn go_on(actor: &mut ManagedActor<Started, Worktrees>) {
    let model = &mut actor.model;
    if model.is_at_work {
        return;
    }
    let Some(config) = model.config.clone() else {
        return;
    };
    let Some((mut asked, asker)) = model.waiting.pop_front() else {
        return;
    };
    if let Asked::PutBack(PutChangeBack { worktree }, held) = &mut asked {
        *held = model.out.remove(worktree);
    }
    model.is_at_work = true;
    let me = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let (mut settled, mut took_out) = (Vec::new(), None);
        let (said, now) = config.step(asked, &mut settled, &mut took_out).await;
        let answer = asker.map(|asker| (asker, said));
        let done = StepDone {
            answer,
            settled,
            took_out,
            now,
        };
        tell::while_running(&me, done).await;
    });
}

impl Asked {
    /// Whether it has to wait for a merge that was cut off to be settled.
    const fn needs_order(&self) -> bool {
        matches!(
            self,
            Self::Make(_)
                | Self::MakeFrom(_)
                | Self::Merge(_)
                | Self::Keep(_)
                | Self::Throw(_)
                | Self::TakeOut(_)
                | Self::Fit(_)
                | Self::Swap(_)
        )
    }

    /// What is said when it can't begin.
    fn refused(&self, why: NotMade) -> Said {
        match self {
            Self::Make(_) | Self::MakeFrom(_) => Said::Made(WorktreeMade { result: Err(why) }),
            Self::Use(_) => Said::Used(WorktreeInUse {
                result: Err(why.into()),
            }),
            Self::Rest(_) => Said::Rests(WorktreeRests {
                result: Err(why.into()),
            }),
            Self::Look(_) => Said::Looked(ChangeLooked {
                result: Err(why.into()),
            }),
            Self::Diff(_) => Said::Diff(DiffRead {
                result: Err(why.into()),
            }),
            Self::Start(_) => Said::Start(StartRead {
                result: Err(why.into()),
            }),
            Self::Merge(_) => Said::Merged(ChangeMerged {
                result: Err(NotMerged::Failed(why.into())),
            }),
            Self::Keep(_) => Said::Kept(BranchKept {
                result: Err(NotKept::Failed(why.into())),
            }),
            Self::Throw(_) => Said::Thrown(ThrownAway {
                result: Err(why.into()),
            }),
            Self::TakeOut(_) => Said::TakenOut(ChangeTakenOut {
                result: Err(why.into()),
            }),
            Self::PutBack(..) => Said::PutBack(ChangePutBack {
                result: Err(why.into()),
            }),
            Self::Fit(_) => Said::Fitted(ChangeFitted {
                result: Err(NotFitted::Failed(why.into())),
            }),
            Self::Swap(_) => Said::Swapped(VersionsSwapped {
                result: Err(NotFitted::Failed(why.into())),
            }),
            Self::Answered(_) => Said::Noted(AnswerNoted {
                result: Err(why.into()),
            }),
            Self::List(_) => Said::Listed(WorktreesListed {
                result: match why {
                    NotMade::Failed(error) => Err(error),
                    // A folder that can have no worktree has none.
                    _ => Ok(Vec::new()),
                },
            }),
            Self::Tidy => Said::Tidied,
        }
    }
}

impl WorktreesConfig {
    async fn step(
        &self,
        asked: Asked,
        settled: &mut Vec<MergeSettled>,
        took_out: &mut Option<(WorktreeId, Arc<Out>)>,
    ) -> (Said, Option<(PathBuf, Vec<Worktree>)>) {
        let steps = match Steps::over(&self.folder, &self.all, &self.closed).await {
            Ok(steps) => steps,
            Err(why) => return (asked.refused(why), None),
        };
        let _held = match lock(&steps.place.lock()).await {
            Ok(held) => held,
            Err(error) => return (asked.refused(error.into()), None),
        };
        let said = match steps.put_in_order(settled).await {
            // The next merge would write over what is written down of this
            // one, and a worktree would begin with half of it.
            Err(why) if asked.needs_order() => asked.refused(why.into()),
            unsettled => self.do_it(&steps, asked, unsettled, took_out).await,
        };
        let now = steps.list(false).await.ok();
        (said, now.map(|now| (steps.theirs.top.clone(), now)))
    }

    /// Does what was asked. `unsettled` says what keeps every merge back.
    async fn do_it(
        &self,
        steps: &Steps,
        asked: Asked,
        unsettled: Result<(), WorktreeError>,
        took_out: &mut Option<(WorktreeId, Arc<Out>)>,
    ) -> Said {
        match asked {
            Asked::Make(MakeWorktree { made_for }) => Said::Made(WorktreeMade {
                result: match self.has_room(steps).await {
                    Ok(()) => steps.begin(made_for, self.now()).await,
                    Err(why) => Err(why),
                },
            }),
            Asked::MakeFrom(make) => Said::Made(WorktreeMade {
                result: match self.has_room(steps).await {
                    Ok(()) => steps.begin_from(make, self.now()).await,
                    Err(why) => Err(why),
                },
            }),
            Asked::Use(UseWorktree { worktree }) => Said::Used(WorktreeInUse {
                result: steps.take_up(&worktree).await,
            }),
            Asked::Rest(RestWorktree { worktree }) => {
                let result = steps.rest(&worktree, self.now());
                self.tidy(steps).await;
                Said::Rests(WorktreeRests { result })
            }
            Asked::Look(LookAtChange { worktree }) => Said::Looked(ChangeLooked {
                result: look(steps, &worktree, unsettled).await.map(Arc::new),
            }),
            Asked::Diff(read) => Said::Diff(DiffRead {
                result: match looked(steps, &read.worktree, &read.change).await {
                    Ok(looked) => steps.diff_of(&looked, &read.path).await,
                    Err(error) => Err(error),
                },
            }),
            Asked::Start(read) => Said::Start(StartRead {
                result: steps.start_of(&read.worktree, read.path.as_deref()).await,
            }),
            Asked::Merge(merge) => Said::Merged(ChangeMerged {
                result: match looked(steps, &merge.worktree, &merge.change).await {
                    Ok(mut looked) => steps.merge(&mut looked, &merge.onto, merge.how).await,
                    Err(error) => Err(error.into()),
                },
            }),
            Asked::Keep(keep) => Said::Kept(BranchKept {
                result: match looked(steps, &keep.worktree, &keep.change).await {
                    Ok(mut looked) => steps.keep(&mut looked, &keep.branch, &keep.message).await,
                    Err(error) => Err(error.into()),
                },
            }),
            Asked::Throw(throw) => Said::Thrown(ThrownAway {
                result: throw_away(steps, &throw).await,
            }),
            Asked::TakeOut(TakeChangeOut { worktree }) => Said::TakenOut(ChangeTakenOut {
                result: steps.take_out(&worktree).await.map(|out| {
                    *took_out = Some((worktree, Arc::new(out)));
                }),
            }),
            Asked::PutBack(PutChangeBack { worktree }, held) => Said::PutBack(ChangePutBack {
                result: match held {
                    Some(out) => steps.bring_back(&worktree, &out).await,
                    None => steps.in_one_piece(&worktree).await,
                },
            }),
            Asked::Fit(fit) => Said::Fitted(ChangeFitted {
                result: match looked(steps, &fit.worktree, &fit.change).await {
                    Ok(looked) => steps.fit_to_branch(&looked).await,
                    Err(error) => Err(error.into()),
                },
            }),
            Asked::Swap(swap) => Said::Swapped(VersionsSwapped {
                result: match looked(steps, &swap.worktree, &swap.change).await {
                    Ok(looked) => steps.swap_versions(&looked).await,
                    Err(error) => Err(error.into()),
                },
            }),
            Asked::Answered(AgentAnswered { worktree, side }) => Said::Noted(AnswerNoted {
                result: steps.has_answer(&worktree, &side),
            }),
            Asked::List(ListWorktrees { with_room }) => Said::Listed(WorktreesListed {
                result: steps.list(with_room).await,
            }),
            Asked::Tidy => {
                self.tidy(steps).await;
                Said::Tidied
            }
        }
    }

    /// Makes room for one more.
    async fn has_room(&self, steps: &Steps) -> Result<(), NotMade> {
        let takes = self.tidy(steps).await;
        if takes >= self.room {
            let may = self.room;
            return Err(NotMade::NoRoom { takes, may });
        }
        Ok(())
    }

    /// Takes the files away from worktrees that rested long enough, and from
    /// those that rest longest while all take more room than they may.
    /// Returns the bytes that are left.
    async fn tidy(&self, steps: &Steps) -> u64 {
        let Ok(worktrees) = steps.list(true).await else {
            return 0;
        };
        let now = super::change::moment(self.now());
        let mut takes: u64 = worktrees.iter().filter_map(|one| one.room).sum();
        let mut resting: Vec<_> = worktrees
            .into_iter()
            .filter(|one| one.has_files)
            .filter_map(|one| Some((one.rests_since?, one)))
            .collect();
        resting.sort_by_key(|(since, _)| *since);
        for (since, one) in resting {
            let rested = now.duration_since(since).unwrap_or_default();
            if rested < self.rest && takes < self.room {
                break;
            }
            match steps.fold(&one.id).await {
                Ok(true) => takes = takes.saturating_sub(one.room.unwrap_or(0)),
                Ok(false) => {}
                Err(error) => {
                    tracing::warn!(id = %one.id, %error, "the files of a worktree stay");
                }
            }
        }
        takes
    }

    fn now(&self) -> u64 {
        u64::try_from(self.time.now().as_utc().timestamp()).unwrap_or(0)
    }
}

async fn look(
    steps: &Steps,
    id: &WorktreeId,
    unsettled: Result<(), WorktreeError>,
) -> Result<Change, WorktreeError> {
    let looked = steps.look(id).await?;
    if let Err(why) = unsettled {
        return steps.change_of(&looked, Err(why.into())).await;
    }
    let scratch = steps.place.scratch()?;
    let fits = match steps.try_on(&looked, scratch.path()).await {
        Ok(fit) => steps.judge(&looked, &fit).await,
        Err(why) => Err(why),
    };
    steps.change_of(&looked, fits).await
}

/// Looks once more, and holds what it finds against what was looked at.
async fn looked(
    steps: &Steps,
    id: &WorktreeId,
    change: &ChangeId,
) -> Result<Looked, WorktreeError> {
    let looked = steps.look(id).await?;
    match looked.id == *change {
        true => Ok(looked),
        false => Err(WorktreeError::ChangedSince),
    }
}

/// Deletes a worktree with the change that was looked at, and with no other.
async fn throw_away(steps: &Steps, throw: &ThrowAway) -> Result<(), WorktreeError> {
    let mut about = match (steps.look(&throw.worktree).await, &throw.change) {
        (Ok(looked), Some(seen)) if looked.id == *seen => looked.about,
        (Ok(_), _) => return Err(WorktreeError::ChangedSince),
        // Somebody runs a command in it. What can't be put back is no reason.
        (Err(why @ WorktreeError::ChangeIsOut), _) => return Err(why),
        (Err(_), None) => steps.about(&throw.worktree)?,
        (Err(why), Some(_)) => return Err(why),
    };
    steps.hand_on(&about, Gone::Away { kept_as: None }).await?;
    steps.away(&mut about).await
}

impl Steps {
    async fn list(&self, with_room: bool) -> Result<Vec<Worktree>, WorktreeError> {
        let (known, _) = self.place.all()?;
        let there = known.iter().filter(|about| is_there(about));
        let mut worktrees: Vec<Worktree> = there.map(|about| self.shown(about)).collect();
        if with_room {
            let measuring = tokio::task::spawn_blocking(move || {
                for one in &mut worktrees {
                    one.room = Some(bytes_in(&one.top));
                }
                worktrees
            });
            worktrees = measuring.await.map_err(std::io::Error::other)?;
        }
        Ok(worktrees)
    }

    /// Puts in order what a program left that was killed in a step. Fails
    /// while a merge that was cut off can't be settled.
    async fn put_in_order(&self, settled: &mut Vec<MergeSettled>) -> Result<(), WorktreeError> {
        self.place.drop_scratch();
        let (known, unknown) = self.place.all()?;
        let mut unsettled = Ok(());
        for mut about in known {
            if self.place.merge(&about.id).exists() {
                match self.settle(&about.id).await {
                    Ok(how) => settled.push(told(about.id, how)),
                    Err(error) => {
                        tracing::warn!(id = %about.id, %error, "a merge waits to be settled");
                        unsettled = Err(WorktreeError::CutOffMerge(error.to_string()));
                    }
                }
                continue;
            }
            if !about.is_in_one_piece() && is_there(&about) {
                match self.in_one_piece(&about.id).await {
                    Ok(_) | Err(WorktreeError::ChangeIsOut) => {}
                    Err(error) => tracing::warn!(id = %about.id, %error, "a change is not back"),
                }
                continue;
            }
            let tidied = match (is_there(&about), about.is_partial) {
                (false, _) => self.away(&mut about).await,
                (true, true) => self.drop_partial(&mut about).await,
                (true, false) => Ok(()),
            };
            if let Err(error) = tidied {
                tracing::warn!(id = %about.id, %error, "part of a worktree is left");
            }
        }
        for id in unknown {
            if let Err(error) = self.place.forget(&id) {
                tracing::warn!(%id, %error, "part of a worktree is left");
            }
        }
        unsettled
    }
}

fn told(worktree: WorktreeId, how: Settled) -> MergeSettled {
    let (is_merged, left) = match how {
        Settled::Merged => (true, Vec::new()),
        Settled::PutBack(left) => (false, left),
    };
    MergeSettled {
        worktree,
        is_merged,
        left,
    }
}

fn is_there(about: &About) -> bool {
    about.start.is_some() && !about.goes
}

/// Holds the lock of a repository's worktrees until it is dropped.
struct Held(#[allow(dead_code)] std::fs::File);

async fn lock(path: &Path) -> Result<Held, WorktreeError> {
    let file = crate::owner_only::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    let since = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Held(file)),
            Err(TryLockError::WouldBlock) if since.elapsed() < PATIENCE => {
                tokio::time::sleep(LOOK_AGAIN).await;
            }
            Err(TryLockError::WouldBlock) => return Err(WorktreeError::Busy),
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
}
