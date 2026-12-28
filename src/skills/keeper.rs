//! The actor that owns which skills a running application has.
//!
//! It alone changes them: when the person answers about a skill of the
//! project, and when a look at the folders finds something else than the
//! look before. Whoever subscribed is then sent a [`SkillsChanged`].
//!
//! It never reads a file in a handler. A look is work beside the mailbox and
//! comes back as one message. There is one look at a time. Whoever asks for
//! one gets the answer when a look has come back that began after they
//! asked, and nobody looks while nobody asks.

use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;
use tokio::sync::watch;

use super::folders::{Seen, SkillFolders};
use super::{SkillRegistry, SkillsError};
use crate::agreements::{Agreements, Answer, CheckAgreement, FileShown, RecordAnswer};
use crate::instructions::{AnswerError, Standing};
use crate::tell;

/// How long the file with the person's answers gets.
const ANSWER_DEADLINE: Duration = Duration::from_secs(5);

/// How long whoever asks for a look waits for it.
const LOOK_DEADLINE: Duration = Duration::from_secs(2);

/// How long after a look that misses a skill the folders are looked at once
/// more. An editor may empty a file before it writes it, or move another
/// into its place.
const SECOND_LOOK: Duration = Duration::from_millis(150);

/// Which skills a running application has is different from now on.
///
/// Broadcast by the runtime that was given
/// [`skill_folders`](crate::facade::ActonAIBuilder::skill_folders), after an
/// answer of the person's and after a
/// [look](crate::facade::ActonAI::look_at_skills) at the folders. A turn that
/// runs keeps the skills it began with, and the next one has these.
#[acton_message]
#[non_exhaustive]
pub struct SkillsChanged {
    /// The skills as they are now.
    pub now: Arc<SkillRegistry>,
    /// What is different.
    pub changes: SkillChanges,
}

/// What is different between two lists of skills, by name. See
/// [`SkillRegistry::changes_since`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SkillChanges {
    /// Skills that can be used and could not before.
    pub added: Vec<String>,
    /// Skills that say something else, or lie somewhere else.
    pub changed: Vec<String>,
    /// Skills that could be used and cannot any more.
    pub gone: Vec<String>,
    /// Skills of the project that wait for the person's word and did not
    /// before, or not with this text. The model must not hear of them.
    pub waiting: Vec<String>,
}

impl SkillChanges {
    /// Whether nothing is different.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty()
            && self.changed.is_empty()
            && self.gone.is_empty()
            && self.waiting.is_empty()
    }
}

impl SkillRegistry {
    /// What is different here from the list `earlier`.
    #[must_use]
    pub fn changes_since(&self, earlier: &Self) -> SkillChanges {
        let mut changes = SkillChanges::default();
        for skill in self.iter() {
            let name = skill.name().to_string();
            match earlier.get(skill.name()) {
                None => changes.added.push(name),
                Some(was) if !skill.says_the_same_as(was) => changes.changed.push(name),
                Some(_) => {}
            }
        }
        let gone = earlier.iter().map(|skill| skill.name());
        let gone = gone.filter(|name| self.get(name).is_none());
        changes.gone = gone.map(ToString::to_string).collect();
        let waiting = self.waiting().filter(|theirs| {
            let mut waited = earlier.waiting();
            !waited.any(|was| was.shown == theirs.shown)
        });
        changes.waiting = waiting
            .map(|theirs| theirs.skill.name().to_string())
            .collect();
        changes
    }
}

/// The skills of a running application.
#[derive(Clone, Debug)]
pub(crate) struct Skills {
    now: watch::Receiver<Arc<SkillRegistry>>,
    /// Looks at the folders and takes answers, when folders are read.
    keeper: Option<ActorHandle>,
}

impl Skills {
    /// Skills that stay as they are.
    pub(crate) fn fixed(registry: SkillRegistry) -> Self {
        let (_, now) = watch::channel(Arc::new(registry));
        Self { now, keeper: None }
    }

    /// Reads `folders`, and starts the actor that keeps what is there. The
    /// skills in `given` stay as they are.
    pub(crate) async fn start(
        folders: SkillFolders,
        given: SkillRegistry,
        runtime: &mut ActorRuntime,
    ) -> Self {
        let agreements = match folders.answers() {
            Some(answers) => Some(Agreements::spawn(runtime, answers).await),
            None => None,
        };
        let looks = Looks {
            folders: Arc::new(folders),
            given: Arc::new(given),
            agreements,
        };
        let seen = looks.first().await;
        let (feed, now) = watch::channel(Arc::new(seen.registry(&looks.given)));
        let mut keeper = runtime.new_actor::<SkillKeeper>();
        keeper.model.works_with = Some(WorksWith {
            looks,
            feed: Arc::new(feed),
        });
        keeper.model.seen = Arc::new(seen);
        handle_messages(&mut keeper);
        Self {
            now,
            keeper: Some(keeper.start().await),
        }
    }

    pub(crate) fn now(&self) -> Arc<SkillRegistry> {
        Arc::clone(&self.now.borrow())
    }

    pub(crate) fn watch(&self) -> watch::Receiver<Arc<SkillRegistry>> {
        self.now.clone()
    }

    /// Whether a look may find others.
    pub(crate) const fn may_change(&self) -> bool {
        self.keeper.is_some()
    }

    /// Whether the model may be offered skills now or later on.
    pub(crate) fn may_have_any(&self) -> bool {
        self.keeper.is_some() || !self.now.borrow().is_empty()
    }

    /// The skills as a look finds them that begins now. Those that stay as
    /// they are need none.
    pub(crate) async fn look(&self) -> Result<Arc<SkillRegistry>, SkillsError> {
        let Some(keeper) = &self.keeper else {
            return Ok(self.now());
        };
        let looked = keeper.ask_with_timeout(LookAtSkills, LOOK_DEADLINE).await;
        looked
            .map(|looked| looked.now)
            .map_err(|error| SkillsError::LookFailed {
                reason: error.to_string(),
            })
    }

    pub(crate) async fn answer(&self, shown: FileShown, answer: Answer) -> Result<(), AnswerError> {
        let keeper = self.keeper.as_ref().ok_or(AnswerError::NotAsShown)?;
        let about = AnswerAboutSkill { shown, answer };
        match keeper.ask_with_timeout(about, ANSWER_DEADLINE * 2).await {
            Ok(taken) => taken.result,
            Err(error) => Err(AnswerError::NotKept {
                reason: error.to_string(),
            }),
        }
    }
}

/// What the person said about a skill of the project.
#[acton_message]
struct AnswerAboutSkill {
    shown: FileShown,
    answer: Answer,
}

#[acton_message]
struct SkillAnswerTaken {
    result: Result<(), AnswerError>,
}

impl Request for AnswerAboutSkill {
    type Response = SkillAnswerTaken;
}

/// Looks at the folders again.
#[acton_message]
struct LookAtSkills;

#[acton_message]
struct SkillsLooked {
    now: Arc<SkillRegistry>,
}

impl Request for LookAtSkills {
    type Response = SkillsLooked;
}

/// To the keeper: a look has come back.
#[acton_message]
struct Looked {
    /// What it found. `None` when that is just what is known.
    found: Option<Arc<Seen>>,
    /// How many answers had been taken when it began.
    answers: u64,
}

/// What a look at the folders needs.
#[derive(Clone, Debug)]
struct Looks {
    folders: Arc<SkillFolders>,
    /// The skills that are not from the folders.
    given: Arc<SkillRegistry>,
    /// Knows the person's answers, when there is a project whose skills are
    /// asked about.
    agreements: Option<ActorHandle>,
}

impl Looks {
    /// The look before the actor starts.
    async fn first(&self) -> Seen {
        let nothing = Arc::new(Seen::default());
        let found = self.find(&nothing).await.unwrap_or_default();
        self.with_standings(found, &nothing).await
    }

    /// Looks at the folders. `None` when all is as in `before`.
    async fn again(&self, before: &Arc<Seen>) -> Option<Seen> {
        let mut found = self.find(before).await?;
        if before.lost_one_in(&found) {
            tokio::time::sleep(SECOND_LOOK).await;
            found = self.find(before).await?;
        }
        if before.is_as(&found) {
            return None;
        }
        Some(self.with_standings(found, before).await)
    }

    /// Reads what is not as `before` has it. `None` when nobody could.
    async fn find(&self, before: &Arc<Seen>) -> Option<Seen> {
        let (folders, before) = (Arc::clone(&self.folders), Arc::clone(before));
        let found = runtime::task::spawn_blocking(move || folders.find(&before)).await;
        found.ok()
    }

    /// Asks what the person said about each of the project's skills, unless
    /// `before` knows.
    async fn with_standings(&self, mut found: Seen, before: &Seen) -> Seen {
        let Some(agreements) = &self.agreements else {
            return found;
        };
        let answers = found.answers.clone();
        // All at once: whoever knows the answers looks them up side by side,
        // and one after the other each would wait for a round of its own.
        let files = found.files.iter_mut();
        let asked = files
            .filter(|file| file.is_of_project())
            .filter_map(|file| {
                let shown = file.shown()?;
                let known = before.standing_of(file, answers.as_ref());
                Some(async move {
                    let standing = match known {
                        Some(standing) => standing,
                        None => {
                            let asked = agreements
                                .ask_with_timeout(CheckAgreement { shown }, ANSWER_DEADLINE)
                                .await;
                            let said = asked.ok().and_then(|checked| checked.result.ok());
                            Standing::by(said.as_ref())
                        }
                    };
                    file.standing = Some(standing);
                })
            });
        futures::future::join_all(asked).await;
        found
    }
}

/// What the keeper works with.
#[derive(Clone, Debug)]
struct WorksWith {
    looks: Looks,
    feed: Arc<watch::Sender<Arc<SkillRegistry>>>,
}

impl WorksWith {
    fn now(&self) -> Arc<SkillRegistry> {
        Arc::clone(&self.feed.borrow())
    }

    /// Lets `next` count, and says what is different.
    fn publish(&self, mut next: SkillRegistry) -> SkillsChanged {
        let before = self.now();
        next.follows(&before);
        let changes = next.changes_since(&before);
        let now = Arc::new(next);
        self.feed.send_replace(Arc::clone(&now));
        SkillsChanged { now, changes }
    }
}

/// Takes the person's answers one after the other, and looks at the folders
/// when somebody asks.
#[acton_actor]
struct SkillKeeper {
    /// Set before the actor starts.
    works_with: Option<WorksWith>,
    /// What the last look found.
    seen: Arc<Seen>,
    /// How many answers were taken.
    answers: u64,
    /// Those who wait for the look that is under way.
    looking: Option<Vec<OutboundEnvelope>>,
    /// Those who asked since it began.
    next: Vec<OutboundEnvelope>,
}

fn handle_messages(keeper: &mut ManagedActor<Idle, SkillKeeper>) {
    keeper.mutate_on::<AnswerAboutSkill>(|actor, ctx| {
        let AnswerAboutSkill { shown, answer } = ctx.message().clone();
        let asker = ctx.reply_envelope();
        actor.model.answers += 1;
        let works_with = actor.model.works_with.clone();
        let broker = actor.broker().clone();
        // The next answer waits until this one is kept.
        Reply::pending(async move {
            let kept = match works_with {
                Some(works_with) => keep(&works_with, shown, answer).await,
                None => Err(AnswerError::NotAsShown),
            };
            let changed = kept.as_ref().ok().cloned();
            if let Some(changed) = changed.filter(|changed| !changed.changes.is_empty()) {
                broker.broadcast(changed).await;
            }
            let result = kept.map(|_| ());
            asker.send(SkillAnswerTaken { result }).await;
        })
    });
    keeper.mutate_on_sync::<LookAtSkills>(|actor, ctx| {
        actor.model.next.push(ctx.reply_envelope());
        if actor.model.looking.is_none() {
            look(actor);
        }
    });
    keeper.mutate_on::<Looked>(|actor, ctx| {
        let Looked { found, answers } = ctx.message().clone();
        let mut asked = actor.model.looking.take().unwrap_or_default();
        // It may have asked about a skill before the person answered.
        if answers != actor.model.answers {
            asked.append(&mut actor.model.next);
            actor.model.next = asked;
            look(actor);
            return Reply::ready();
        }
        let Some(works_with) = actor.model.works_with.clone() else {
            return Reply::ready();
        };
        let changed = found.map(|found| {
            let next = found.registry(&works_with.looks.given);
            actor.model.seen = found;
            works_with.publish(next)
        });
        if !actor.model.next.is_empty() {
            look(actor);
        }
        let broker = actor.broker().clone();
        Reply::pending(async move {
            if let Some(changed) = changed.filter(|changed| !changed.changes.is_empty()) {
                broker.broadcast(changed).await;
            }
            let now = works_with.now();
            for asker in asked {
                let now = Arc::clone(&now);
                tell::the_asker(&asker, SkillsLooked { now }).await;
            }
        })
    });
}

/// Begins a look for everybody who has asked until now.
fn look(actor: &mut ManagedActor<Started, SkillKeeper>) {
    let model = &mut actor.model;
    let Some(works_with) = &model.works_with else {
        return;
    };
    model.looking = Some(std::mem::take(&mut model.next));
    let (looks, seen, answers) = (works_with.looks.clone(), model.seen.clone(), model.answers);
    let keeper = actor.handle().clone();
    actor.handle().tracker().spawn(async move {
        let found = looks.again(&seen).await.map(Arc::new);
        keeper.send(Looked { found, answers }).await;
    });
}

/// Writes the answer down, and then lets it count.
async fn keep(
    works_with: &WorksWith,
    shown: FileShown,
    answer: Answer,
) -> Result<SkillsChanged, AnswerError> {
    let mut registry = SkillRegistry::clone(&works_with.now());
    if !registry.answered(&shown, answer) {
        return Err(AnswerError::NotAsShown);
    }
    let Some(agreements) = &works_with.looks.agreements else {
        return Err(AnswerError::NotAsShown);
    };
    let record = RecordAnswer { shown, answer };
    let kept = agreements.ask_with_timeout(record, ANSWER_DEADLINE).await;
    let kept = kept.map_err(|error| error.to_string());
    kept.and_then(|recorded| recorded.result.map_err(|error| error.to_string()))
        .map_err(|reason| AnswerError::NotKept { reason })?;
    Ok(works_with.publish(registry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_host::ActorHost;
    use crate::skills::SkillSource;

    struct Place {
        _host: ActorHost,
        runtime: ActorRuntime,
        dir: tempfile::TempDir,
    }

    async fn place() -> Place {
        let (host, runtime) = ActorHost::launch().await.expect("the actors start");
        let dir = tempfile::tempdir().expect("a folder");
        std::fs::create_dir_all(dir.path().join("shop/.git")).expect("a checkout");
        std::fs::create_dir_all(dir.path().join("shop/api")).expect("a folder in it");
        Place {
            _host: host,
            runtime,
            dir,
        }
    }

    impl Place {
        fn write(&self, folder: &str, name: &str, says: &str) {
            let folder = self.dir.path().join(folder).join(name);
            std::fs::create_dir_all(&folder).expect("a folder");
            let text = format!("---\nname: {name}\ndescription: {says}\n---\n{says}\n");
            std::fs::write(folder.join("SKILL.md"), text).expect("a file");
        }

        async fn read(&mut self) -> Skills {
            self.read_with(SkillRegistry::new()).await
        }

        async fn read_with(&mut self, registry: SkillRegistry) -> Skills {
            let folders = SkillFolders::new()
                .with_own_in(self.dir.path().join("own"))
                .with_project(
                    self.dir.path().join("shop/api"),
                    self.dir.path().join("answers.jsonl"),
                );
            Skills::start(folders, registry, &mut self.runtime).await
        }
    }

    const PROJECT: &str = "shop/.agents/skills";

    fn waiting(registry: &SkillRegistry) -> Vec<(&str, Standing)> {
        let waiting = registry.waiting();
        waiting.map(|w| (w.skill.name(), w.standing)).collect()
    }

    #[tokio::test]
    async fn a_projects_skill_is_used_once_the_person_said_so_and_until_it_changes() {
        let mut place = place().await;
        place.write(PROJECT, "deploy", "Ship it.");
        place.write("own", "notes", "Take notes.");

        let skills = place.read().await;
        let before = skills.now();
        assert_eq!(before.source("notes"), Some(SkillSource::Personal));
        assert!(before.get("deploy").is_none() && before.list().len() == 1);
        assert_eq!(waiting(&before), [("deploy", Standing::New)]);
        let shown = before.waiting().next().expect("one waits").shown.clone();

        let other = FileShown::new(&shown.path, "Ship something else.");
        let refused = skills.answer(other, Answer::Use).await;
        assert_eq!(refused, Err(AnswerError::NotAsShown));
        assert!(skills.now().get("deploy").is_none());

        skills
            .answer(shown.clone(), Answer::Use)
            .await
            .expect("kept");
        let after = skills.now();
        assert_eq!(after.source("deploy"), Some(SkillSource::Project));
        assert!(after.get("deploy").is_some() && waiting(&after).is_empty());
        // Somebody who holds the earlier list keeps it.
        assert!(before.get("deploy").is_none());

        // The next start knows the answer, for the same text alone.
        assert!(place.read().await.now().get("deploy").is_some());
        place.write(PROJECT, "deploy", "Ship it twice.");
        let changed = place.read().await.now();
        assert!(changed.get("deploy").is_none());
        let was = Standing::Changed { was: Answer::Use };
        assert_eq!(waiting(&changed), [("deploy", was)]);
    }

    #[tokio::test]
    async fn an_agreement_can_be_taken_back() {
        let mut place = place().await;
        place.write(PROJECT, "deploy", "Ship it.");
        let skills = place.read().await;
        let shown = skills.now().waiting().next().expect("one").shown.clone();
        skills
            .answer(shown.clone(), Answer::Use)
            .await
            .expect("kept");
        skills.answer(shown, Answer::LeaveOut).await.expect("kept");
        let left = Standing::Answered(Answer::LeaveOut);
        for registry in [skills.now(), place.read().await.now()] {
            assert!(registry.get("deploy").is_none());
            assert_eq!(waiting(&registry), [("deploy", left)]);
        }
    }

    #[tokio::test]
    async fn the_first_to_have_a_name_keeps_it() {
        let mut place = place().await;
        for (folder, says) in [
            (PROJECT, "root"),
            ("shop/api/.agents/skills", "api"),
            ("own", "own"),
        ] {
            place.write(folder, "both", says);
            if folder != "own" {
                place.write(folder, "theirs", says);
            }
        }
        place.write("own", "given", "own");
        place.write("given", "given", "given");
        let given = place.dir.path().join("given");
        let given = SkillRegistry::from_paths(&[&given]).await.expect("loads");

        let now = place.read_with(given).await.now();

        assert_eq!(now.get("given").expect("there").content.trim(), "given");
        assert_eq!(now.source("given"), Some(SkillSource::Configured));
        assert_eq!(now.source("both"), Some(SkillSource::Personal));
        let theirs: Vec<_> = now.waiting().map(|w| w.skill.content.trim()).collect();
        assert_eq!(theirs, ["api"], "the closest folder comes first");
        let taken = now.skipped().iter();
        let taken = taken.filter(|s| matches!(s.error, SkillsError::NameTaken { .. }));
        assert_eq!(taken.count(), 4, "{:?}", now.skipped());
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_a_skill_is_passed_over_with_the_reason() {
        let mut place = place().await;
        let mut names = vec!["Release Notes", "-dash"];
        if !cfg!(windows) {
            // No folder can have such a name there.
            names.push("two\nlines");
        }
        for name in &names {
            place.write("own", name, "x");
            place.write(PROJECT, name, "x");
        }
        std::fs::create_dir_all(place.dir.path().join("own/empty")).expect("a folder");
        let now = place.read().await.now();
        assert!(now.is_empty() && now.waiting().next().is_none());
        assert_eq!(now.skipped().len(), 2 * names.len(), "{:?}", now.skipped());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_projects_link_out_of_the_checkout_is_not_followed_and_a_persons_is() {
        let mut place = place().await;
        place.write("elsewhere", "linked", "x");
        let target = place.dir.path().join("elsewhere/linked");
        for folder in ["own", PROJECT] {
            let folder = place.dir.path().join(folder);
            std::fs::create_dir_all(&folder).expect("a folder");
            let name = if folder.ends_with("own") { "a" } else { "b" };
            std::os::unix::fs::symlink(&target, folder.join(name)).expect("a link");
        }
        let now = place.read().await.now();
        assert_eq!(now.source("linked"), Some(SkillSource::Personal));
        assert!(now.waiting().next().is_none());
        assert!(matches!(
            now.skipped()[0].error,
            SkillsError::LeftOut {
                reason: crate::instructions::LeftOutReason::OutsideWorkspace { .. },
                ..
            }
        ));
    }

    /// The skill's file as it is asked about.
    fn shown(registry: &SkillRegistry) -> FileShown {
        registry.waiting().next().expect("one waits").shown.clone()
    }

    #[tokio::test]
    async fn a_look_finds_what_came_changed_and_went() {
        let mut place = place().await;
        place.write("own", "notes", "Take notes.");
        place.write("own", "tidy", "Tidy up.");
        let skills = place.read().await;
        let before = skills.now();
        let same = skills.look().await.expect("it looks");
        assert!(Arc::ptr_eq(&before, &same), "nothing was read again");

        place.write("own", "notes", "Take short notes.");
        place.write("own", "new", "Something new.");
        std::fs::remove_dir_all(place.dir.path().join("own/tidy")).expect("it goes");
        place.write(PROJECT, "deploy", "Ship it.");
        let now = skills.look().await.expect("it looks");

        assert_eq!(
            now.changes_since(&before),
            SkillChanges {
                added: vec!["new".into()],
                changed: vec!["notes".into()],
                gone: vec!["tidy".into()],
                waiting: vec!["deploy".into()],
            }
        );
        assert!(now.get("deploy").is_none(), "nobody said yes");
        assert_eq!(
            now.get("notes").expect("there").content.trim(),
            "Take short notes."
        );
        assert!(now.changes_since(&now).is_empty());
        // Somebody who holds the earlier list keeps it.
        assert!(before.get("new").is_none());
    }

    #[tokio::test]
    async fn a_yes_holds_until_a_look_finds_another_text() {
        let mut place = place().await;
        place.write(PROJECT, "deploy", "Ship it.");
        let skills = place.read().await;
        let agreed = shown(&skills.now());
        skills
            .answer(agreed.clone(), Answer::Use)
            .await
            .expect("kept");
        let looked = skills.look().await.expect("it looks");
        assert!(looked.get("deploy").is_some());

        place.write(PROJECT, "deploy", "Ship it twice.");
        let changed = skills.look().await.expect("it looks");
        let was = Standing::Changed { was: Answer::Use };
        assert_eq!(waiting(&changed), [("deploy", was)]);
        assert!(changed.get("deploy").is_none());
        // The earlier text can't be agreed to any more.
        let late = skills.answer(agreed, Answer::Use).await;
        assert_eq!(late, Err(AnswerError::NotAsShown));

        // An answer given in another application counts here.
        let other = place.read().await;
        let there = shown(&other.now());
        other.answer(there, Answer::Use).await.expect("kept");
        let looked = skills.look().await.expect("it looks");
        assert!(looked.get("deploy").is_some());
    }

    #[tokio::test]
    async fn an_answer_during_a_look_is_not_undone_by_it() {
        let mut place = place().await;
        for number in 0..20 {
            place.write(PROJECT, &format!("skill-{number}"), "Ship it.");
        }
        let skills = place.read().await;
        for _ in 0..20 {
            let about = shown(&skills.now());
            let name = about.path.parent().and_then(|at| at.file_name());
            let name = name.expect("a name").to_string_lossy().to_string();
            place.write("own", &format!("own-{name}"), "x");
            let (looked, answered) =
                futures::join!(skills.look(), skills.answer(about, Answer::Use));
            answered.expect("kept");
            looked.expect("it looks");
            assert!(skills.now().get(&name).is_some(), "{name}");
        }
    }

    #[tokio::test]
    async fn a_project_with_many_skills_is_looked_at_in_time_after_an_answer() {
        let mut place = place().await;
        for number in 0..250 {
            place.write(PROJECT, &format!("skill-{number}"), "Ship it.");
        }
        let skills = place.read().await;
        let about = shown(&skills.now());
        skills.answer(about, Answer::Use).await.expect("kept");
        let looked = skills.look().await.expect("it looks");
        assert_eq!((looked.list().len(), looked.waiting().count()), (1, 249));
    }

    #[tokio::test]
    async fn whoever_subscribed_is_told_of_a_change_and_of_nothing_else() {
        #[acton_actor]
        struct Listener {
            heard: Vec<SkillChanges>,
        }
        #[acton_message]
        struct WhatWasHeard;
        #[acton_message]
        struct Heard(Vec<SkillChanges>);
        impl Request for WhatWasHeard {
            type Response = Heard;
        }

        let mut place = place().await;
        let mut listener = place.runtime.new_actor::<Listener>();
        listener.mutate_on_sync::<SkillsChanged>(|actor, ctx| {
            actor.model.heard.push(ctx.message().changes.clone());
        });
        listener.act_on::<WhatWasHeard>(|actor, ctx| {
            let (asker, heard) = (ctx.reply_envelope(), actor.model.heard.clone());
            Reply::pending(async move { asker.send(Heard(heard)).await })
        });
        listener.handle().subscribe::<SkillsChanged>().await;
        let listener = listener.start().await;
        let heard = |many: usize| {
            let listener = listener.clone();
            async move {
                loop {
                    let heard = listener.ask(WhatWasHeard).await.expect("it answers").0;
                    if heard.len() >= many {
                        break heard;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        };

        let skills = place.read().await;
        skills.look().await.expect("it looks");
        place.write(PROJECT, "deploy", "Ship it.");
        skills.look().await.expect("it looks");
        skills.look().await.expect("it looks");
        let about = shown(&skills.now());
        skills.answer(about, Answer::Use).await.expect("kept");
        let deploy = || vec!["deploy".to_string()];
        let told = tokio::time::timeout(Duration::from_secs(10), heard(2)).await;
        assert_eq!(
            told.expect("it is told"),
            [
                SkillChanges {
                    waiting: deploy(),
                    ..SkillChanges::default()
                },
                SkillChanges {
                    added: deploy(),
                    ..SkillChanges::default()
                },
            ]
        );
    }

    /// An editor may empty a file and write it a moment later.
    #[tokio::test]
    async fn a_file_that_is_being_written_is_not_gone() {
        let mut place = place().await;
        place.write("own", "notes", "Take notes.");
        let skills = place.read().await;
        let file = place.dir.path().join("own/notes/SKILL.md");
        std::fs::write(&file, "").expect("it is emptied");
        let written = async {
            tokio::time::sleep(SECOND_LOOK / 3).await;
            place.write("own", "notes", "Take short notes.");
        };
        let (looked, ()) = futures::join!(skills.look(), written);
        let looked = looked.expect("it looks");
        assert!(looked.get("notes").is_some(), "{:?}", looked.skipped());

        std::fs::write(&file, "no skill").expect("it is written");
        let looked = skills.look().await.expect("it looks");
        assert!(looked.get("notes").is_none());
        assert_eq!(looked.skipped().len(), 1);
    }

    /// A safe start closes the places that the person's skills are in. What
    /// is linked to later lies in one that the model's tools may write to.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_new_link_out_of_the_persons_folder_waits_for_the_next_start() {
        use std::os::unix::fs::symlink;

        let mut place = place().await;
        place.write("own", "notes", "x");
        for name in ["known", "late", "twice"] {
            place.write("shop/tools", name, "x");
        }
        let at = place.dir.path().to_path_buf();
        symlink(at.join("shop/tools/known"), at.join("own/known")).expect("a link");
        // A linked folder whose file is a link too is closed with the rest.
        std::fs::create_dir(at.join("half")).expect("a folder");
        let half = at.join("half/SKILL.md");
        symlink(at.join("shop/tools/twice/SKILL.md"), half).expect("a link");
        symlink(at.join("half"), at.join("own/twice")).expect("a link");
        let skills = place.read().await;
        assert!(skills.now().get("known").is_some());

        place.write("shop/tools", "known", "Changed.");
        symlink(at.join("shop/tools/late"), at.join("own/late")).expect("a link");
        std::fs::create_dir(at.join("own/file")).expect("a folder");
        let file = at.join("own/file/SKILL.md");
        symlink(at.join("shop/tools/late/SKILL.md"), file).expect("a link");
        for _ in 0..2 {
            let looked = skills.look().await.expect("it looks");
            assert_eq!(
                looked.get("known").expect("there").content.trim(),
                "Changed."
            );
            assert!(looked.get("twice").is_some() && looked.get("late").is_none());
            let waits = looked.skipped().iter();
            let waits = waits.filter(|s| matches!(s.error, SkillsError::NextStart { .. }));
            assert_eq!(waits.count(), 2, "{:?}", looked.skipped());
        }
        assert!(place.read().await.now().get("late").is_some());
    }

    #[tokio::test]
    async fn the_model_keeps_its_tools_when_the_last_skill_goes() {
        let mut place = place().await;
        let skills = place.read().await;
        assert!(!skills.now().is_offered());
        place.write("own", "notes", "x");
        assert!(skills.look().await.expect("it looks").is_offered());
        std::fs::remove_dir_all(place.dir.path().join("own/notes")).expect("it goes");
        let looked = skills.look().await.expect("it looks");
        assert!(looked.is_empty() && looked.is_offered());
    }
}
