//! Tells the screen how the project stands whose coordinator the chat is
//! with, and does what the person wants about it.
//!
//! The coordinator's chat is one of the project's many: its tasks have
//! others, where their agents ask the person things. Those come here too, so
//! that an agent never waits for an answer in a chat that nobody looks at.

use std::sync::Arc;

use acton_reactive::prelude::*;
use futures::future::{pending, select_all, BoxFuture};
use futures::FutureExt as _;
use tokio::sync::watch;

use super::super::agents_md::AgentsDesk;
use super::super::project::{CallOfTask, ForProject, ProjectNow, ProjectSide};
use super::super::text::{Line, Tone};
use super::telling::Sources;
use super::{refused, Say};
use crate::cli::projects::limit;
use crate::projects::work::coordinator::{AnswerStart, StopAll};
use crate::projects::work::{
    ProjectView, PutOffTasks, StartTask, StopTask, TaskNow, TaskRuns, WatchTasks,
};
use crate::session::view::View;

/// How the project stands now.
#[acton_message]
pub(super) struct ProjectIs(pub(super) ProjectNow);

/// The chat of a task, as it is watched.
struct ChatOfTask {
    task: u32,
    agent: Option<String>,
    runs: TaskRuns,
    views: runtime::sync::watch::Receiver<View>,
}

/// Runs until `closed` says that the chat is, or the project is gone.
pub(super) async fn watch(told: Arc<Sources>, side: ProjectSide, mut closed: watch::Receiver<()>) {
    let mut project = match side.desk.ask(WatchTasks).await {
        Ok(watching) => watching.view,
        Err(error) => {
            tracing::warn!(%error, "the project's tasks are not shown");
            return;
        }
    };
    // The files that agents wait for the person to read, by their tasks.
    let mut asking: Vec<(u32, BoxFuture<'static, ()>)> = Vec::new();
    let mut shown = None;
    let mut has_changed = true;
    let mut was_answering = false;
    loop {
        let view = project.borrow_and_update().clone();
        // Nobody watches the project's file. What another program changed
        // there counts from the next time that the coordinator goes to work.
        let own = view.coordinator.as_ref();
        let is_answering = own.is_some_and(|own| own.now == TaskNow::Working);
        if is_answering && !was_answering {
            if let Err(error) = side.desk.project_now().await {
                tracing::warn!(%error, "the project's file was not looked at");
            }
        }
        was_answering = is_answering;
        let mut chats = chats_of(&view);
        let mut calls = Vec::new();
        let mut waits = Vec::new();
        for chat in &mut chats {
            let now = chat.views.borrow_and_update();
            calls.extend(now.asked_calls.iter().map(|call| CallOfTask {
                task: chat.task,
                agent: chat.agent.clone(),
                call: call.clone(),
            }));
            let files = chat.runs.instructions.as_ref();
            let files = files.filter(|_| !now.asked_files.is_empty());
            waits.extend(files.map(|its| (chat.task, its.files.clone())));
        }
        // The question goes with the task that waited for it.
        asking.retain(|(task, _)| waits.iter().any(|(waits, _)| waits == task));
        for (task, files) in waits {
            if !asking.iter().any(|(asks, _)| *asks == task) {
                let (told, desk) = (Arc::clone(&told), AgentsDesk::of(files));
                let settles = async move { told.settle(&desk).await };
                asking.push((task, settles.boxed()));
            }
        }
        let open: Vec<_> = calls.iter().map(|of| (of.task, of.call.ticket)).collect();
        if has_changed || shown.as_ref() != Some(&open) {
            shown = Some(open);
            told.screen
                .send(ProjectIs(ProjectNow { view, calls }))
                .await;
        }
        has_changed = tokio::select! {
            changed = project.changed() => match changed {
                Ok(()) => true,
                Err(_) => return,
            },
            _ = closed.changed() => return,
            () = one_changed(&mut chats) => false,
            () = one_is_settled(&mut asking) => false,
        };
    }
}

fn chats_of(view: &ProjectView) -> Vec<ChatOfTask> {
    let open = view.tasks.iter().filter_map(|one| {
        let runs = one.runs.clone()?;
        Some(ChatOfTask {
            task: one.task.number,
            agent: one.task.agent.clone(),
            views: runs.session.watch(),
            runs,
        })
    });
    open.collect()
}

async fn one_changed(chats: &mut [ChatOfTask]) {
    let changes = chats.iter_mut().map(|chat| {
        let changed = async {
            // One that is over says nothing any more.
            if chat.views.changed().await.is_err() {
                pending::<()>().await;
            }
        };
        changed.boxed()
    });
    let changes: Vec<_> = changes.collect();
    if changes.is_empty() {
        return pending().await;
    }
    select_all(changes).await;
}

async fn one_is_settled(asking: &mut Vec<(u32, BoxFuture<'static, ()>)>) {
    if asking.is_empty() {
        return pending().await;
    }
    let ((), at, _) = select_all(asking.iter_mut().map(|(_, asks)| asks)).await;
    drop(asking.swap_remove(at));
}

/// Does what the person wants. What takes its time is done beside the
/// screen's mailbox, and `screen` says what came of it.
pub(super) async fn does(side: &ProjectSide, screen: &ActorHandle, wanted: ForProject) {
    let (side, to) = (side.clone(), screen.clone());
    let says = async move {
        match wanted {
            ForProject::AnswerStart { id, answer } => {
                side.desk.work().send(AnswerStart { id, answer }).await;
                Vec::new()
            }
            // It goes to the task's own chat.
            ForProject::AnswerCall { .. } => Vec::new(),
            ForProject::GoOn { tasks, go: false } => {
                match side.desk.ask(PutOffTasks { tasks }).await {
                    Ok(_) => Vec::new(),
                    Err(why) => vec![refused(why.to_string())],
                }
            }
            ForProject::GoOn { tasks, go: true } => {
                let mut lines = Vec::new();
                for number in tasks {
                    let started = side.desk.ask(StartTask { number }).await;
                    let started = started.map_err(|why| why.to_string());
                    let started =
                        started.and_then(|started| started.result.map_err(|why| why.to_string()));
                    if let Err(why) = started {
                        lines.push(refused(format!("Task {number}: {why}")));
                    }
                }
                lines
            }
            ForProject::Limit(most) => match side.desk.limit(most).await {
                Ok(found) => {
                    let most = limit(found.project.budget).unwrap_or_default();
                    vec![Line::plain("  ").with(Tone::Good, "✓").with(
                        Tone::Dim,
                        format!(" All tasks together may use {most} from now on."),
                    )]
                }
                Err(why) => vec![refused(why.to_string())],
            },
            ForProject::Stop(None) => match side.desk.ask(StopAll).await {
                Ok(_) => vec![Line::dim(
                    "  Everything has stopped, and what the agents did is kept. The coordinator \
                     starts nothing until you write to it.",
                )],
                Err(why) => vec![refused(why.to_string())],
            },
            ForProject::Stop(Some(number)) => {
                let stopped = side.desk.ask(StopTask { number }).await;
                let stopped = stopped.map_err(|why| why.to_string());
                let stopped =
                    stopped.and_then(|stopped| stopped.result.map_err(|why| why.to_string()));
                match stopped {
                    Ok(_) => vec![Line::dim(format!(
                        "  Task {number} has stopped. What its agent did is kept."
                    ))],
                    Err(why) => vec![refused(format!("Task {number}: {why}"))],
                }
            }
            ForProject::Task(words) => {
                let is_diff = words.starts_with("diff");
                let said = (side.does)(Arc::clone(&side.desk), words).await;
                let tone = |line: &str| match line.chars().next() {
                    Some('+') if is_diff => Tone::Good,
                    Some('-') if is_diff => Tone::Bad,
                    _ => Tone::Plain,
                };
                let lines = said.lines.into_iter();
                let lines = lines.map(|line| Line::plain("  ").with(tone(&line), line));
                let why = said.refused.unwrap_or_default();
                let mut why = why.lines().map(str::to_string);
                let first = why.next().map(refused);
                let rest = why.map(|line| Line::plain(format!("    {line}")));
                lines.chain(first).chain(rest).collect()
            }
        }
    };
    screen.tracker().spawn(async move {
        let lines = says.await;
        to.send(Say { lines }).await;
    });
}
