//! The agents of the person and of the project, as the commands use them.
//!
//! Which agents there are and which may be used is the library's to know, in
//! the [`AgentKeeper`]. Here is what a terminal says about them: why one
//! can't be used, where it would send a chat, and the question about one
//! that came with the project.

use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use acton_reactive::prelude::*;

use super::chat_ui::{ask_about_file, FileQuestion, Said};
use super::error::CliError;
use super::settings::tilde;
use crate::agents::{
    AgentFile, AgentFolders, AgentKeeper, AgentList, AgentSource, AnswerAboutAgent, FoundAgent,
    LookAtAgents, NO_AGENT,
};
use crate::agreements::Answer;
use crate::approval::{make_safe, SETTINGS_TOOL};
use crate::config::conversation::{ConversationChoice, ConversationSettings, NotChosen};
use crate::conversation::{Conversation, EXIT_CONVERSATION_TOOL};
use crate::facade::ActonAI;
use crate::instructions::AnswerError;
use crate::memory::{MEMORY_FORGET_TOOL, MEMORY_SAVE_TOOL, MEMORY_SEARCH_TOOL, MEMORY_UPDATE_TOOL};
use crate::providers::{ProviderInfo, ProviderLocation};
use crate::session::choices::{ChoiceMade, ChooseForConversation};
use crate::session::sessions::Session;
use crate::tools::builtins::{BuiltinTools, ACTIVATE_SKILL_TOOL, LIST_SKILLS_TOOL};

/// How long the keeper gets for a look or a change. The files are small and
/// on this machine.
const KEEPER_REPLY: Duration = Duration::from_secs(10);

/// The agents a command run in one workspace has.
#[derive(Debug, Clone)]
pub(crate) struct AgentDesk {
    keeper: ActorHandle,
}

impl AgentDesk {
    /// Starts the keeper over the person's agents and those of the project
    /// that `workspace` is in.
    pub(crate) async fn open(runtime: &mut ActorRuntime, workspace: &Path) -> Self {
        let folders = match crate::agreements::shared_file() {
            Some(answers) => AgentFolders::new(answers).with_project(workspace),
            // With nowhere to keep a yes, nothing of a project can be used.
            None => AgentFolders::new(""),
        };
        Self {
            keeper: AgentKeeper::spawn(runtime, folders.with_own()).await,
        }
    }

    /// Asks the keeper one thing.
    pub(crate) async fn ask<M>(&self, request: M) -> Result<M::Response, CliError>
    where
        M: Request + ActonMessage + 'static,
    {
        let answer = self.keeper.ask_with_timeout(request, KEEPER_REPLY).await;
        answer.map_err(|error| {
            CliError::request(format!("the agents could not be looked at: {error}"))
        })
    }

    /// The agents as their files are now.
    pub(crate) async fn look(&self) -> Result<Arc<AgentList>, CliError> {
        Ok(self.ask(LookAtAgents).await?.now)
    }

    /// What there is to say of `agent` as a chat opens that runs as it.
    pub(crate) async fn said_of(&self, agent: &AgentFile, chat: &Conversation) -> String {
        let mut said = vec![format!("This session runs as the agent {}.", agent.name)];
        // That nobody could look is no news: the chat has the agent whole.
        let now = self.look().await.unwrap_or_default();
        if let Some(found) = now.changed_since(agent) {
            let takes = if found.standing.in_force() {
                "takes it as it is now"
            } else {
                "shows it as it is now, and asks"
            };
            said.push(format!(
                "It has changed since. `--agent {}` {takes}.",
                agent.name
            ));
        }
        said.extend(without_tools(agent, chat));
        said.join(" ")
    }

    /// The agent `name`, for a chat with nobody to ask.
    ///
    /// # Errors
    ///
    /// Says why it can't be used.
    pub(crate) async fn agreed(&self, name: &str) -> Result<FoundAgent, CliError> {
        let now = self.look().await?;
        now.get(name)
            .cloned()
            .ok_or_else(|| not_usable(&now, name, None))
    }

    /// The agent `name`, once the person at the terminal has agreed to it if
    /// it is the project's. `None` when they did not.
    ///
    /// # Errors
    ///
    /// Says why there is nothing to ask about.
    pub(crate) async fn agreed_or_asked(
        &self,
        name: &str,
        providers: &[ProviderInfo],
    ) -> Result<Option<FoundAgent>, CliError> {
        loop {
            let now = self.look().await?;
            if let Some(found) = now.get(name) {
                return Ok(Some(found.clone()));
            }
            // One that was left out is asked about again: they named it.
            let Some(found) = now.iter().find(|found| found.agent.name == name) else {
                return Err(not_usable(&now, name, None));
            };
            let wants = wants(&found.agent, providers);
            let said = ask_about_file(FileQuestion::about_agent(found, wants)).await;
            let answer = match said {
                Said::Use => Answer::Use,
                Said::LeaveOut => Answer::LeaveOut,
                Said::Later => return Ok(None),
            };
            let shown = found.shown.clone();
            match self.ask(AnswerAboutAgent { shown, answer }).await?.result {
                Ok(()) if answer == Answer::LeaveOut => return Ok(None),
                Ok(()) => {}
                Err(AnswerError::NotAsShown) => {
                    eprintln!("The file changed while you read it.");
                }
                Err(error) => return Err(not_usable(&now, name, Some(&error.to_string()))),
            }
        }
    }
}

impl AgentDesk {
    /// Does what `/agent` was entered with, and returns what to say of it.
    /// `ask` puts a question to the person.
    pub(crate) async fn told<F>(
        &self,
        rest: &str,
        chat: &Session,
        ai: &ActonAI,
        ask: impl Fn(FileQuestion) -> F,
    ) -> Vec<String>
    where
        F: Future<Output = Said>,
    {
        let told = match rest {
            "" => self.listed(chat, ai).await,
            NO_AGENT => self.nobody(chat, ai, ask).await,
            name => self.runs_as(name, chat, ai, ask).await,
        };
        told.unwrap_or_else(|why| vec![format!("{why}.")])
    }

    async fn listed(&self, chat: &Session, ai: &ActonAI) -> Result<Vec<String>, CliError> {
        let now = self.look().await?;
        let settings = chat.view().settings;
        let current = settings.own.agent();
        let providers = ai.providers();
        let mut lines: Vec<String> = Vec::new();
        for found in now.iter() {
            let agent = &found.agent;
            let is_current = current.is_some_and(|current| current.name == agent.name);
            let mark = if is_current { "●" } else { " " };
            let mut about = vec![format!("{mark} {}", agent.name)];
            if found.source == AgentSource::Project {
                about.push("project".to_string());
            }
            if !found.standing.in_force() {
                about.push("asks first".to_string());
            }
            // A line for each, set in under the name. What goes on in the
            // next row is then no name either.
            lines.push(about.join(" · "));
            lines.push(format!("      {}", make_safe(&agent.description)));
            lines.push(format!("      {}", answers_on(agent, &providers)));
        }
        if let Some(current) = current {
            lines.push(match now.get(&current.name) {
                _ if now.changed_since(current).is_some() => format!(
                    "{name} has changed since this chat took it. /agent {name} takes it as it is \
                     now.",
                    name = current.name
                ),
                Some(_) => format!("This chat runs as {}. /agent none goes back.", current.name),
                None => format!(
                    "This chat runs as {}, as it was when you chose it. /agent none goes back.",
                    current.name
                ),
            });
        } else if lines.is_empty() {
            let program = super::program_name();
            lines.push(format!(
                "There are no agents here. `{program} agent new` makes one."
            ));
        } else {
            lines.push("/agent NAME runs this chat as one of them.".to_string());
        }
        Ok(lines)
    }

    async fn nobody<F>(
        &self,
        chat: &Session,
        ai: &ActonAI,
        ask: impl Fn(FileQuestion) -> F,
    ) -> Result<Vec<String>, CliError>
    where
        F: Future<Output = Said>,
    {
        let view = chat.view();
        let Some(was) = view.settings.own.agent() else {
            return Ok(vec!["This chat runs as no agent.".to_string()]);
        };
        // An agent on this machine can have kept the chat here.
        let goes = view.sent_elsewhere_as(None, &ai.providers());
        if let Some(location) = &goes {
            let question = FileQuestion::about_no_agent(goes_to(location));
            if ask(question).await != Said::Use {
                return Ok(Vec::new());
            }
        }
        let made = choose(chat, ConversationChoice::Agent(None), goes).await?;
        if let ChoiceMade::Refused(why) = made {
            return Err(CliError::request(why.to_string()));
        }
        Ok(vec![format!(
            "This chat no longer runs as {}, from your next message.",
            was.name
        )])
    }

    async fn runs_as<F>(
        &self,
        name: &str,
        chat: &Session,
        ai: &ActonAI,
        ask: impl Fn(FileQuestion) -> F,
    ) -> Result<Vec<String>, CliError>
    where
        F: Future<Output = Said>,
    {
        let now = self.look().await?;
        let found = now.iter().find(|found| found.agent.name == name);
        let found = found.ok_or_else(|| not_usable(&now, name, None))?;
        let agent = &found.agent;
        let providers = ai.providers();
        can_run(agent, &providers)?;
        let goes = chat.view().sent_elsewhere_as(Some(agent), &providers);
        let mut wants = wants(agent, &providers);
        if let Some(location) = &goes {
            wants.push(goes_to(location));
        }
        if !found.standing.in_force() {
            let said = ask(FileQuestion::about_agent(found, wants)).await;
            let answer = match said {
                Said::Use => Answer::Use,
                Said::LeaveOut => Answer::LeaveOut,
                Said::Later => return Ok(Vec::new()),
            };
            let shown = found.shown.clone();
            let taken = self.ask(AnswerAboutAgent { shown, answer }).await?.result;
            if let Err(why) = taken {
                return Err(not_usable(&now, name, Some(&why.to_string())));
            }
            if answer == Answer::LeaveOut {
                return Ok(Vec::new());
            }
        } else if goes.is_some() && ask(FileQuestion::about_move(found, wants)).await != Said::Use {
            return Ok(Vec::new());
        }
        let made = choose(chat, ConversationChoice::agent(agent), goes).await?;
        let unsaved = match made {
            ChoiceMade::Refused(why) => return Err(cannot_run(agent, &why, &providers)),
            ChoiceMade::UntilClosed { why } => why,
            _ => None,
        };
        let mut said = vec![format!(
            "This chat runs as {} from your next message. It answers on {}.",
            agent.name,
            answers_on(agent, &providers)
        )];
        said.extend(does_without(agent, &chat.view().settings.tools_not_there));
        said.extend(unsaved.map(|why| {
            let why = make_safe(&why);
            format!("That is not kept with the chat: {why}.")
        }));
        Ok(said)
    }
}

/// Has the chat take `choice`. `agreed` is where the person was told that it
/// sends the chat.
async fn choose(
    chat: &Session,
    choice: ConversationChoice,
    agreed: Option<ProviderLocation>,
) -> Result<ChoiceMade, CliError> {
    let choose = ChooseForConversation::new(choice);
    let choose = match agreed {
        Some(place) => choose.agreed_to(place),
        None => choose,
    };
    let closed = || CliError::request("the chat has closed");
    let running = chat.running().await.ok_or_else(closed)?;
    let made = running.ask(choose).await;
    made.map_err(|_| closed())
}

/// Why the agent `name` can't be used, with what to do about it. `why` is
/// what went wrong, when that is known.
pub(crate) fn not_usable(now: &AgentList, name: &str, why: Option<&str>) -> CliError {
    let program = super::program_name();
    let shown = make_safe(name);
    if let Some(found) = now.iter().find(|found| found.agent.name == name) {
        let path = make_safe(&tilde(&found.shown.path));
        return CliError::request(match why {
            Some(why) => format!("the agent '{shown}' can't be used: {why} ({path})"),
            None => format!(
                "the agent '{shown}' {}, and you have not agreed to use it: {path}. Start \
                 `{program} chat --agent {shown}` once, which shows it to you and asks",
                match found.source {
                    AgentSource::Own => "is a link to a file that others can change",
                    _ => "comes from the project",
                }
            ),
        });
    }
    let file = format!("{name}.md");
    let mut problems = now.problems().iter();
    if let Some(problem) = problems.find(|problem| problem.path.ends_with(&file)) {
        let path = make_safe(&tilde(&problem.path));
        let why = make_safe(&problem.why.to_string());
        return CliError::request(format!("the agent '{shown}' can't be used: {why} ({path})"));
    }
    let names: Vec<_> = now.iter().map(|found| found.agent.name.as_str()).collect();
    CliError::request(if names.is_empty() {
        format!("there is no agent '{shown}', nor any other. `{program} agent new` makes one")
    } else {
        format!(
            "there is no agent '{shown}'. There are: {}",
            names.join(", ")
        )
    })
}

/// Where a chat goes that runs as `agent`, in a few words.
pub(crate) fn answers_on(agent: &AgentFile, providers: &[ProviderInfo]) -> String {
    let Some(name) = &agent.provider else {
        return "the provider the chat is on".to_string();
    };
    let shown = make_safe(name);
    match agent.provider_among(providers) {
        Some(provider) => format!("'{shown}', at {}", place(&provider.location)),
        None => format!("'{shown}', which is not one of your providers"),
    }
}

pub(crate) fn goes_to(location: &ProviderLocation) -> String {
    let place = place(location);
    format!("this chat goes to: {place}, all of it, with your next message")
}

fn place(location: &ProviderLocation) -> String {
    match location {
        ProviderLocation::ThisMachine => "this machine".to_string(),
        other => other
            .host()
            .map_or_else(|| "a place that is not known".to_string(), make_safe),
    }
}

/// The tools `agent` may use, in a few words.
pub(crate) fn tools_of(agent: &AgentFile) -> String {
    match agent.tools.as_deref() {
        None => "every tool the chat has".to_string(),
        Some([]) => "no tools".to_string(),
        Some(tools) => make_safe(&tools.join(", ")),
    }
}

/// The tools `agent` names that are none of acton-ai's own, said in a line.
/// Only a chat knows what its MCP servers bring.
pub(crate) fn not_built_in(agent: &AgentFile) -> Option<String> {
    let own = [
        MEMORY_SAVE_TOOL,
        MEMORY_SEARCH_TOOL,
        MEMORY_UPDATE_TOOL,
        MEMORY_FORGET_TOOL,
        LIST_SKILLS_TOOL,
        ACTIVATE_SKILL_TOOL,
        SETTINGS_TOOL,
        EXIT_CONVERSATION_TOOL,
    ];
    let own = [BuiltinTools::available(), own.to_vec()].concat();
    let others = agent.tools.iter().flatten();
    let others = others.filter(|tool| !own.contains(&tool.as_str()));
    let others: Vec<_> = others.map(String::as_str).collect();
    (!others.is_empty()).then(|| {
        format!(
            "Not among acton-ai's own tools, so only there when an MCP server brings it: {}.",
            make_safe(&others.join(", "))
        )
    })
}

/// What the person agrees to with an agent, a line for each.
fn wants(agent: &AgentFile, providers: &[ProviderInfo]) -> Vec<String> {
    vec![
        format!("answers on: {}", answers_on(agent, providers)),
        format!("may use: {}", tools_of(agent)),
    ]
}

/// Why no chat can run as `agent` with these providers, as things are.
///
/// # Errors
///
/// When its provider is not there or does not take its effort.
pub(crate) fn can_run(agent: &AgentFile, providers: &[ProviderInfo]) -> Result<(), CliError> {
    let own = ConversationSettings::default().running_as(agent, providers);
    own.map(|_| ())
        .map_err(|why| cannot_run(agent, &why, providers))
}

/// The tools that `agent` names and `conversation` has not, said in a line.
fn without_tools(agent: &AgentFile, conversation: &Conversation) -> Option<String> {
    let tools = agent.tools.iter().flatten();
    let missing = tools.filter(|tool| !conversation.knows_tool(tool));
    does_without(agent, &missing.cloned().collect::<Vec<_>>())
}

fn does_without(agent: &AgentFile, missing: &[String]) -> Option<String> {
    (!missing.is_empty()).then(|| {
        format!(
            "{} does without these tools, which this chat doesn't have: {}.",
            agent.name,
            make_safe(&missing.join(", "))
        )
    })
}

/// That `agent` was refused, with what to do about it.
pub(crate) fn cannot_run(
    agent: &AgentFile,
    why: &NotChosen,
    providers: &[ProviderInfo],
) -> CliError {
    let name = &agent.name;
    let program = super::program_name();
    CliError::request(match why {
        NotChosen::NoProvider { name: wanted } => {
            let names: Vec<_> = providers.iter().map(|one| one.name.as_str()).collect();
            format!(
                "the agent '{name}' answers on '{}', which is not one of your providers ({}). \
                 `{program} agent edit {name} --provider NAME` gives it another",
                make_safe(wanted),
                names.join(", ")
            )
        }
        why => format!("the agent '{name}' can't be used: {why}"),
    })
}
