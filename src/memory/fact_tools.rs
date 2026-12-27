//! The tools a model keeps a project's facts with.
//!
//! Four tools, given to a conversation by [`MemoryTools::install`]:
//! `memory_save`, `memory_search`, `memory_update` and `memory_forget`. They
//! are ordinary tools: a call is checked against the run's tool policy,
//! asked about where calls are asked about, written to the audit trail and
//! the run record, and shown on the chat screen, like a call to any other
//! tool.
//!
//! A tool owns nothing. Each call is one request to the chat's
//! [`ProjectMemory`](super::ProjectMemory) actor, and the answer is what the
//! model is told. The project and the session are that actor's and fixed when
//! it starts, so a model cannot save into another project or under another
//! session's name by passing an argument.

use crate::conversation::ConversationBuilder;
use crate::error::ActonAIError;
use crate::memory::facts::{Fact, FactChange, FactError, MAX_FACT_CHARS, MAX_FACT_TAGS};
use crate::memory::project_memory::{Call, CallMemory, Did, MEMORY_REPLY};
use crate::messages::ToolDefinition;
use crate::tools::{ToolError, ToolExecutionFuture, ToolExecutorTrait};
use acton_reactive::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

/// The tool that saves a fact.
pub const MEMORY_SAVE_TOOL: &str = "memory_save";
/// The tool that looks facts up.
pub const MEMORY_SEARCH_TOOL: &str = "memory_search";
/// The tool that corrects a fact.
pub const MEMORY_UPDATE_TOOL: &str = "memory_update";
/// The tool that removes a fact.
pub const MEMORY_FORGET_TOOL: &str = "memory_forget";

/// The memory tools that change what is saved.
pub const MEMORY_WRITE_TOOLS: [&str; 3] =
    [MEMORY_SAVE_TOOL, MEMORY_UPDATE_TOOL, MEMORY_FORGET_TOOL];

/// How many facts a search returns when the model does not say.
const DEFAULT_SEARCH_LIMIT: usize = 10;

/// The most facts one search returns.
const MAX_SEARCH_LIMIT: usize = 25;

/// The memory tools of one chat, which send the model's calls to the chat's
/// [`ProjectMemory`](super::ProjectMemory).
#[derive(Debug, Clone)]
pub struct MemoryTools {
    memory: ActorHandle,
}

impl MemoryTools {
    /// Tools that send their calls to `memory`, the
    /// [`ProjectMemory`](super::ProjectMemory) of the chat they are for.
    #[must_use]
    pub const fn new(memory: ActorHandle) -> Self {
        Self { memory }
    }

    /// Gives a conversation the four tools.
    ///
    /// # Errors
    ///
    /// When the conversation already has a tool by one of their names.
    pub fn install(
        self,
        builder: ConversationBuilder,
    ) -> Result<ConversationBuilder, ActonAIError> {
        builder
            .with_tool_executor(save_definition(), SaveTool(self.clone()))?
            .with_tool_executor(search_definition(), SearchTool(self.clone()))?
            .with_tool_executor(update_definition(), UpdateTool(self.clone()))?
            .with_tool_executor(forget_definition(), ForgetTool(self))
    }

    async fn call(&self, call: Call) -> Result<Did, FactError> {
        let called = self
            .memory
            .ask_with_timeout(CallMemory { call }, MEMORY_REPLY);
        called
            .await
            .map_err(|error| FactError::Unanswered {
                reason: error.to_string(),
            })?
            .outcome
    }
}

/// What `memory_save` answers when the fact was there word for word.
const ALREADY_SAVED: &str = "already saved, nothing changed";

/// What `memory_save` answers when a fact says nearly the same.
const NEARLY_SAVED: &str = "not saved, this fact already says nearly the same";

/// What the model is to do about it.
const NEARLY_SAVED_NEXT: &str = "Nothing changed. If the new wording is better, call \
                                 memory_update with this id. Otherwise tell the user it was \
                                 already saved.";

/// Whether a memory tool's answer says that it left the project's facts
/// as they were.
#[must_use]
pub fn changed_nothing(answer: &Value) -> bool {
    matches!(
        answer["result"].as_str(),
        Some(ALREADY_SAVED | NEARLY_SAVED)
    )
}

// =============================================================================
// What the model is told
// =============================================================================

/// Said with a correction that changed a fact's text and left its tags.
const KEPT_TAGS_NOTE: &str = "The tags were kept as they were. If one no longer fits the new \
                              text, call memory_update again with the full list of tags.";

/// A fact as a tool reports it: its short ID, what it says, and where it
/// came from.
fn told(fact: &Fact) -> Value {
    let mut told = json!({
        "id": fact.handle(),
        "content": fact.content,
        "saved": fact.created_at,
        "saved_by": fact.source.origin.as_str(),
    });
    if let Value::Object(map) = &mut told {
        if !fact.tags.is_empty() {
            map.insert("tags".to_string(), json!(fact.tags));
        }
        if let Some(updated) = &fact.updated_at {
            map.insert("updated".to_string(), json!(updated));
        }
    }
    told
}

/// A refusal as the model reads it. The reason says what to do instead, so
/// it goes to the model as it is.
fn refused(tool: &'static str, error: &FactError) -> ToolError {
    ToolError::execution_failed(tool, error.to_string())
}

/// The memory answered another call than was asked. It does not.
fn mixed_up(tool: &'static str) -> ToolError {
    ToolError::execution_failed(tool, "the memory store answered another call")
}

fn arguments<T: for<'de> Deserialize<'de>>(
    tool: &'static str,
    args: Value,
) -> Result<T, ToolError> {
    // Some providers send `null` for a call with no arguments.
    let args = if args.is_null() { json!({}) } else { args };
    serde_json::from_value(args)
        .map_err(|e| ToolError::validation_failed(tool, format!("invalid arguments: {e}")))
}

// =============================================================================
// memory_save
// =============================================================================

fn save_definition() -> ToolDefinition {
    ToolDefinition {
        name: MEMORY_SAVE_TOOL.to_string(),
        description: format!(
            "Save one fact about this project for every later chat here: a decision, a \
             convention, how to build or test, a habit or preference the user states (\"I \
             always\", \"I prefer\"), anything they ask you to remember. Not secrets, not \
             what only this chat needs or a project file already says. One thing per fact, as \
             a plain sentence that stands on its own, at most {MAX_FACT_CHARS} characters. \
             Never say something is noted or remembered unless a memory tool saved it."
        ),
        input_schema: json!({
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The fact."
                },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": format!("Up to {MAX_FACT_TAGS} words to find it by.")
                }
            },
            "required": ["content"]
        }),
        // A change to what later chats are told: it waits for the audit
        // trail like any other change, and runs one at a time.
        idempotent: false,
        parallel: false,
    }
}

#[derive(Debug, Deserialize)]
struct SaveArgs {
    content: String,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Debug)]
struct SaveTool(MemoryTools);

impl ToolExecutorTrait for SaveTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let tools = self.0.clone();
        Box::pin(async move {
            let SaveArgs { content, tags } = arguments(MEMORY_SAVE_TOOL, args)?;
            let (fact, result, next) = match tools.call(Call::Save { content, tags }).await {
                Ok(Did::Saved(saved)) if saved.created => (saved.fact, "saved", None),
                Ok(Did::Saved(saved)) => (saved.fact, ALREADY_SAVED, None),
                Err(FactError::NearlySaved { fact }) => {
                    (*fact, NEARLY_SAVED, Some(NEARLY_SAVED_NEXT))
                }
                Ok(_) => return Err(mixed_up(MEMORY_SAVE_TOOL)),
                Err(error) => return Err(refused(MEMORY_SAVE_TOOL, &error)),
            };
            let mut answer = told(&fact);
            if let Value::Object(map) = &mut answer {
                map.insert("result".to_string(), json!(result));
                if let Some(next) = next {
                    map.insert("next".to_string(), json!(next));
                }
            }
            Ok(answer)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        arguments::<SaveArgs>(MEMORY_SAVE_TOOL, args.clone()).map(|_| ())
    }
}

// =============================================================================
// memory_search
// =============================================================================

fn search_definition() -> ToolDefinition {
    ToolDefinition {
        name: MEMORY_SEARCH_TOOL.to_string(),
        description: format!(
            "Look up this project's saved facts, also ones the system prompt does not list. \
             Matches words, not meaning. No query lists the newest {DEFAULT_SEARCH_LIMIT}."
        ),
        input_schema: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Words to look for."
                },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Only facts with all of these tags."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_LIMIT,
                    "description": "Most to return."
                }
            },
            "required": []
        }),
        idempotent: true,
        parallel: true,
    }
}

#[derive(Debug, Deserialize)]
struct SearchArgs {
    #[serde(default)]
    query: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug)]
struct SearchTool(MemoryTools);

impl ToolExecutorTrait for SearchTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let tools = self.0.clone();
        Box::pin(async move {
            let SearchArgs { query, tags, limit } = arguments(MEMORY_SEARCH_TOOL, args)?;
            let limit = limit
                .unwrap_or(DEFAULT_SEARCH_LIMIT)
                .clamp(1, MAX_SEARCH_LIMIT);
            let search = Call::Search { query, tags, limit };
            let Did::Found {
                facts,
                saved_in_project,
            } = tools
                .call(search)
                .await
                .map_err(|error| refused(MEMORY_SEARCH_TOOL, &error))?
            else {
                return Err(mixed_up(MEMORY_SEARCH_TOOL));
            };
            Ok(json!({
                "facts": facts.iter().map(told).collect::<Vec<_>>(),
                "found": facts.len(),
                "saved_in_project": saved_in_project,
            }))
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        arguments::<SearchArgs>(MEMORY_SEARCH_TOOL, args.clone()).map(|_| ())
    }
}

// =============================================================================
// memory_update
// =============================================================================

fn update_definition() -> ToolDefinition {
    ToolDefinition {
        name: MEMORY_UPDATE_TOOL.to_string(),
        description: "Correct a saved fact: give its id and the new text, new tags, or both. \
                      The new text replaces all of the old, so keep every part that still \
                      holds."
            .to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The fact's id, as listed."
                },
                "content": {
                    "type": "string",
                    "description": "The whole fact as it should now read."
                },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "New tags, replacing the old ones."
                }
            },
            "required": ["id"]
        }),
        idempotent: false,
        parallel: false,
    }
}

#[derive(Debug, Deserialize)]
struct UpdateArgs {
    id: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tags: Option<Vec<String>>,
}

#[derive(Debug)]
struct UpdateTool(MemoryTools);

impl ToolExecutorTrait for UpdateTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let tools = self.0.clone();
        Box::pin(async move {
            let args: UpdateArgs = arguments(MEMORY_UPDATE_TOOL, args)?;
            let UpdateArgs { id, content, tags } = args;
            let call = Call::Update {
                reference: id,
                change: FactChange { content, tags },
            };
            let updated = tools.call(call).await;
            let Did::Updated { before, fact } =
                updated.map_err(|error| refused(MEMORY_UPDATE_TOOL, &error))?
            else {
                return Err(mixed_up(MEMORY_UPDATE_TOOL));
            };

            let mut answer = told(&fact);
            if let Value::Object(map) = &mut answer {
                map.insert("result".to_string(), json!("updated"));
                // A corrected text often leaves a tag that named the old
                // one, whether the tags went unmentioned or were sent again
                // as they stood. The model is shown them, in the answer and
                // not in the prompt, so it can put that right.
                let left_behind = before.is_some_and(|before| {
                    before.content != fact.content && before.tags == fact.tags
                });
                if left_behind && !fact.tags.is_empty() {
                    map.insert("note".to_string(), json!(KEPT_TAGS_NOTE));
                }
            }
            Ok(answer)
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        arguments::<UpdateArgs>(MEMORY_UPDATE_TOOL, args.clone()).map(|_| ())
    }
}

// =============================================================================
// memory_forget
// =============================================================================

fn forget_definition() -> ToolDefinition {
    ToolDefinition {
        name: MEMORY_FORGET_TOOL.to_string(),
        description: "Remove a saved fact that is no longer true or wanted.".to_string(),
        input_schema: json!({
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "The fact's id, as listed."
                }
            },
            "required": ["id"]
        }),
        idempotent: false,
        parallel: false,
    }
}

#[derive(Debug, Deserialize)]
struct ForgetArgs {
    id: String,
}

#[derive(Debug)]
struct ForgetTool(MemoryTools);

impl ToolExecutorTrait for ForgetTool {
    fn may_change(&self, _args: &serde_json::Value) -> crate::tools::MayChange {
        crate::tools::MayChange::Nothing
    }

    fn execute(&self, args: Value) -> ToolExecutionFuture {
        let tools = self.0.clone();
        Box::pin(async move {
            let ForgetArgs { id } = arguments(MEMORY_FORGET_TOOL, args)?;
            let forgotten = tools.call(Call::Forget { reference: id }).await;
            let Did::Forgotten(fact) =
                forgotten.map_err(|error| refused(MEMORY_FORGET_TOOL, &error))?
            else {
                return Err(mixed_up(MEMORY_FORGET_TOOL));
            };
            Ok(json!({
                "result": "forgotten",
                "id": fact.handle(),
                "content": fact.content,
            }))
        })
    }

    fn validate_args(&self, args: &Value) -> Result<(), ToolError> {
        arguments::<ForgetArgs>(MEMORY_FORGET_TOOL, args.clone()).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::fact_store::ListFactEvents;
    use crate::memory::facts::{FactAction, FactOrigin};
    use crate::memory::{
        CreateSession, FactStore, FactStoreConfig, InitMemoryStore, MemoryStore, PersistenceConfig,
        ProjectMemory, ProjectMemoryConfig,
    };
    use crate::prelude::ActorHost;
    use crate::types::AgentId;

    /// A store that keeps its facts in memory. The host comes back too: the
    /// actors live as long as it does.
    async fn started() -> (ActorHost, ActorRuntime, ActorHandle) {
        let (host, mut runtime) = ActorHost::launch().await.expect("the actors start");
        let secrets = crate::secrets::SecretSource::default();
        let store = FactStore::start(&mut runtime, &FactStoreConfig::in_memory(), secrets)
            .await
            .expect("a store in memory opens");
        (host, runtime, store)
    }

    /// The tools of the chat `api` about one project.
    async fn tools_in(
        runtime: &mut ActorRuntime,
        store: &ActorHandle,
        project: &str,
    ) -> MemoryTools {
        let config = ProjectMemoryConfig::new(store.clone(), project).for_session("api");
        let memory = ProjectMemory::start(runtime, config).await;
        MemoryTools::new(memory.expect("the facts are read"))
    }

    async fn tools(runtime: &mut ActorRuntime, store: &ActorHandle) -> MemoryTools {
        tools_in(runtime, store, "/work/api").await
    }

    #[tokio::test]
    async fn a_fact_names_the_application_and_the_turn_it_was_saved_in() {
        let (_host, mut runtime, store) = started().await;
        let sessions = MemoryStore::spawn(&mut runtime).await;
        sessions
            .ask(InitMemoryStore {
                config: PersistenceConfig::in_memory(),
            })
            .await
            .expect("the store answers")
            .result
            .expect("the database opens");
        sessions
            .ask(CreateSession {
                name: "api".to_string(),
                agent_id: AgentId::new(),
                system_prompt: None,
                metadata: None,
                project: None,
                conversation: None,
            })
            .await
            .expect("the store answers")
            .result
            .expect("the session is created");

        for (chat, content) in [("api", "Tests need nextest"), ("gone", "CI runs on Linux")] {
            let config = ProjectMemoryConfig::new(store.clone(), "/work/api")
                .in_app("desk")
                .for_session(chat)
                .counting_turns_in(sessions.clone());
            let memory = ProjectMemory::start(&mut runtime, config).await;
            SaveTool(MemoryTools::new(memory.expect("the facts are read")))
                .execute(json!({ "content": content }))
                .await
                .expect("the fact saves");
        }

        let events = store
            .ask(ListFactEvents {
                project: "/work/api".to_string(),
            })
            .await
            .unwrap()
            .result
            .unwrap();
        assert!(events.iter().all(|e| e.app.as_deref() == Some("desk")));
        // A chat nobody keeps has no turn to name, and its fact is saved.
        assert_eq!(
            events.iter().map(|e| e.turn).collect::<Vec<_>>(),
            [Some(1), None]
        );
        runtime.shutdown_all().await.unwrap();
    }

    fn reason(error: &ToolError) -> String {
        error.to_string()
    }

    #[tokio::test]
    async fn a_correction_says_the_tags_were_kept_only_when_it_left_them() {
        let (_host, mut runtime, store) = started().await;
        let tools = tools(&mut runtime, &store).await;
        let id = SaveTool(tools.clone())
            .execute(json!({ "content": "The next release is Blue Heron", "tags": ["blue-heron"] }))
            .await
            .expect("the fact saves")["id"]
            .as_str()
            .expect("an id")
            .to_string();
        let update = |args: Value| UpdateTool(tools.clone()).execute(args);

        // The text changed and the tags were not mentioned.
        let kept = update(json!({ "id": id, "content": "The next release is Grey Wagtail" }))
            .await
            .expect("the fact changes");
        assert_eq!(kept["tags"], json!(["blue-heron"]));
        assert_eq!(kept["note"], KEPT_TAGS_NOTE);

        // The model said what the tags are, or changed only them.
        let both =
            update(json!({ "id": id, "content": "Next: Grey Wagtail", "tags": ["release"] }))
                .await
                .expect("the fact changes");
        assert!(both.get("note").is_none(), "{both}");
        let tags = update(json!({ "id": id, "tags": ["grey-wagtail"] }))
            .await
            .expect("the fact changes");
        assert!(tags.get("note").is_none(), "{tags}");

        // The text changed and the tags were sent again as they stood,
        // in other letters: a tag may still name the old text.
        let again =
            update(json!({ "id": id, "content": "Next: Pied Wagtail", "tags": ["Grey-Wagtail"] }))
                .await
                .expect("the fact changes");
        assert_eq!(again["tags"], json!(["grey-wagtail"]));
        assert_eq!(again["note"], KEPT_TAGS_NOTE);

        // The same text sent again changed nothing, so nothing is said.
        let same = update(json!({ "id": id, "content": "Next: Pied Wagtail" }))
            .await
            .expect("the call is answered");
        assert!(same.get("note").is_none(), "{same}");

        // A fact with no tags has none to mention.
        let bare = SaveTool(tools.clone())
            .execute(json!({ "content": "Tests need cargo nextest" }))
            .await
            .expect("the fact saves");
        let bare = update(json!({ "id": bare["id"], "content": "Tests need nextest" }))
            .await
            .expect("the fact changes");
        assert!(bare.get("note").is_none(), "{bare}");

        runtime.shutdown_all().await.expect("shutdown");
    }

    #[tokio::test]
    async fn a_saved_fact_is_found_changed_and_forgotten_through_the_tools() {
        let (_host, mut runtime, store) = started().await;
        let tools = tools(&mut runtime, &store).await;

        let saved = SaveTool(tools.clone())
            .execute(json!({ "content": "Tests need cargo test", "tags": ["Testing"] }))
            .await
            .expect("the fact saves");
        assert_eq!(saved["result"], "saved");
        assert_eq!(saved["content"], "Tests need cargo test");
        assert_eq!(saved["tags"], json!(["testing"]));
        assert_eq!(saved["saved_by"], "model");
        let id = saved["id"].as_str().expect("an id").to_string();
        assert_eq!(id.len(), 6);

        let found = SearchTool(tools.clone())
            .execute(json!({ "query": "tests" }))
            .await
            .expect("the search answers");
        assert_eq!(found["found"], 1);
        assert_eq!(found["saved_in_project"], 1);
        assert_eq!(found["facts"][0]["id"], id.as_str());

        let updated = UpdateTool(tools.clone())
            .execute(json!({ "id": id, "content": "Tests need cargo nextest" }))
            .await
            .expect("the fact changes");
        assert_eq!(updated["result"], "updated");
        assert_eq!(updated["content"], "Tests need cargo nextest");
        assert_eq!(updated["tags"], json!(["testing"]));
        assert!(updated["updated"].is_string());
        // The text changed and the tags were not mentioned: the model is
        // told they stayed, so it can drop one that named the old text.
        assert_eq!(updated["note"], KEPT_TAGS_NOTE);

        let forgotten = ForgetTool(tools.clone())
            .execute(json!({ "id": id }))
            .await
            .expect("the fact is forgotten");
        assert_eq!(forgotten["result"], "forgotten");
        assert_eq!(forgotten["content"], "Tests need cargo nextest");

        let after = SearchTool(tools)
            .execute(Value::Null)
            .await
            .expect("a search with no arguments answers");
        assert_eq!(after["found"], 0);

        // Each of the three changes is in the history, as the model's, from
        // the session the tools were made for.
        let events = store
            .ask(ListFactEvents {
                project: "/work/api".to_string(),
            })
            .await
            .unwrap()
            .result
            .unwrap();
        assert_eq!(
            events.iter().map(|e| e.action).collect::<Vec<_>>(),
            [
                FactAction::Saved,
                FactAction::Updated,
                FactAction::Forgotten
            ]
        );
        assert!(events.iter().all(|e| e.by == FactOrigin::Model));
        assert!(events.iter().all(|e| e.session.as_deref() == Some("api")));

        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn saving_a_fact_in_other_words_points_at_the_one_that_is_there() {
        let (_host, mut runtime, store) = started().await;
        let tool = SaveTool(tools(&mut runtime, &store).await);

        let first = tool
            .execute(json!({ "content": "The user always tests with cargo nextest" }))
            .await
            .unwrap();
        // What the live trial saw saved beside it in 7 of 10 chats.
        let again = tool
            .execute(json!({ "content": "We always test with cargo nextest" }))
            .await
            .unwrap();

        assert_eq!(again["result"], NEARLY_SAVED);
        assert_eq!(again["id"], first["id"]);
        assert_eq!(again["content"], "The user always tests with cargo nextest");
        assert!(changed_nothing(&again));
        assert!(!changed_nothing(&first));

        // Another fact about the same thing is still saved.
        let other = tool
            .execute(json!({ "content": "We never test with cargo test" }))
            .await
            .unwrap();
        assert_eq!(other["result"], "saved");

        let held = SearchTool(tools(&mut runtime, &store).await)
            .execute(Value::Null)
            .await
            .unwrap();
        assert_eq!(held["found"], 2);

        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn saving_the_same_fact_again_says_so_and_adds_nothing() {
        let (_host, mut runtime, store) = started().await;
        let tool = SaveTool(tools(&mut runtime, &store).await);

        let first = tool
            .execute(json!({ "content": "The release is cut from main" }))
            .await
            .unwrap();
        let again = tool
            .execute(json!({ "content": "the release is cut from MAIN" }))
            .await
            .unwrap();

        assert_eq!(again["result"], "already saved, nothing changed");
        assert_eq!(again["id"], first["id"]);
        assert_eq!(again["content"], "The release is cut from main");

        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_refusal_tells_the_model_what_to_do_instead() {
        let (_host, mut runtime, store) = started().await;
        let tools = tools(&mut runtime, &store).await;

        let long = SaveTool(tools.clone())
            .execute(json!({ "content": "x".repeat(MAX_FACT_CHARS + 1) }))
            .await
            .unwrap_err();
        assert!(reason(&long).contains("400 characters at most"), "{long}");

        let unknown = ForgetTool(tools.clone())
            .execute(json!({ "id": "zzzzzz" }))
            .await
            .unwrap_err();
        assert!(
            reason(&unknown).contains("no fact of this project"),
            "{unknown}"
        );

        let nothing = UpdateTool(tools.clone())
            .execute(json!({ "id": "zzzzzz" }))
            .await
            .unwrap_err();
        assert!(reason(&nothing).contains("nothing to change"), "{nothing}");

        let missing = SaveTool(tools).execute(json!({ "tags": ["x"] })).await;
        assert!(
            matches!(&missing, Err(e) if reason(e).contains("invalid arguments")),
            "{missing:?}"
        );

        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn tools_of_one_project_cannot_reach_another_projects_facts() {
        let (_host, mut runtime, store) = started().await;
        let api = tools(&mut runtime, &store).await;
        let web = tools_in(&mut runtime, &store, "/work/web").await;

        let saved = SaveTool(api)
            .execute(json!({ "content": "The API listens on port 8080" }))
            .await
            .unwrap();
        let id = saved["id"].as_str().unwrap().to_string();

        let seen = SearchTool(web.clone()).execute(json!({})).await.unwrap();
        assert_eq!(seen["saved_in_project"], 0);
        assert!(ForgetTool(web.clone())
            .execute(json!({ "id": id }))
            .await
            .is_err());
        // An argument naming a project is not something the tools read.
        let smuggled = SearchTool(web)
            .execute(json!({ "project": "/work/api" }))
            .await
            .unwrap();
        assert_eq!(smuggled["saved_in_project"], 0);

        runtime.shutdown_all().await.unwrap();
    }

    #[tokio::test]
    async fn a_store_that_is_gone_is_reported_and_not_waited_on_forever() {
        let (_host, mut runtime, store) = started().await;
        let tool = SearchTool(tools(&mut runtime, &store).await);
        store.stop().await.expect("the store stops");

        let error = tool.execute(json!({})).await.unwrap_err();

        assert!(
            reason(&error).contains("memory store did not answer"),
            "{error}"
        );
        runtime.shutdown_all().await.unwrap();
    }

    #[test]
    fn only_the_search_is_safe_to_run_again_or_alongside_other_calls() {
        for definition in [save_definition(), update_definition(), forget_definition()] {
            assert!(!definition.idempotent, "{}", definition.name);
            assert!(!definition.parallel, "{}", definition.name);
            assert!(MEMORY_WRITE_TOOLS.contains(&definition.name.as_str()));
        }
        let search = search_definition();
        assert!(search.idempotent && search.parallel);
        assert!(!MEMORY_WRITE_TOOLS.contains(&search.name.as_str()));
    }

    #[test]
    fn the_tools_say_what_a_live_model_got_wrong_without_being_told() {
        // A live model let "I always test with cargo nextest here" pass
        // without offering to save it.
        let save = save_definition().description;
        assert!(
            save.contains("a habit or preference the user states"),
            "{save}"
        );
        assert!(save.contains("One thing per fact"), "{save}");
        // It replaced a fact holding two things with only the one that
        // changed, and the other was lost to later chats.
        let update = update_definition().description;
        assert!(update.contains("replaces all of the old"), "{update}");
        assert!(
            update.contains("keep every part that still holds"),
            "{update}"
        );
        // It said "I've noted that" and called no tool, so nothing changed
        // and the next chat was told the old fact.
        assert!(
            save.contains("Never say something is noted or remembered unless a memory tool"),
            "{save}"
        );
    }

    #[test]
    fn memory_costs_a_request_about_five_hundred_tokens_before_any_fact() {
        use crate::memory::facts::{facts_for_prompt, PROMPT_FACTS_HEADER};
        use crate::memory::{TiktokenEstimator, TokenEstimator};

        // Every request of a chat carries the four definitions and the
        // heading, whether or not memory is used in it. The changelog and
        // the guide give this number; a text that grows past it has to
        // change them too.
        let estimator = TiktokenEstimator::for_model("gpt-4o");
        let tools: usize = [
            save_definition(),
            search_definition(),
            update_definition(),
            forget_definition(),
        ]
        .into_iter()
        .map(|definition| {
            let sent = json!({
                "type": "function",
                "function": {
                    "name": definition.name,
                    "description": definition.description,
                    "parameters": definition.input_schema,
                }
            });
            estimator.estimate_string(&sent.to_string())
        })
        .sum();
        let empty = facts_for_prompt(&[], 1_000, |text| estimator.estimate_string(text));
        let heading = estimator.estimate_string(&empty.text);
        assert!(empty.text.starts_with(PROMPT_FACTS_HEADER));

        let rule = estimator.estimate_string(crate::memory::facts::PROMPT_FACTS_RULE);

        eprintln!("tools {tools}, heading {heading}, rule {rule}");
        assert!(rule <= 50, "the rule after the facts takes {rule} tokens");
        assert!(tools <= 465, "the four definitions take {tools} tokens");
        assert!(heading <= 50, "the heading takes {heading} tokens");
    }
}
