use super::{HostError, Reply, ToolCode};
use crate::extract::StructuredSpec;
use crate::facade::ActonAI;
use crate::messages::{ToolCall, ToolDefinition};
use crate::prompt::{ToolExecutorFn, ToolSpec};
use crate::tools::{ToolError, ToolFuture};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;

/// Project validated JSON into the complete input the device must review.
/// Return `None` for unrepresentable or unsafe arguments. Keep this pure,
/// deterministic, and stable across restarts.
pub type Project = fn(&Value) -> Option<i32>;

/// An explicit entry in the host/device agreement. The model sees the
/// named JSON tool. The device sees only the assigned code and argument.
#[derive(Clone)]
pub struct Binding {
    code: ToolCode,
    placement: Placement,
    project: Project,
}

#[derive(Clone)]
enum Placement {
    Local(ToolDefinition),
    Host(String),
}

impl Binding {
    /// Offer a device-local tool without exposing a host executor.
    #[must_use]
    pub fn local(code: ToolCode, definition: ToolDefinition, project: Project) -> Self {
        Self {
            code,
            placement: Placement::Local(definition),
            project,
        }
    }

    /// Offer a registered custom, built-in, skill, or MCP tool. Use the
    /// registered model-facing name. The host checks policy again on execution.
    #[must_use]
    pub fn host(code: ToolCode, name: impl Into<String>, project: Project) -> Self {
        Self {
            code,
            placement: Placement::Host(name.into()),
            project,
        }
    }
}

/// Pin placement, schema and retry declarations to the history. Executable
/// code and callbacks always come from the live application.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub(super) struct Contract {
    pub(super) definition: ToolDefinition,
    pub(super) host: bool,
    code: u16,
}

pub(super) struct Entry {
    pub(super) contract: Contract,
    code: ToolCode,
    project: Project,
    validator: StructuredSpec,
}

impl Entry {
    pub(super) fn propose(&self, call: &ToolCall) -> Option<Reply> {
        self.validator.validate(&call.arguments).ok()?;
        Some(Reply::Tool {
            tool: self.code,
            argument: (self.project)(&call.arguments)?,
        })
    }
}

pub(super) struct Registry {
    pub(super) entries: Vec<Entry>,
    pub(super) tools: Vec<ToolSpec>,
}

impl Registry {
    pub(super) fn new(ai: &ActonAI, bindings: Vec<Binding>) -> Result<Self, HostError> {
        let host_names: Vec<_> = bindings
            .iter()
            .filter_map(|binding| match &binding.placement {
                Placement::Host(name) => Some(name.clone()),
                Placement::Local(_) => None,
            })
            .collect();
        let tools = ai.continue_with_only(Vec::new(), &host_names).tools;
        let mut names = HashSet::new();
        let mut codes = HashSet::new();
        let mut entries = Vec::new();
        for Binding {
            code,
            placement,
            project,
        } in bindings
        {
            let (definition, host) = match placement {
                Placement::Local(definition) => (definition, false),
                Placement::Host(name) => {
                    let mut registered = tools.iter().filter(|tool| tool.definition.name == name);
                    let tool = registered
                        .next()
                        .ok_or_else(|| HostError::Binding(name.clone()))?;
                    if registered.next().is_some() {
                        return Err(HostError::Binding(name));
                    }
                    (tool.definition.clone(), true)
                }
            };
            if definition.name.trim().is_empty()
                || !codes.insert(code)
                || !names.insert(definition.name.clone())
                || ai
                    .tool_policy()
                    .is_some_and(|policy| !policy.permits_name(&definition.name))
            {
                return Err(HostError::Binding(definition.name));
            }
            // Use the hosted extraction path's offline JSON Schema validator.
            let validator = StructuredSpec::for_schema(definition.input_schema.clone())
                .map_err(|_| HostError::Binding(definition.name.clone()))?;
            entries.push(Entry {
                contract: Contract {
                    code: code.get(),
                    definition,
                    host,
                },
                code,
                project,
                validator,
            });
        }
        Ok(Self { entries, tools })
    }

    pub(super) fn by_code(&self, code: ToolCode) -> Result<&Contract, HostError> {
        self.entries
            .iter()
            .find(|entry| entry.code == code)
            .map(|entry| &entry.contract)
            .ok_or(HostError::UnexpectedRequest)
    }

    pub(super) fn project(&self, call: &ToolCall) -> Option<Reply> {
        self.entries
            .iter()
            .find(|entry| entry.contract.definition.name == call.name)?
            .propose(call)
    }
}

/// Approval hooks can rewrite arguments. Device approval covered the exact
/// original proposal. A rewrite would require a new device decision.
pub(super) struct Approved {
    pub(super) executor: Arc<dyn ToolExecutorFn>,
    pub(super) call: ToolCall,
}

impl ToolExecutorFn for Approved {
    fn call(&self, arguments: Value) -> ToolFuture {
        if self.call.arguments != arguments {
            let error = ToolError::validation_failed(
                self.call.name.clone(),
                "device approval does not cover rewritten arguments",
            );
            return Box::pin(async move { Err(error) });
        }
        self.executor.call(arguments)
    }

    fn may_change(&self, arguments: &Value) -> crate::tools::MayChange {
        self.executor.may_change(arguments)
    }

    fn cannot_work(&self, arguments: &Value, sent_before: Option<usize>) -> Option<ToolError> {
        self.executor.cannot_work(arguments, sent_before)
    }

    fn person_said(&self, result: &Value) -> Option<crate::tools::PersonSaid> {
        self.executor.person_said(result)
    }

    fn in_words(&self, result: &Value) -> Option<String> {
        self.executor.in_words(result)
    }
}
