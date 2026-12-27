### Added

- `Answer::for_agents` and `RunningTurn::for_agents` in a chat session: the calls the person was asked about for an agent that worked for the turn, each with the agent, its turn, the call and what was decided. A question nobody answered says so. The list is saved with the chat. A chat saved before has none, and opens as it did.
- `AskedCall::begun_by` and `ToolInvocation::begun_by` name the turn an agent's work began with, also when that agent was called by another agent. `delegated_by` names the turn right above it.
