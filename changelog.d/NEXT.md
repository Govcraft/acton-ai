### Added

- `ConversationChoice::provider_named(name)` moves an open `ChatSession` to a provider by its name alone. The session looks up where its requests go. `NotChosen::NoProvider { name }` refuses a move to a provider that the runtime does not have. Before, that refusal spoke of the provider that the conversation was on.
- `MessageQueue::next` is the message that would go now if the queue is not paused.

### Behavior

- What holds a `MessageQueue`, an answer that failed or `hold`, covers the messages that wait at that time. One that is written later goes when nothing runs, ahead of those that are held.
- `TryAgain` that is sent to a `ChatSession` while a choice waits is done once the choice is made. When a move to another provider is refused, it is dropped.

### Fixed

- A message that was sent after an answer that failed, while the chat was moving to another provider or had nobody to ask, stayed in the queue afterwards.
