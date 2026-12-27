### Added

- An open chat has its turns recorded: give the session a `TurnRecords` with `OpenSession::with_records`. It closes once the last record is written.
- `View::last_turn` has what is known of the turn that ended last: the typed error or the whole `CollectedResponse`, what its record says, and whether the model ended the chat.
- `Approvals::show_facts_in` shows what a fact says in the questions of one conversation, for an application with several projects open. A session with `with_memory` does it by itself.

### Changed

- In an open chat, a turn is over once its tools have let go, or after ten seconds, so what waits does not start beside them.
- An open chat goes on without images that a provider refuses.
