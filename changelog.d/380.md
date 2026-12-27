### Added

- `KeepConversation::in_memory()` records a conversation's turns without writing them to disk. A front end can show what the model was sent where the person keeps no records. `Recorded::file`, `RecordKept::result` and `ConversationKept::folder` say so with `None` in place of a path.
