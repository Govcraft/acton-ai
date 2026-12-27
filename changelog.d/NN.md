### Added

- `BranchSession` on `MemoryStore`: a saved session goes on from an earlier
  message, and what it had is kept as a chat of its own, with every message.
  `SessionBranch` says where to and `Branched` holds the two chats.
- `AlsoIn` on `MemoryStore` names the other sessions that hold some of the
  same messages, to say so before a person deletes one.
- `SessionInfo::set_aside` and `SessionSummary::set_aside` say which chat took
  a session's place, when and before which message.
- `PersistenceErrorKind::NoMessageToGoBackTo`.

### Behavior

- `OpenProjectSession` passes over a chat that another took the place of,
  until it is used again. The database keeps its version, so a 0.43 beside
  this one still opens it, but doesn't know about that: it can still pick the
  old chat, and it forgets which chat took its place when it saves the old
  chat's settings.
