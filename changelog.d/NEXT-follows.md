### Added

- `OpenSession::with_instructions` also takes the `SupervisedChild` of an
  `InstructionFiles`. The chat then goes on with the one that runs after a
  restart, also with a question that is waiting for the person's answer.

### Fixed

- `InstructionFiles` refused an answer that came before its first look, as it
  can right after a restart. The answer now waits for that look.
