### Added

- An answer in an open chat has its receipt: how long it took, its tokens, what it cost, and where the caps stand that hold for its provider. It is saved with the turn.
- `Dollars::one_provider` says that a spend cap is one on the provider that answered.

### Changed

- `Refusal` has `Image`, for a question with an image that no model takes, and is not `Copy` any more.

### Fixed

- A question that is stopped while a session still waits for the turn's files, memory or instructions stays in the saved chat.
- What is known of an answer, such as its tool calls, is saved also when the model was told of a memory change before the question.
