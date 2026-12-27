### Fixed

- A message sent right after a move to another provider in a `ChatSession` no longer goes to the old one. The chat now sends nothing to a model until it knows whether it can have what was chosen, and it waits five seconds at most. If the move is refused, waiting messages stay in the queue until the person sends them, and `ChatSettings::not_made` says why. `ChatSettings::choosing` is true while a choice waits.
- A turn that runs when the chat moves to another provider no longer takes in messages sent after the move. They go to the new provider once the turn is over.
- An answer names the provider that gave it, also when the chat moved while its question was waiting for the project's instruction files.

### Changed

- `NotChosen` has a new variant, `NoAnswer`, for a configuration that did not answer in time, and is now `#[non_exhaustive]`.
