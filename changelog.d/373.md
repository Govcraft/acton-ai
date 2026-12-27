### Added

- `session::row::Added` says how many of the answer's calls came before the message, in `calls`, and which row it was while it waited, in `row`. The count is saved with the turn. For a chat saved by an older version it is worked out from the text.

### Changed

- The model is told when the person stopped a tool call that was running: `the person stopped this before it finished; it may have partly run`. Before, it only read that the call had stopped, and could take that for a time limit. A chat session does this when it is told to `Stop`. An application that runs a `Conversation` itself calls the new `Conversation::stop_for_the_person`. Every other stop reads as before.
- A call that still waited for an approval when its turn was stopped now reads `stopped before it began; it did not run`, or `the person stopped this before it began; it did not run`. Before, the model read that it may have partly run. A call that is approved after its turn is over is not run.
