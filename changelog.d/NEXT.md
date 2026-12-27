### Added

- `RunCommand::secrets` takes a `SecretSource` and keeps those keys and tokens out of the note about a person's command. `CommandEnded::printed` holds the same output as the command printed it, for the person.

### Fixed

- A key in a very long line of a `!` command's output is found wherever the line is cut. The line was cut first and searched for keys afterwards, so the start or the end of a key could reach the model and the saved chat. A sign-in token is long enough that this happened to it nearly always.
