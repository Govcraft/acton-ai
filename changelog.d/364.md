### Fixed

- The model no longer reads a key or a sign-in token that a person's own `!` command printed in a chat session. The note about the command was cleaned only when the chat was saved, so `!env` followed by a question sent the runtime's keys to the provider. They are now taken out before the conversation gets the note, also when the chat had to start again while the command ran.
