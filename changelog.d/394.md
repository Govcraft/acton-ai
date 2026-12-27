### Added

- `memory::note::BrokeOff` and `Noted::BrokeOff`: the note that tells the model that its last answer did not finish, and why.
- `session::note::Ending::Left`: an answer that was still being written when the person left the chat. Older versions read it as an answer nobody knows the end of.

### Fixed

- After an answer was stopped, the model started the old task again together with the next message. It got both questions as one, and not a word of what it had written. The next message now brings along the text of the stopped answer and says that the person stopped it. Asked to go on, the model goes on from there. The same goes for an answer that was being written when the chat was left, and for one that failed partway. `/retry` still starts the question over.
- `/history` lists the text of a stopped answer.
- What the model is told ahead of a question, such as news of the project's memory, was not saved when the same turn made a summary. The chat then came back with a summary that stood for one message too many.
