### Added

- `session::note::Ending::CutOff`, `Note::so_far_at` and `BrokeOff::CutOff`: a turn whose program ended while it ran. Older versions read it as an answer nobody knows the end of.
- `OpenedChat::unsaved`: how many messages of an opened chat the store does not hold yet.
- `SessionTurn::replacing_the_note`: a turn's note can be saved again and takes the place of the one before.

### Changed

- A chat session saves a question as soon as its turn begins, and the turn's calls as each begins and ends. Before, a turn was saved when it was over.

### Fixed

- When the program was killed during an answer, the message and all the model had done were gone, and the chat was not listed as the one used last. The chat now comes back with the message and the calls that had begun, says that the answer was cut off, and `/retry` tries again. The model is told which calls ran or may have partly run.
- A fact names the turn it was saved in without counting the notes in the chat, such as those about commands, as turns.
- When a message was stopped before the model had it, right after another answer had been stopped, the model was never told what that answer had said.
- When a message was added while the model worked and the answer was then stopped, the model was told the whole text again, also the part it still had.
