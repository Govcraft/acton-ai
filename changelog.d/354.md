### Added

- `session::chat::Hold` keeps what waits in an open chat until the person sends it, for messages that were meant for a model that did not take over.

### Changed

- `MessageQueue::hold` holds what waits until `send_next`, also when an answer arrives before that. With nothing waiting it does nothing.

### Removed

- `session::rules::Event::HandedOver`, which nothing sent. `MessageQueue::hand_over` stays.

### Fixed

- `TryAgain` does nothing while an open chat is paused for another model, and `View::retry` offers nothing then. The question went to the model that was being replaced.
