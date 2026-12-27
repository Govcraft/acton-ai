### Added

- `NotChosen::Closed`: a setting chosen in a chat that has closed is refused with it.

### Fixed

- A setting chosen while a chat closes is always answered. A choice that still waited for the configuration was dropped with the chat, and one sent just after it closed could reach an actor that was about to stop, so whoever had asked waited until their own time was up.
- `Session::running` and `Session::handle` give nothing from the moment the chat is over, before `close` returns. When several close the same chat at once, each now returns only when the chat is free to be opened again.
