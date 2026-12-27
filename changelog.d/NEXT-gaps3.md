### Added

- `session::chat::NoteSaved` is broadcast when the store has a command the person ran in an open chat, or that files were put back, as `TurnSaved` is for a turn.
- `ProviderConfig::custom(model).with_base_url(address)` says where a client the application supplied sends a conversation. `ProviderInfo::location` and the record of each answer then name it. A program that sets an address there already now gets `Hosted`, `PrivateNetwork` or `ThisMachine` where it got `Unknown`, so a person can be asked before a chat goes there.

### Fixed

- A chat session refused to move to a provider that the application had added in code and that is not in the configuration file.
