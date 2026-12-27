### Added

- `OnceOthersWait` asks an `InstructionFiles` actor to say when the files that wait for the person's answer are others than before.

### Changed

- In an open chat that somebody attends, a question waits until the person has answered about a new or changed `AGENTS.md`. `View::asked_files` names the files. Before, the question went without them.
