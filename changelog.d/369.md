### Added

- `MemoryChanges`: what changed in a project's memory as a chat keeps it, with how many facts were saved, corrected and forgotten, and how many changes the model was only told the number of. A chat that is opened again has the counts too.
- `Answer::images_left_out` in a chat session names the images the model was not shown.
- `RowId::as_message` gives the name the engine has for a message that goes into a running turn.
- `AskedCall::new` and `ProposeSetting::new`, for the tests of a front end.

### Changed

- `What::MemoryChanged`, `Noted::MemoryChanged` and `MemoryNews::changes` hold a `MemoryChanges` in place of a text. The text is in its `text`.
