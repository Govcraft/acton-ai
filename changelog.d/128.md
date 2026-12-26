### Changed

- A run on a ChatGPT plan starts in the home folder again, and the saved
  sign-in is protected on every run, whichever model the run uses and
  whether or not anyone is signed in. The file tools refuse the folder it is
  kept in, also through a link, on every system. On Linux the sandboxed
  shell is given everything around that folder and not the folder: started
  in a folder that contains it, a command can read and change what is there
  but cannot list or add to the folders on the way down to it, and a refused
  command is told why. Where no sandbox can hold (it is off, macOS, Windows),
  every shell command there is asked about with no "always", and a run that
  asks nobody does not start. Replaces the refusal to start that PR 115
  added. See [Use your ChatGPT plan](docs/reference/providers.md#use-your-chatgpt-plan).
- A second sign-in to a saved account no longer puts the kept ID token in
  the address it opens (`id_token_hint`). The address is handed to a browser
  opener and can be copied, and OpenAI's documentation makes the hint
  optional. The email is still sent as `login_hint`, so the cost is one
  click on the account chooser.

### Added

- `ActonAIBuilder::keep_tools_out_of(folder)` keeps every built-in tool out
  of a folder wherever it lies. `ActonAIBuilder::shell_asked_each_time` is a
  host's word that a person is asked about every shell command, and
  `ActonAI::shell_needs_asking` says whether the launch relies on it.
  `LaunchEvent::Safeguard` says at launch what protects such a folder and
  what it costs. `PathValidator::with_kept_out`, `ProcessSandboxConfig`'s
  `kept_out_paths` and `builtins::confined_executor` are the parts.
- `ACTON_AI_CHATGPT_DIR` names another folder for the CLI's ChatGPT sign-in.
- `acton_ai_testkit::chatgpt::Hold` holds the stand-in's code exchange until
  a test lets it go.

### Fixed

- A sign-in cancelled, or out of time, while its code was being exchanged
  was saved all the same: the app said nobody was signed in and the next
  start was signed in. Nothing is saved now, the tokens OpenAI issued are
  revoked, and cancelling returns at once. Tokens that fail a check after
  the exchange are revoked too.
- Two sign-in tests failed outside Linux and under load, with nothing wrong
  in the product. One looked for the saved sign-in where only Linux keeps
  it, and so signed in to the machine's own folder on Windows and macOS.
  The other expected a freed port to stay free, while every sign-in asks
  for the same port first.
