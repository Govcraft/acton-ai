### Added

- `/case` in the interactive chat keeps the last turn as a test case. The
  model proposes the check and a name in a request of its own, made by an
  actor that does nothing else: no tools, no part in the conversation, and
  counted toward spend. The chat shows the proposal, whether the turn's own
  answer passes it, and what the request used. `/case keep` adds the case to
  `cases.jsonl` in the workspace, and `/case {"contains": "…"}` keeps the
  turn with checks you write. `suggestions = false` under `[cli]` turns the
  proposals off. See [Keep a turn as a test](docs/reference/cli.md#keep-a-turn-as-a-test).
