### Fixed

- After a turn was stopped while a tool call waited for the person's yes, the next call that needed one was never put to them, and its turn stood still until it was stopped too. The approval desk now drops the question of a stopped turn by itself and asks the next one. An application that takes a `Question` down when its `leash` closes no longer has to send an answer.
